"""FastAPI inference service for a trained Vexetra checkpoint."""
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from vexeta_model import VexetaGPT

ROOT = Path(__file__).parent
CHECKPOINT = ROOT / "checkpoints" / "vexeta.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="Vexetra API", version="0.1.0")
_model = None
app.mount("/static", StaticFiles(directory=ROOT), name="static")


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=160, ge=1, le=512)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)


def load_model():
    global _model
    if _model is not None:
        return _model
    if not CHECKPOINT.exists():
        raise HTTPException(status_code=503, detail="Vexetra has not been trained yet. Run: python train.py")
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    _model = VexetaGPT(**checkpoint["config"]).to(DEVICE)
    _model.load_state_dict(checkpoint["model_state"])
    _model.eval()
    return _model


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
def health():
    return {"name": "Vexetra", "version": "0.1.0",
            "checkpoint_available": CHECKPOINT.exists(), "device": DEVICE}


@app.post("/api/generate")
def generate(request: GenerateRequest):
    model = load_model()
    input_ids = torch.tensor([list(request.prompt.encode("utf-8"))],
                             dtype=torch.long, device=DEVICE)
    output = model.generate(input_ids, max_new_tokens=request.max_new_tokens,
                            temperature=request.temperature)
    generated = bytes(output[0, input_ids.shape[1]:].tolist()).decode("utf-8", errors="replace")
    return {"response": generated}
