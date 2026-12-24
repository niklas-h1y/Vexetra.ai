# Vexetra.ai

Vexetra is an experimental language-model project. The first milestone is a small, byte-level, decoder-only Transformer trained locally with PyTorch and exposed through a lightweight web chat interface.

> **Current status:** project scaffold. No pretrained or trained Vexetra model is included yet. The model must be trained on text you have the right to use.

## Goals
- Learn and experiment with autoregressive language models.
- Train a small GPT-style model from scratch.
- Serve text generation through a local FastAPI endpoint.
- Provide a browser-based chat UI.

## Project layout
- `index.html`, `style.css`, `app.js` — browser interface
- `vexeta_model.py` — byte-level GPT-style Transformer
- `train.py` — next-byte language-model training
- `server.py` — FastAPI inference API
- `data/train.txt` — local training corpus (not committed)
- `checkpoints/` — generated model weights (not committed)

## Quick start
Python 3.10+ is recommended.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `data/train.txt` using text you are authorized to use, then train:

```bash
python train.py --steps 2000
uvicorn server:app --reload
```

Open http://127.0.0.1:8000.

The API reports that the model is not trained until a checkpoint exists. Training quality depends on corpus quality, size, hardware, and configuration. This starter is an educational baseline, not a ChatGPT-scale system.

## Responsible use
Only train on data you are authorized to use. Avoid private or confidential data. Evaluate outputs for memorization, harmful content, and reliability before sharing a trained model.

## License
No license has been selected yet. Until one is added, all rights are reserved by the repository owner.
