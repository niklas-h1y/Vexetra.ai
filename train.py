"""Train VexetaGPT on a local UTF-8 text corpus."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from vexeta_model import VexetaGPT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--save", default="checkpoints/vexeta.pt")
    args = parser.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise SystemExit(f"Training file not found: {path}. Add text you are authorized to use.")
    raw = path.read_bytes()
    if len(raw) < args.seq_len + 2:
        raise SystemExit(f"Training corpus is too small ({len(raw)} bytes); add more text.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens = torch.tensor(list(raw), dtype=torch.long, device=device)
    model = VexetaGPT(d_model=args.d_model, n_heads=args.heads,
                      n_layers=args.layers, max_seq_len=args.seq_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()

    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(tokens) - args.seq_len - 1,
                               (args.batch_size,), device=device)
        x = torch.stack([tokens[i:i + args.seq_len] for i in starts])
        y = torch.stack([tokens[i + 1:i + args.seq_len + 1] for i in starts])
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"step {step:>5}/{args.steps} | loss {loss.item():.4f} | device {device}")

    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": model.config}, output)
    print(f"Saved checkpoint to {output}")


if __name__ == "__main__":
    main()
