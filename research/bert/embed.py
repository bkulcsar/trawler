"""R2, step 1: the embeddings of the frozen models (no training of the model).

Mean of the last hidden states over the tokens. One file for each model, input form and token
limit: data/research/bert/emb/<model>-<form>-<max_len>.npy (rows in the order of the dataset).

    research/.venv/Scripts/python research/bert/embed.py mmbert-small --form plain --max-len 512
    research/.venv/Scripts/python research/bert/embed.py mmbert-small --limit 64   # speed test only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import models  # noqa: E402  (sets HF_HOME)
from common import DATA, load  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402


def embed(name: str, texts: list[str], max_len: int, batch: int = 8) -> tuple[np.ndarray, float]:
    path = models.local_path(name)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, dtype=torch.float32)
    model.eval()
    order = np.argsort([len(t) for t in texts])          # similar lengths in a batch: less padding
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    start = time.time()
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            out[idx] = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy()
            if i // batch % 50 == 0:
                done = i + len(idx)
                print(f"  {name}: {done}/{len(texts)} pages, {(time.time() - start) / done:.3f} s/page",
                      flush=True)
    return out, (time.time() - start) / len(texts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(models.MODELS))
    ap.add_argument("--form", default="plain", choices=("plain", "facts"))
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pages (a speed test)")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    rows = load()
    texts = [r[args.form] for r in rows][: args.limit or None]
    emb, per_page = embed(args.model, texts, args.max_len)
    print(f"{args.model} {args.form} {args.max_len}: {per_page:.3f} s/page, {torch.get_num_threads()} threads")
    if not args.limit:
        dest = DATA / "emb" / f"{args.model}-{args.form}-{args.max_len}.npy"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, emb)
        print(f"-> {dest}")


if __name__ == "__main__":
    main()
