"""Paired single-model runs: A (`plain`) against C1 (`plain` + the evidence line of c1.py) or C2
(the head of `plain` + the body selection of c2.py).

The training loop is the loop of finetune.py, unchanged: the time-train pages less 15% of their
groups for validation (GroupShuffleSplit, random_state = seed), 2 epochs, lr 5e-5, batch 16,
micro 8, the S3 weights, the class weights, the last checkpoint (no checkpoint selection), the
thresholds from the validation part. For a pair (A, C1) with the same seed:

  - the same training pages, labels, weights and validation groups;
  - the same initial weights (torch.manual_seed) and the same batches in the same order: the
    batches are always made from the token lengths of the `plain` input, so C1 does not change
    which pages train together;
  - only the input text differs (C1: the evidence line; C2: the body selection), in 512 tokens.

After training, each run scores: the validation part, the October time test, the eligible gap
pages and the brand-search pages (dataset rows with time "none"). The gap and brand-search pages
are never training data. Run A with seed s gives the stored finetune.py run of seed s again
(a check, done by pair_eval.py).

    PYTHONPATH=. research/.venv/Scripts/python research/bert/pair.py --arm A --seed 1 --threads 4
    PYTHONPATH=. research/.venv/Scripts/python research/bert/pair.py --arm C2 --seed 1 --threads 4
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
import models  # noqa: E402  (sets HF_HOME)
from c1 import C1, c1_text  # noqa: E402
from common import DATA, arrays, funnel, load, metrics  # noqa: E402
from finetune import batches, collate, predict  # noqa: E402
from trawler.classifier.model import choose_thresholds  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

OUT = DATA / "pair"
BACKBONE = "mmbert-base"
MAX_LEN, EPOCHS, LR, BATCH, MICRO = 512, 2.0, 5e-5, 16, 8


def inputs(arm: str) -> tuple[list[dict], list[dict], dict]:
    rows = load()
    with gzip.open(DATA / "gap" / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        gap = [json.loads(x) for x in h]
    if arm == "C2":
        with gzip.open(DATA / "c2" / "c2.jsonl.gz", "rt", encoding="utf-8") as h:
            return rows, gap, {o["uuid"]: o["c2"] for o in map(json.loads, h)}
    with gzip.open(C1 / "c1.jsonl.gz", "rt", encoding="utf-8") as h:
        line = {o["uuid"]: o["line"] for o in map(json.loads, h)}
    return rows, gap, line


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("A", "C1", "C2"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    run = f"{args.arm}-s{args.seed}"
    OUT.mkdir(parents=True, exist_ok=True)

    rows, gap, line = inputs(args.arm)
    a = arrays(rows)
    y = np.array([r["y"] for r in rows])
    w = np.array([r.get("weight", 1.0) for r in rows], dtype=np.float32)
    train_all = np.where(a["time"] == "train")[0]
    test = np.where(a["time"] == "test")[0]
    brand = np.where(a["time"] == "none")[0]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
    tr_k, va_k = next(gss.split(train_all, a["y"][train_all], a["group"][train_all]))
    train, val = train_all[tr_k], train_all[va_k]

    def text(r: dict) -> str:
        if args.arm == "A":
            return r["plain"]
        return c1_text(r["plain"], line[r["uuid"]]) if args.arm == "C1" else line[r["uuid"]]

    texts = [text(r) for r in rows] + [text(g) for g in gap]
    gap_idx = len(rows) + np.arange(len(gap))
    path = models.local_path(BACKBONE)
    tok = AutoTokenizer.from_pretrained(path)
    t0 = time.time()
    ids = tok(texts, truncation=True, max_length=MAX_LEN)["input_ids"]
    enc = {"input_ids": ids, "pad": tok.pad_token_id or 0}
    n_tokens = [len(x) for x in ids]
    plain_tokens = n_tokens if args.arm == "A" else [
        len(x) for x in tok([r["plain"] for r in rows] + [g["plain"] for g in gap], truncation=True,
                            max_length=MAX_LEN)["input_ids"]]
    print(f"{run}: tokenized {len(texts)} texts in {time.time() - t0:.0f} s; train {len(train)}, "
          f"validation {len(val)}, test {len(test)}, gap {len(gap)}, brand search {len(brand)}", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=3, dtype=torch.float32)
    counts = np.bincount(y[train], minlength=3)
    class_w = torch.tensor(len(train) / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / BATCH)
    total = int(steps_per_epoch * EPOCHS)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w, reduction="none")

    step, start, log = 0, time.time(), []
    while step < total:
        model.train()
        for b in batches(plain_tokens, train, BATCH, True, rng):     # the batches of the plain input
            if step >= total:
                break
            opt.zero_grad()
            loss_sum = 0.0
            for m in range(0, len(b), MICRO):
                mb = b[m:m + MICRO]
                logits = model(**collate(enc, mb)).logits
                loss = (loss_fn(logits, torch.tensor(y[mb])) * torch.tensor(w[mb])).sum() / len(b)
                loss.backward()
                loss_sum += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 25 == 0 or step == total:
                el = time.time() - start
                print(f"  step {step}/{total} loss {loss_sum:.4f} | {el / step:.1f} s/step, "
                      f"{(total - step) * el / step / 60:.0f} min left", flush=True)
                log.append((step, round(loss_sum, 4)))
    train_s = time.time() - start

    t1 = time.time()
    p = {"val": predict(model, enc, val, n_tokens), "test": predict(model, enc, test, n_tokens)}
    infer_s = (time.time() - t1) / (len(val) + len(test))
    p["gap"] = predict(model, enc, gap_idx, n_tokens)
    p["brand"] = predict(model, enc, brand, n_tokens)
    t = choose_thresholds(p["val"], a["y"][val], a["rule"][val])
    out = {"run": run, "arm": args.arm, "seed": args.seed, "backbone": BACKBONE,
           "recipe": {"max_len": MAX_LEN, "epochs": EPOCHS, "lr": LR, "batch": BATCH, "micro": MICRO,
                      "threads": args.threads, "checkpoint": "last (no selection)",
                      "thresholds": "choose_thresholds on the validation part"},
           "train_pages": int(len(train)), "train_minutes": round(train_s / 60, 1),
           "inference_s_per_page": round(infer_s, 3), "loss_log": log, "thresholds": t,
           "tokens_cut_at_512": {k: int(sum(n_tokens[i] >= MAX_LEN for i in idx))
                                 for k, idx in (("train", train), ("test", test), ("gap", gap_idx))},
           "validation": {"metrics": metrics(p["val"], a["y"][val]),
                          "funnel": funnel(p["val"], a["y"][val], a["rule"][val], thresholds=t)},
           "test": {"metrics": metrics(p["test"], a["y"][test])}}
    np.savez(OUT / f"{run}.npz", val=p["val"], val_index=val, test=p["test"], test_index=test, gap=p["gap"],
             gap_uuid=np.array([g["uuid"] for g in gap]), brand=p["brand"], brand_index=brand)
    ckpt = DATA / "ckpt" / f"pair-{run}"
    model.save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    out["checkpoint_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                for f in sorted(ckpt.iterdir()) if f.is_file()}
    (OUT / f"{run}.json").write_text(json.dumps(out, indent=1))
    tm = out["test"]["metrics"]["scam"]
    print(f"{run}: test scam AP {tm['avg_precision']:.4f} AUC {tm['auc']:.4f} | train {out['train_minutes']} min",
          flush=True)


if __name__ == "__main__":
    main()
