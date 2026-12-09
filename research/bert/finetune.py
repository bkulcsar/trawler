"""R3: fine-tuning of one encoder model on the time split.

Training data: the pages before the time cut (as the S3 time test), less 15% of their groups for
validation. The thresholds come from the validation part only. Test: the later random pages of
new groups (the S3 time test). Optional extra training rows: --extra phreshphish_hu.

    research/.venv/Scripts/python research/bert/finetune.py mmbert-small
    research/.venv/Scripts/python research/bert/finetune.py hubert --extra phreshphish_hu --form facts
    research/.venv/Scripts/python research/bert/finetune.py mmbert-base --fold 0   (0 to 4; then oof.py)

With --fold k: the validation part is fold k of the S3 inner folds (GroupKFold(5, shuffle=True,
random_state=2) on the time-train pages), so the 5 runs give out-of-fold probabilities of all
time-train pages, as the S3 inner folds. oof.py joins them and chooses the thresholds.

Output: data/research/bert/results/ft-<run>.json and the validation and test probabilities.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
import models  # noqa: E402  (sets HF_HOME)
from common import DATA, arrays, funnel, load, metrics  # noqa: E402
from trawler.classifier.model import choose_thresholds  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

RESULTS = DATA / "results"


def batches(n_tokens: list[int], idx: np.ndarray, size: int, shuffle: bool, rng: random.Random) -> list[np.ndarray]:
    """Batches of similar length (less padding). With shuffle: random batch order."""
    order = sorted(idx, key=lambda i: n_tokens[i])
    out = [np.array(order[i:i + size]) for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(out)
    return out


def predict(model, enc, idx: np.ndarray, n_tokens, size: int = 16) -> np.ndarray:
    model.eval()
    p = np.zeros((len(idx), 3))
    pos = {i: k for k, i in enumerate(idx)}
    with torch.inference_mode():
        for b in batches(n_tokens, idx, size, False, random.Random(0)):
            logits = model(**collate(enc, b)).logits
            p[[pos[i] for i in b]] = torch.softmax(logits.float(), -1).numpy()
    return p


def collate(enc: dict, b: np.ndarray) -> dict:
    ids = [enc["input_ids"][i] for i in b]
    width = max(len(x) for x in ids)
    pad = enc["pad"]
    input_ids = torch.full((len(b), width), pad, dtype=torch.long)
    mask = torch.zeros((len(b), width), dtype=torch.long)
    for k, x in enumerate(ids):
        input_ids[k, :len(x)] = torch.tensor(x)
        mask[k, :len(x)] = 1
    return {"input_ids": input_ids, "attention_mask": mask}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(models.MODELS))
    ap.add_argument("--form", default="plain", choices=("plain", "facts"))
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=8, help="pages in one forward pass")
    ap.add_argument("--extra", action="append", default=[], help="extra training rows (training only)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fold", type=int, default=-1, help="validation = this S3 inner fold (0 to 4)")
    ap.add_argument("--save", action="store_true",
                    help="also save the fine-tuned model and tokenizer in data/research/bert/ckpt/<run>")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    lr = args.lr or (5e-5 if args.model.startswith(("mmbert", "modernbert")) else 3e-5)
    run = f"{args.model}-{args.form}-{args.max_len}" + "".join(f"+{e}" for e in args.extra) + (f"-{args.tag}" if args.tag else "")         + (f"-f{args.fold}" if args.fold >= 0 else "")

    rows = load()
    a = arrays(rows)
    n_main = len(rows)
    for name in args.extra:
        rows += load(DATA / f"{name}.jsonl.gz")
    y = np.array([r["y"] for r in rows])
    w = np.array([r.get("weight", 1.0) for r in rows], dtype=np.float32)

    train_all = np.where(a["time"] == "train")[0]
    test = np.where(a["time"] == "test")[0]
    if args.fold >= 0:   # the same folds as the S3 inner folds (trawler.classifier.records.oof_proba, seed 1)
        splits = GroupKFold(5, shuffle=True, random_state=2).split(train_all, a["y"][train_all], a["group"][train_all])
        tr_k, va_k = list(splits)[args.fold]
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
        tr_k, va_k = next(gss.split(train_all, a["y"][train_all], a["group"][train_all]))
    train, val = train_all[tr_k], train_all[va_k]
    train = np.concatenate([train, np.arange(n_main, len(rows))])   # extra rows: training only

    path = models.local_path(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    t0 = time.time()
    ids = tok([r[args.form] for r in rows], truncation=True, max_length=args.max_len)["input_ids"]
    enc = {"input_ids": ids, "pad": tok.pad_token_id or 0}
    n_tokens = [len(x) for x in ids]
    print(f"{run}: tokenized {len(rows)} rows in {time.time() - t0:.0f} s; train {len(train)}, "
          f"validation {len(val)}, test {len(test)}; lr {lr}", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=3, dtype=torch.float32)
    counts = np.bincount(y[train], minlength=3)
    class_w = torch.tensor(len(train) / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    total = int(steps_per_epoch * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w, reduction="none")

    step, start, log = 0, time.time(), []
    while step < total:
        model.train()
        for b in batches(n_tokens, train, args.batch, True, rng):
            if step >= total:
                break
            opt.zero_grad()
            loss_sum = 0.0
            for m in range(0, len(b), args.micro):
                mb = b[m:m + args.micro]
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
    p_val = predict(model, enc, val, n_tokens)
    p_test = predict(model, enc, test, n_tokens)
    infer_s = (time.time() - t1) / (len(val) + len(test))
    t = choose_thresholds(p_val, a["y"][val], a["rule"][val])
    out = {"run": run, "args": vars(args) | {"lr": lr}, "train_pages": int(len(train)),
           "train_minutes": round(train_s / 60, 1), "inference_s_per_page": round(infer_s, 3),
           "loss_log": log,
           "validation": {"metrics": metrics(p_val, a["y"][val]),
                          "funnel": funnel(p_val, a["y"][val], a["rule"][val], thresholds=t)},
           "test": {"metrics": metrics(p_test, a["y"][test]),
                    "funnel": funnel(p_test, a["y"][test], a["rule"][test], thresholds=t)}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"ft-{run}.json").write_text(json.dumps(out, indent=1))
    np.save(RESULTS / f"ft-{run}-val.npy", p_val)
    np.save(RESULTS / f"ft-{run}-test.npy", p_test)
    np.save(RESULTS / f"ft-{run}-val-index.npy", val)   # the validation groups change with the seed
    np.save(RESULTS / "ft-test-index.npy", test)
    if args.save:   # after the predictions, so the saved run is the same as a run without --save
        ckpt = DATA / "ckpt" / run
        model.save_pretrained(ckpt)
        tok.save_pretrained(ckpt)
    tf, tm = out["test"]["funnel"]["all"], out["test"]["metrics"]
    print(f"{run}: test scam AP {tm['scam']['avg_precision']:.4f} AUC {tm['scam']['auc']:.4f} | LLM share "
          f"{tf['llm_share']:.3f} | scams lost {tf['scams_lost']}/{tf['scams']} (brand rule "
          f"{tf['brand_scams_lost']}) | casino auto {tf['casino_auto']} wrong {tf['casino_auto_wrong']} | "
          f"train {out['train_minutes']} min, {infer_s:.3f} s/page", flush=True)


if __name__ == "__main__":
    main()
