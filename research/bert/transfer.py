"""R4: PhreshPhish transfer, A against B, one deployable mmBERT-base per run (phase 2, run 10).

A  Trawler only: the training of finetune.py (fold-2 split, 2 epochs, lr 5e-5, batch 16), seed k.
B  Stage 1: 1 epoch on the frozen international PhreshPhish subset (phish = scam, benign = legit).
   Stage 2: exactly the A training with seed k. Only the encoder weights come from stage 1. The
   classification head (`head` and `classifier`) has the same seeded initialization as A.
C  (run 11) The stage-1 encoder of B with seed k, then the A training with seed k plus the frozen
   Hungarian PhreshPhish rows (phreshphish_hu_c, pp_hu.py) as extra training rows only. The
   validation part, the evaluation pages, the head initialization and the settings are the same.
D  (run 12) Stage 1 on the larger international subset (phreshphish_intl_d, pp_scale.py, about
   20,000 rows, 500 held out; 1 epoch, the same peak lr, warmup and linear decay over its steps).
   Then exactly the C training (Trawler plus the Hungarian rows) with seed k.

Stage 2 of both arms runs the unchanged finetune.main(): this script only wraps the model loader.
The wrapper records a hash of the head right after the seeded build, so the head initialization of
A and B can be compared. A seed 1 is the locked rebuild-f2 checkpoint (the same split, seed,
settings, code and library versions); its head hash is recorded with `headhash`.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/transfer.py stage1 --seed 1
    PYTHONPATH=. research/.venv/Scripts/python research/bert/transfer.py train --arm B --seed 1
    PYTHONPATH=. research/.venv/Scripts/python research/bert/transfer.py train --arm A --seed 2
    PYTHONPATH=. research/.venv/Scripts/python research/bert/transfer.py train --arm C --seed 1
    PYTHONPATH=. research/.venv/Scripts/python research/bert/transfer.py stage1 --subset d --seed 1
    PYTHONPATH=. research/.venv/Scripts/python research/bert/transfer.py train --arm D --seed 1
    PYTHONPATH=. research/.venv/Scripts/python research/bert/transfer.py headhash --seed 1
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

sys.path.insert(0, str(Path(__file__).parent))
import finetune  # noqa: E402
import models  # noqa: E402
from common import DATA  # noqa: E402

SUBSET = DATA / "phreshphish_intl.jsonl.gz"
AUDIT = Path(__file__).parent / "summary" / "pp-intl-subset.json"
CKPT = DATA / "ckpt"
RESULTS = DATA / "results"
FOLD = 2
HU_EXTRA = "phreshphish_hu_c"   # arm C: extra training rows (DATA/<name>.jsonl.gz)
HU_AUDIT = Path(__file__).parent / "summary" / "pp-hu-subset.json"
TRAIN_ROWS = 4545          # the fold-2 Trawler training rows
STAGE1_HOLD = 250          # rows of the subset held out of stage 1, only to check that it learns
SUBSETS = {"intl": (SUBSET, AUDIT, STAGE1_HOLD, "pp-stage1"),
           "d": (DATA / "phreshphish_intl_d.jsonl.gz", Path(__file__).parent / "summary" / "pp-intl-d-subset.json",
                 500, "pp-stage1d")}


def tensor_hash(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def head_hash(m) -> str:
    return tensor_hash({k: v for k, v in m.state_dict().items() if k.startswith(("head.", "classifier."))})


def stage1_dir(seed: int, subset: str = "intl") -> Path:
    return CKPT / f"{SUBSETS[subset][3]}-s{seed}"


def cmd_stage1(args) -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from safetensors.torch import save_file
    subset, audit_file, n_hold, _ = SUBSETS[args.subset]
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    digest = hashlib.sha256(subset.read_bytes()).hexdigest()
    if digest != audit["frozen_sha256"]:
        sys.exit("the PhreshPhish subset differs from the frozen record: stop")
    with gzip.open(subset, "rt", encoding="utf-8") as h:
        rows = [json.loads(line) for line in h]
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)                        # the same held-out rows for every seed
    hold, train = np.array(sorted(order[:n_hold])), np.array(sorted(order[n_hold:]))
    y = np.array([r["y"] for r in rows])
    path = models.local_path("mmbert-base")
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok([r["plain"] for r in rows], truncation=True, max_length=512)["input_ids"]
    enc = {"input_ids": ids, "pad": tok.pad_token_id or 0}
    n_tokens = [len(x) for x in ids]
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=3, dtype=torch.float32)
    p0 = finetune.predict(model, enc, hold, n_tokens)
    counts = np.bincount(y[train], minlength=3)
    class_w = torch.tensor(len(train) / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    total = math.ceil(len(train) / 16)                     # 1 epoch
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)
    step, start, log = 0, time.time(), []
    model.train()
    for b in finetune.batches(n_tokens, train, 16, True, rng):
        opt.zero_grad()
        loss_sum = 0.0
        for m in range(0, len(b), 8):
            mb = b[m:m + 8]
            loss = loss_fn(model(**finetune.collate(enc, mb)).logits, torch.tensor(y[mb])) * len(mb) / len(b)
            loss.backward()
            loss_sum += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 25 == 0 or step == total:
            el = time.time() - start
            print(f"  stage 1 step {step}/{total} loss {loss_sum:.4f} | {el / step:.1f} s/step, "
                  f"{(total - step) * el / step / 60:.0f} min left", flush=True)
            log.append((step, round(loss_sum, 4)))
    p1 = finetune.predict(model, enc, hold, n_tokens)
    acc = lambda p: float(np.mean(np.where(p[:, 2] > p[:, 0], 2, 0) == y[hold]))  # noqa: E731
    out_dir = stage1_dir(args.seed, args.subset)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_sd = {k: v.contiguous() for k, v in model.model.state_dict().items()}
    save_file(enc_sd, str(out_dir / "encoder.safetensors"))
    rec = {"seed": args.seed, "subset": subset.name, "subset_sha256": digest, "warmup_steps": int(0.1 * total),
           "steps": total, "train_rows": int(len(train)), "held_out_rows": int(len(hold)),
           "epochs": 1, "lr": 5e-5, "batch": 16, "minutes": round((time.time() - start) / 60, 1),
           "held_out_accuracy_before": round(acc(p0), 4), "held_out_accuracy_after": round(acc(p1), 4),
           "encoder_sha256": tensor_hash(enc_sd), "loss_log": log}
    (out_dir / "stage1.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "loss_log"}), flush=True)


def cmd_train(args) -> None:
    real = finetune.AutoModelForSequenceClassification
    info: dict = {"arm": args.arm, "seed": args.seed}
    enc_file = stage1_dir(args.seed, "d" if args.arm == "D" else "intl") / "encoder.safetensors"
    if args.arm in ("B", "C", "D") and not enc_file.exists():
        sys.exit(f"no stage-1 encoder for seed {args.seed}: run stage1 first")
    extra = []
    if args.arm in ("C", "D"):
        audit = json.loads(HU_AUDIT.read_text(encoding="utf-8"))
        digest = hashlib.sha256((DATA / f"{HU_EXTRA}.jsonl.gz").read_bytes()).hexdigest()
        if digest != audit["frozen_sha256"]:
            sys.exit("the Hungarian PhreshPhish subset differs from the frozen record: stop")
        info["hu_extra_sha256"] = digest
        extra = ["--extra", HU_EXTRA]
        # common.load() drops rows without a readable Trawler scan time (strict holdout cut, run 6),
        # so it would drop every external row. The external rows are loaded here instead. They are
        # not Trawler scans; each must have a PhreshPhish date before the holdout start.
        real_load = finetune.load

        def load_with_extra(path=None):
            if path is not None and Path(path).name == f"{HU_EXTRA}.jsonl.gz":
                with gzip.open(path, "rt", encoding="utf-8") as h:
                    ext = [json.loads(line) for line in h]
                if not all("" < r.get("date", "") < "2026-12-08" for r in ext):
                    sys.exit("an external row has no date before the holdout start: stop")
                info["hu_extra_rows"] = len(ext)
                return ext
            return real_load() if path is None else real_load(path)
        finetune.load = load_with_extra

    class Loader:
        @staticmethod
        def from_pretrained(path, **kw):
            m = real.from_pretrained(path, **kw)                # the seeded build: same RNG use in A and B
            info["head_init_sha256"] = head_hash(m)
            if args.arm in ("B", "C", "D"):
                from safetensors.torch import load_file
                sd = load_file(str(enc_file))
                m.model.load_state_dict(sd, strict=True)          # the encoder only
                info["encoder_init_sha256"] = tensor_hash(sd)
                info["head_after_encoder_load_sha256"] = head_hash(m)
            return m

    finetune.AutoModelForSequenceClassification = Loader
    tag = f"pp{args.arm}-s{args.seed}"
    sys.argv = ["finetune.py", "mmbert-base", "--fold", str(FOLD), "--seed", str(args.seed), "--tag", tag,
                "--threads", str(args.threads), "--save"] + extra
    finetune.main()
    run = f"mmbert-base-plain-512" + (f"+{HU_EXTRA}" if extra else "") + f"-{tag}-f{FOLD}"
    res = RESULTS / f"ft-{run}.json"
    d = json.loads(res.read_text())
    d["transfer"] = info
    if args.arm in ("C", "D") and d["train_pages"] != TRAIN_ROWS + info.get("hu_extra_rows", -1):
        sys.exit(f"arm {args.arm} trained on {d['train_pages']} rows, not {TRAIN_ROWS} + the external rows: stop")
    res.write_text(json.dumps(d, indent=1))
    print(json.dumps(info), flush=True)


def cmd_headhash(args) -> None:
    """The head initialization of a seeded build (A seed 1 = the locked rebuild-f2 run)."""
    from transformers import AutoModelForSequenceClassification
    torch.manual_seed(args.seed)
    m = AutoModelForSequenceClassification.from_pretrained(models.local_path("mmbert-base"), num_labels=3,
                                                           dtype=torch.float32)
    print(json.dumps({"seed": args.seed, "head_init_sha256": head_hash(m)}))


def cmd_verify(args) -> None:
    """Arm D, one seed: the validity checks before the next seed starts (exit 1 if one fails)."""
    subset, audit_file, n_hold, _ = SUBSETS["d"]
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    s1 = json.loads((stage1_dir(args.seed, "d") / "stage1.json").read_text())
    run = f"mmbert-base-plain-512+{HU_EXTRA}-ppD-s{args.seed}-f{FOLD}"
    d = json.loads((RESULTS / f"ft-{run}.json").read_text())
    c = json.loads((RESULTS / f"ft-mmbert-base-plain-512+{HU_EXTRA}-ppC-s{args.seed}-f{FOLD}.json").read_text())
    tr, tc = d["transfer"], c["transfer"]
    checks = {
        "stage 1 used the frozen D subset": s1["subset_sha256"] == audit["frozen_sha256"]
                                            == hashlib.sha256(subset.read_bytes()).hexdigest(),
        "stage 1 held out the planned rows": s1["held_out_rows"] == n_hold and s1["train_rows"] == audit["rows"] - n_hold,
        "stage 1 learned (held-out accuracy >= 0.9 and higher than before)":
            s1["held_out_accuracy_after"] >= 0.9 and s1["held_out_accuracy_after"] > s1["held_out_accuracy_before"],
        "stage 1 loss is finite": all(math.isfinite(x) for _, x in s1["loss_log"]),
        "D loaded the stage-1 encoder of this seed": tr["encoder_init_sha256"] == s1["encoder_sha256"],
        "head start is the same as C (and A, B) of this seed": tr["head_init_sha256"] == tc["head_init_sha256"],
        "head unchanged by the encoder load": tr["head_after_encoder_load_sha256"] == tr["head_init_sha256"],
        "the Hungarian rows are the frozen rows": tr["hu_extra_sha256"] == tc["hu_extra_sha256"]
                                                  and tr["hu_extra_rows"] == 75,
        "trained on 4,545 + 75 rows": d["train_pages"] == TRAIN_ROWS + 75,
        "validation part is the same as C": np.array_equal(np.load(RESULTS / f"ft-{run}-val-index.npy"),
                                                           np.load(RESULTS / f"ft-mmbert-base-plain-512+{HU_EXTRA}-ppC-s{args.seed}-f{FOLD}-val-index.npy")),
        "validation and test scores are finite": bool(np.isfinite(np.load(RESULTS / f"ft-{run}-val.npy")).all()
                                                      and np.isfinite(np.load(RESULTS / f"ft-{run}-test.npy")).all()),
    }
    if args.log:
        text = Path(args.log).read_text(encoding="utf-8", errors="replace")
        checks["the log has no traceback and no NaN"] = "Traceback" not in text and " nan" not in text.lower()
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(json.dumps({"seed": args.seed, "stage1_minutes": s1["minutes"], "held_out_accuracy":
                      [s1["held_out_accuracy_before"], s1["held_out_accuracy_after"]],
                      "train_minutes": d.get("train_minutes"), "valid": all(checks.values())}))
    sys.exit(0 if all(checks.values()) else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage1", "train", "headhash", "verify"))
    ap.add_argument("--arm", choices=("A", "B", "C", "D"))
    ap.add_argument("--subset", choices=tuple(SUBSETS), default="intl")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--log", default="")
    args = ap.parse_args()
    {"stage1": cmd_stage1, "train": cmd_train, "headhash": cmd_headhash, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
