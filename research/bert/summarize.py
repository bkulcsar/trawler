"""Copy the aggregate research results into research/bert/summary/ (for the repository).

Only counts, rates, thresholds and hashes. Page lists are removed (the `cases` of gap-eval.json
have scan id prefixes). The script stops if a copy holds a hostname-like string, a full scan id,
an e-mail address or a key-like string.

    research/.venv/Scripts/python research/bert/summarize.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

R = Path("data/research/bert/results")
OUT = Path(__file__).parent / "summary"
FILES = ["gap-replay.json", "gap-eval.json", "gap-standalone.json", "audit-input.json", "route-diag.json",
         "b-counts.json", "c1-coverage.json", "prod-s3-gap.json", "c2-input-check.json",
         "pair-eval-A-C2.json"]
DROP = {"cases"}
BAD = [re.compile(p, re.I) for p in (
    r"\b[a-z0-9-]+\.(hu|com|net|org|eu|io|info|online|site|shop|store|xyz|top|app|live|pro|club)\b",
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    r"[\w.+-]+@[\w-]+\.[\w.]+", r"sk-ant", r"api[_-]?key\"?\s*:")]
ALLOWED = {"model_index.json", "data/research", "trawler/packs", "hu-2026-11.zip"}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in DROP}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for f in FILES:
        src = R / f
        if not src.exists():
            print("missing (skipped):", f)
            continue
        text = json.dumps(clean(json.loads(src.read_text(encoding="utf-8"))), indent=1, ensure_ascii=False)
        probe = text
        for a in ALLOWED:
            probe = probe.replace(a, "")
        hits = [m.group(0) for rx in BAD for m in rx.finditer(probe)]
        hits = [h for h in hits if not h.endswith((".py", ".json", ".npy", ".npz", ".yaml", ".db"))]
        if hits:
            sys.exit(f"{f}: possible sensitive strings {hits[:5]}: not copied")
        (OUT / f).write_text(text + "\n", encoding="utf-8")
        print("copied:", f)


if __name__ == "__main__":
    main()
