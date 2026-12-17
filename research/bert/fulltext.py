"""The full visible text of every page of the dataset, without the 4,000-character limit of
trawler.evidence (for the S3 text-length ablation). Output: data/research/bert/fulltext.jsonl.gz
(uuid, text). The same reader as export.py, only the limit is changed.

    research/.venv/Scripts/python research/bert/fulltext.py
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import trawler.evidence as evidence  # noqa: E402
from common import DATA, load  # noqa: E402
from export import DBS  # noqa: E402
from trawler.classifier import dataset  # noqa: E402

OUT = DATA / "fulltext.jsonl.gz"


def main() -> None:
    evidence.TEXT_LIMIT = 10 ** 9
    want = {r["uuid"] for r in load()}
    pages = {p.uuid: p for p in dataset.load(DBS, with_content=False)}
    by_name = {p.name: p for p in DBS}
    n = 0
    with gzip.open(OUT, "wt", encoding="utf-8") as h:
        for uuid in want:
            p = pages[uuid]
            snap = dataset.load_snapshot(by_name[p.store], p.uuid)
            text = evidence.page_text(snap.html, p.hostname).text if snap.html else ""
            h.write(json.dumps({"uuid": uuid, "text": text}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} pages -> {OUT}")


if __name__ == "__main__":
    main()
