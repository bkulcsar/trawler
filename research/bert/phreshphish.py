"""The Hungarian rows of PhreshPhish (CC BY 4.0, anti-phishing research use), as extra training data.

DuckDB reads the Parquet files over HTTP and keeps only the rows with lang = 'hu'. The rows
are converted with the page reader of Trawler, in the same input form as export.py. They are
for training only, never for the test sets. Output: data/research/bert/phreshphish_hu.jsonl.gz.

    research/.venv/Scripts/python research/bert/phreshphish.py
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import duckdb

sys.path.insert(0, str(Path(__file__).parent))
from export import brand_line  # noqa: E402
from trawler.evidence import page_text  # noqa: E402
from trawler.pack import load as load_pack  # noqa: E402
from trawler.stages.filter import Filter  # noqa: E402

SRC = "read_parquet('hf://datasets/phreshphish/phreshphish/data/*.parquet', filename=true)"
OUT = Path("data/research/bert/phreshphish_hu.jsonl.gz")
LABEL = {"phish": ("scam", 2), "benign": ("legit", 0)}


INDEX = Path("data/research/bert/pp_hu_index.json")   # file -> row numbers of the lang = 'hu' rows


def fetch() -> list[tuple]:
    """Read only the files with Hungarian rows, one at a time, with a pause after HTTP 429.
    Without an HF token, Hugging Face limits the requests of one IP address."""
    import time
    index = json.loads(INDEX.read_text())
    c = duckdb.connect()
    c.sql("SET threads=2")
    rows: list[tuple] = []
    for k, (file, numbers) in enumerate(sorted(index.items())):
        for attempt in range(6):
            try:
                rows += c.sql(
                    f"select sha256, url, html, label, target, cast(date as varchar) d, "
                    f"regexp_extract(filename, '(train|test)') split "
                    f"from read_parquet('{file}', filename=true, file_row_number=true) "
                    f"where file_row_number in ({', '.join(map(str, numbers))}) and lang = 'hu'").fetchall()
                break
            except Exception as e:  # noqa: BLE001 - HTTP 429 and network errors: wait and try again
                if attempt == 5:
                    raise
                print(f"  {file.rsplit('/', 1)[-1]}: {str(e)[:60]}; wait 90 s", flush=True)
                time.sleep(90)
        print(f"  {k + 1}/{len(index)} files, {len(rows)} rows", flush=True)
    return rows


def main() -> None:
    rows = fetch()
    flt = Filter(load_pack("hu"))
    brands = {b.id: b for b in flt.matcher.wl.brands}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(OUT, "wt", encoding="utf-8") as h:
        for sha, url, html, label, target, d, split in rows:
            try:
                parts = urlsplit(url if "://" in url else "https://" + url)
                host = (parts.hostname or "").lower()
            except ValueError:
                continue
            if not host or not html:
                continue
            pt = page_text(html, host)
            f = {"brand_in_title": False}
            inputs = pt.inputs or []
            other = any(fh != host for fh in pt.form_hosts)
            head = [f"url: {host}{parts.path}",
                    f"title: {_title(html)}",
                    f"description: {pt.description or 'none'}",
                    brand_line(host, f, flt, brands),
                    f"form: {', '.join(inputs[:12]) or 'none'} | posts to: "
                    f"{('other host' if other else 'same site') if inputs else 'no form'}"]
            body = pt.text or "(no saved page)"
            lab, y = LABEL[label]
            facts_line = "site: domain age unknown, certificate age unknown, unknown certificate, " \
                         "shared hosting unknown, redirect unknown, legal pages " \
                         f"{'yes' if pt.trust.policy_links else 'no'}, own email unknown, listed in top sites unknown"
            h.write(json.dumps({"uuid": "pp-" + sha[:16], "y": y, "label": lab, "raw": label, "target": target,
                                "source": "phreshphish", "split": split, "date": d,
                                "plain": "\n".join(head + ["---", body]),
                                "facts": "\n".join(head + [facts_line, "---", body])}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{len(rows)} Hungarian rows, {n} written -> {OUT}")


def _title(html: str) -> str:
    low = html.lower()
    a = low.find("<title")
    if a < 0:
        return ""
    a = low.find(">", a) + 1
    b = low.find("</title>", a)
    return " ".join(html[a:b if b > 0 else a + 200].split())[:200]


if __name__ == "__main__":
    main()
