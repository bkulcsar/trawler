"""Pack and fetch the Trawler research and training data (a GitHub release, not git).

    python research/data_release.py pack  [--out dist/data-hu-2026-12]   on the Dev Box: build the archives
    python research/data_release.py fetch [--force]                     anywhere: download, check, extract

The data is too large for git (single files over 100 MB), so it is a GitHub release with the
tag in `research/data-release.json`. That file pins the URL, the size and the SHA-256 of each
archive; `fetch` extracts an archive only if its hash matches. Each archive holds paths under
`data/` (the layout of the Dev Box), so the research scripts find the files where they expect them.

Content and licenses: research/DATA.md. The release includes the pages of the prospective
holdout window (first_scan on or after 2026-12-08); the user decided this on 2026-12-19.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PIN = Path(__file__).with_name("data-release.json")
TAG = "data-hu-2026-12"
REPO = "bkulcsar/trawler"

# archive name -> paths under ROOT (files or folders). SQLite files are copied with the backup API.
CONTENT = {
    "trawler-data-stores-hu-2026-12.tar.gz": [
        "data/backfill.db", "data/labels.db", "data/gap.db", "data/collector.db",
        "data/research/bert/research-copy.db", "data/research/bert/data-research/trawler.db",
    ],
    "trawler-data-research-hu-2026-12.tar.gz": [
        "data/research/bert/dataset.jsonl.gz", "data/research/bert/fulltext.jsonl.gz",
        "data/research/bert/phreshphish_hu.jsonl.gz", "data/research/bert/phreshphish_hu_clean.jsonl.gz",
        "data/research/bert/phreshphish_hu_c.jsonl.gz", "data/research/bert/phreshphish_intl.jsonl.gz",
        "data/research/bert/phreshphish_intl_d.jsonl.gz", "data/research/bert/pp_hu_index.json",
        "data/research/bert/exclude.json.gz", "data/research/bert/research-devbox.yaml",
        "data/research/bert/data-research/exclude.json.gz",
        "data/research/bert/gap", "data/research/bert/pp-intl", "data/research/bert/pp-scale",
        "data/research/bert/c1", "data/research/bert/c2", "data/research/bert/tag-search",
    ],
    "trawler-data-labels-hu-2026-12.tar.gz": [
        "data/llm_cache",
        "data/classifier/features.jsonl.gz", "data/classifier/kits.jsonl.gz",
        "data/classifier/predictions.npz", "data/classifier/report.json",
        "data/top-1m.csv", "data/top-1m.source.txt", "data/psl_cache",
    ],
}
NOT_ALLOWED = (".key", ".joblib", ".pkl", ".pickle", "-wal", "-shm", ".env")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _files(rel: str) -> list[Path]:
    p = ROOT / rel
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(x for x in p.rglob("*") if x.is_file())
    sys.exit(f"missing: {p}")


def _sqlite_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    a = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=60)
    b = sqlite3.connect(dst)
    with b:
        a.backup(b)                 # a consistent copy (the WAL content included)
    b.execute("PRAGMA journal_mode=DELETE")
    a.close()
    b.close()


def pack(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    stage = out / "stage"
    shutil.rmtree(stage, ignore_errors=True)
    assets = []
    for name, paths in CONTENT.items():
        files = []
        for rel in paths:
            for f in _files(rel):
                r = f.relative_to(ROOT).as_posix()
                if r.endswith(NOT_ALLOWED):
                    continue
                if f.suffix == ".db":
                    dst = stage / r
                    _sqlite_copy(f, dst)
                    files.append((dst, r))
                else:
                    files.append((f, r))
        files.append((ROOT / "research" / "DATA.md", "data/DATA-RELEASE.md"))
        path = out / name
        with tarfile.open(path, "w:gz", format=tarfile.PAX_FORMAT, compresslevel=6) as tar:
            for src, arc in files:
                ti = tar.gettarinfo(src, arcname=arc)
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                ti.mode = 0o644
                with open(src, "rb") as fh:
                    tar.addfile(ti, fh)
        assets.append({"name": name, "url": f"https://github.com/{REPO}/releases/download/{TAG}/{name}",
                       "size": path.stat().st_size, "sha256": sha256(path), "files": len(files)})
        print(f"{name}: {len(files)} files, {path.stat().st_size / 2 ** 20:.1f} MB")
    shutil.rmtree(stage, ignore_errors=True)
    (out / "SHA256SUMS").write_text("".join(f"{a['sha256']}  {a['name']}\n" for a in assets),
                                    encoding="utf-8", newline="\n")
    PIN.write_text(json.dumps({"tag": TAG, "assets": assets}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"written {PIN.relative_to(ROOT)} and {out / 'SHA256SUMS'}")


def _extract(archive: Path, force: bool) -> tuple[int, int]:
    done = skipped = 0
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != "data":
                sys.exit(f"{archive.name}: unsafe path {m.name!r}")
            if not (m.isfile() or m.isdir()):
                sys.exit(f"{archive.name}: {m.name!r} is not a regular file")
        todo = []
        for m in members:
            if m.isfile() and (ROOT / m.name).exists() and not force:
                skipped += 1
                continue
            todo.append(m)
        tar.extractall(ROOT, members=todo, filter="data")
        done = sum(1 for m in todo if m.isfile())
    return done, skipped


def fetch(force: bool, keep: bool) -> None:
    from trawler.hybrid.release import ModelRelease, ReleaseError, download
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    cache = ROOT / "data" / ".downloads"
    marker = ROOT / "data" / f".{pin['tag']}.json"
    have = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    for a in pin["assets"]:
        if have.get(a["name"]) == a["sha256"] and not force:
            print(f"{a['name']}: extracted already")
            continue
        free = shutil.disk_usage(ROOT).free
        if free < a["size"] * 5:
            sys.exit(f"{free / 2 ** 30:.1f} GB free; {a['name']} needs about {a['size'] * 5 / 2 ** 30:.1f} GB")
        r = ModelRelease(tag=pin["tag"], name=a["name"], asset=a["name"], url=a["url"], size=a["size"],
                         sha256=a["sha256"], manifest_sha256="", variants=())
        print(f"{a['name']}: downloading {a['size'] / 2 ** 20:,.0f} MB")
        try:
            path = download(r, cache, lambda m: print(m, flush=True))
        except ReleaseError as e:
            sys.exit(f"{a['name']}: {e}")
        n, skipped = _extract(path, force)
        print(f"{a['name']}: {n} files extracted" + (f", {skipped} existing files kept (--force to replace)"
                                                    if skipped else ""))
        have[a["name"]] = a["sha256"]
        marker.write_text(json.dumps(have, indent=1), encoding="utf-8")
        if not keep:
            path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("pack", "fetch"))
    ap.add_argument("--out", default=str(ROOT / "dist" / TAG), help="pack: the output folder")
    ap.add_argument("--force", action="store_true", help="fetch: download again and replace existing files")
    ap.add_argument("--keep-archives", action="store_true", help="fetch: keep the downloaded archives")
    a = ap.parse_args()
    os.chdir(ROOT)
    pack(Path(a.out)) if a.action == "pack" else fetch(a.force, a.keep_archives)


if __name__ == "__main__":
    main()
