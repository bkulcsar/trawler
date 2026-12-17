"""Build the release files for the Raspberry Pi on the Dev Box (no keys, no store, no research data).

    python deploy/build_bundle.py                    the app bundle (from the git commit HEAD)
    python deploy/build_bundle.py --model            also the model bundle (about 1.25 GB, fp32)
    python deploy/build_bundle.py --model --variant all   fp32 and int8 (about 1.55 GB)

Output in dist/ (git ignores it):
    trawler-app-<version>-<commit>.tar.gz     source, pinned requirements, deploy scripts, tests
    trawler-model-<name>-<variants>.tar       the classifier artifact folder (manifest, hashes inside),
                                              plus deploy/model/ (model card, license, notices)
    SHA256SUMS                                the hashes of the files above

The app bundle comes from `git archive HEAD`: commit first. A model bundle changes only with a new
model, so an update of the code copies only the small app bundle. Copy the files to the Pi (for
example through OneDrive), then on the Pi: bash install.sh <folder with the files>.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / "deploy" / "model"     # files added to every model archive (not in the manifest)
APP_PATHS = ["trawler", "tests", "deploy", "docs", "pyproject.toml", "requirements-pi.txt", "README.md", "LICENSE",
             "NOTICE", "SECURITY.md", "CONTRIBUTING.md", ".gitattributes"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def app_bundle(out: Path) -> Path:
    if git("status", "--porcelain", "--", *APP_PATHS):
        print("WARNING: uncommitted changes are NOT in the bundle (it is made from HEAD)", file=sys.stderr)
    commit = git("rev-parse", "--short=10", "HEAD")
    version = git("show", "HEAD:trawler/__init__.py").split('__version__ = "', 1)[1].split('"', 1)[0]
    name = f"trawler-app-{version}-{commit}"
    in_head = set(git("ls-tree", "--name-only", "HEAD").splitlines())
    if "requirements-pi.txt" not in in_head:
        sys.exit("requirements-pi.txt is not in HEAD: commit it first")
    paths = [p for p in APP_PATHS if p in in_head]
    raw = subprocess.run(["git", "archive", "--format=tar", f"--prefix={name}/", "HEAD", "--", *paths],
                         cwd=ROOT, check=True, capture_output=True).stdout
    path = out / f"{name}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        with tarfile.open(fileobj=io.BytesIO(raw)) as src:
            for m in src.getmembers():
                tar.addfile(m, src.extractfile(m) if m.isfile() else None)
        info = json.dumps({"version": version, "commit": git("rev-parse", "HEAD"),
                           "built": git("show", "-s", "--format=%cI", "HEAD")}, indent=1).encode()
        ti = tarfile.TarInfo(f"{name}/RELEASE.json")
        ti.size, ti.mode = len(info), 0o644
        tar.addfile(ti, io.BytesIO(info))
    return path


def model_bundle(out: Path, folder: Path, variants: list[str]) -> Path:
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    files = ["manifest.json", m["s3"]["file"], m["bert"]["tokenizer"]["file"], m.get("golden", "golden.json")]
    files += [m["bert"]["variants"][v]["file"] for v in variants]
    for f in files:
        if not (folder / f).is_file():
            sys.exit(f"missing {folder / f}")
    notices = sorted(p for p in NOTICES.iterdir() if p.is_file())     # model card, license, notices
    path = out / f"trawler-model-{m['name']}-{'-'.join(variants)}.tar"
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as tar:
        for src, arc in [(folder / f, f) for f in files] + [(p, p.name) for p in notices]:
            ti = tar.gettarinfo(src, arcname=f"{m['name']}/{arc}")
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            ti.mode = 0o644
            with open(src, "rb") as fh:
                tar.addfile(ti, fh)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist"))
    ap.add_argument("--model", action="store_true", help="also build the model bundle")
    ap.add_argument("--model-dir", default=str(ROOT / "data" / "models" / "hybrid-hu-2026-12"))
    ap.add_argument("--variant", choices=("fp32", "int8", "all"), default="fp32")
    ap.add_argument("--no-app", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    if not a.no_app:
        made.append(app_bundle(out))
    if a.model:
        made.append(model_bundle(out, Path(a.model_dir), ["fp32", "int8"] if a.variant == "all" else [a.variant]))
    sums = out / "SHA256SUMS"
    old = {}
    if sums.exists():
        for line in sums.read_text(encoding="utf-8").splitlines():
            h, _, n = line.partition("  ")
            if (out / n).exists():
                old[n] = h
    for p in made:
        old[p.name] = sha256(p)
    sums.write_text("".join(f"{h}  {n}\n" for n, h in sorted(old.items())), encoding="utf-8", newline="\n")
    for p in made:
        print(f"{p}  {p.stat().st_size / 2 ** 20:.1f} MB")
    print(f"{sums}")


if __name__ == "__main__":
    main()
