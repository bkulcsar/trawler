"""Download and install a model release from GitHub Releases (public, no authentication).

The trusted values come from `releases.json` in this package: for each model release, the asset
URL, its size and its SHA-256, and the SHA-256 of the manifest inside it. A downloaded archive
is installed only if its hash is the recorded hash. Then each model file is checked against the
manifest hashes (`check_files`) before the new folder replaces the old one.

    models/<name>/                the installed model (the config names it: hybrid.model)
    models/<name>.old/            the model that the last install replaced (for `model rollback`)
    models/.downloads/            partial downloads (`*.part`, resumed after an interruption)
    models/.staging-<name>/       an archive that is being checked (removed after the install)

The working model stays in place until the replacement passes all the checks.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import ArtifactError, check_files, read_manifest, sha256

RELEASES_FILE = Path(__file__).with_name("releases.json")
INSTALLED = "INSTALLED.json"          # written into the model folder; not in the manifest
CHUNK = 1 << 20
RETRIES = 5
TIMEOUT = 60


class ReleaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelRelease:
    tag: str                # the GitHub release tag, for example model-hu-2026-12
    name: str               # the model folder name, for example hybrid-hu-2026-12
    asset: str
    url: str
    size: int
    sha256: str             # of the archive
    manifest_sha256: str    # of manifest.json inside the archive
    variants: tuple[str, ...]


def releases(path: Path = RELEASES_FILE) -> tuple[str, dict[str, ModelRelease]]:
    """(default tag, {tag: release}) from the pinned release list of this application."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for tag, r in raw["releases"].items():
        out[tag] = ModelRelease(tag=tag, name=r["name"], asset=r["asset"], url=r["url"], size=int(r["size"]),
                                sha256=r["sha256"].lower(), manifest_sha256=r["manifest_sha256"].lower(),
                                variants=tuple(r["variants"]))
    if raw["default"] not in out:
        raise ReleaseError(f"{path}: the default {raw['default']!r} is not in the list")
    return raw["default"], out


def resolve(version: str | None, path: Path = RELEASES_FILE) -> ModelRelease:
    """A release by its tag or its model name; None gives the pinned default."""
    default, rel = releases(path)
    if not version:
        return rel[default]
    for r in rel.values():
        if version in (r.tag, r.name):
            return r
    raise ReleaseError(f"unknown model version {version!r}; this Trawler knows: {', '.join(sorted(rel))}")


def verify_folder(folder: Path, r: ModelRelease) -> None:
    """Raise ArtifactError unless the folder holds this release and all its files match the hashes."""
    folder = Path(folder)
    m = read_manifest(folder)
    got = sha256(folder / "manifest.json")
    if got != r.manifest_sha256:
        raise ArtifactError(f"{folder}: the manifest is not the manifest of {r.tag}")
    if m.get("name") != r.name:
        raise ArtifactError(f"{folder}: model {m.get('name')!r}, expected {r.name!r}")
    for v in r.variants:
        check_files(folder, m, v)


def installed(folder: Path, r: ModelRelease) -> bool:
    try:
        verify_folder(folder, r)
        return True
    except (ArtifactError, OSError, KeyError, ValueError):
        return False


# ------------------------------------------------------------------ download

class Progress:
    """Short progress lines (not a terminal bar: logs of systemd and of cloud setups stay readable)."""

    def __init__(self, total: int, out: Callable[[str], None], every_s: float = 5.0) -> None:
        self.total, self.out, self.every_s = total, out, every_s
        self.t0 = self.last = time.monotonic()
        self.start_bytes = 0

    def __call__(self, done: int, final: bool = False) -> None:
        now = time.monotonic()
        if not final and now - self.last < self.every_s:
            return
        self.last = now
        rate = (done - self.start_bytes) / max(now - self.t0, 1e-6) / 2 ** 20
        self.out(f"  {done / 2 ** 20:,.0f} / {self.total / 2 ** 20:,.0f} MB ({100 * done / max(self.total, 1):.0f}%), "
                 f"{rate:.1f} MB/s")


def _open(url: str, offset: int):
    req = urllib.request.Request(url, headers={"User-Agent": "trawler-model-download",
                                               "Accept": "application/octet-stream"})
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    return urllib.request.urlopen(req, timeout=TIMEOUT)


def download(r: ModelRelease, folder: Path, out: Callable[[str], None] = print,
             url: str | None = None) -> Path:
    """Download the archive into folder (resume a partial file), then check its size and SHA-256.
    Returns the checked archive. A wrong archive is deleted and raises ReleaseError."""
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / r.asset
    if final.is_file() and final.stat().st_size == r.size and sha256(final) == r.sha256:
        out(f"  {r.asset}: downloaded already, hash ok")
        return final
    part = folder / (r.asset + ".part")
    url = url or r.url
    prog = Progress(r.size, out)
    attempt = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > r.size:
            part.unlink()
            have = 0
        if have == r.size:
            break
        prog.start_bytes = have
        prog.t0 = time.monotonic()
        try:
            with _open(url, have) as resp:
                status = getattr(resp, "status", 200)
                if have and status != 206:          # the server ignored the range: start again
                    have = 0
                mode = "ab" if have else "wb"
                if have:
                    out(f"  resume at {have / 2 ** 20:,.0f} MB")
                with open(part, mode) as f:
                    done = have
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        f.write(block)
                        done += len(block)
                        prog(done)
            prog(part.stat().st_size, final=True)
            if part.stat().st_size >= r.size:
                break
            raise ReleaseError("the connection closed before the end of the file")
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:              # range not satisfiable: the part is bad
                part.unlink(missing_ok=True)
                continue
            if e.code in (403, 404):
                raise ReleaseError(f"{url}: HTTP {e.code}. Is the release {r.tag} public, with the asset "
                                   f"{r.asset}?") from e
            err = e
        except (urllib.error.URLError, http.client.HTTPException, OSError, ReleaseError) as e:
            err = e
        else:
            continue
        attempt += 1
        if attempt > RETRIES:
            raise ReleaseError(f"the download stopped {attempt} times; the last error: {err}. Run the "
                               f"command again to continue from {part.stat().st_size if part.exists() else 0:,} "
                               f"bytes.") from err
        wait = min(2 ** attempt, 30)
        out(f"  download error ({err}); retry {attempt}/{RETRIES} in {wait} s")
        time.sleep(wait)
    out("  checking the SHA-256 of the archive")
    got = sha256(part)
    if got != r.sha256:
        part.unlink()
        raise ReleaseError(f"{r.asset}: SHA-256 {got} is not the recorded {r.sha256}. The file was deleted. "
                           f"Do not install it.")
    os.replace(part, final)
    return final


# ------------------------------------------------------------------ extract and install

def safe_extract(archive: Path, dest: Path, top: str) -> Path:
    """Extract only regular files and folders under top/ (no links, no absolute paths, no '..')."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != top:
                raise ReleaseError(f"{archive.name}: unsafe or unexpected path {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise ReleaseError(f"{archive.name}: {m.name!r} is not a regular file or folder")
        tar.extractall(dest, members=members, filter="data")
    return dest / top


def _lock(models: Path) -> Path:
    from ..pipeline import lock_owner_alive
    lock = models / ".download.lock"
    if lock.exists() and lock_owner_alive(lock):
        raise ReleaseError(f"another model download runs ({lock}). Wait, or delete the file if it is stale.")
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return lock


def install(models: Path, version: str | None = None, force: bool = False, keep_archive: bool = False,
            out: Callable[[str], None] = print, path: Path = RELEASES_FILE, url: str | None = None) -> dict:
    """Install a model release into models/<name>. Skip it if it is installed and correct."""
    r = resolve(version, path)
    models = Path(models)
    models.mkdir(parents=True, exist_ok=True)
    target = models / r.name
    if not force and target.is_dir():
        out(f"{r.tag}: checking the installed model in {target}")
        if installed(target, r):
            out(f"{r.tag}: installed already, all hashes ok")
            return {"tag": r.tag, "name": r.name, "folder": str(target), "action": "none"}
        out(f"{r.tag}: the installed folder does not match the release; it will be replaced")
    need = int(r.size * 2.1) + (2 ** 28)          # the archive, the extracted copy and a margin
    free = shutil.disk_usage(models).free
    if free < need:
        raise ReleaseError(f"{free / 2 ** 30:.1f} GB free in {models}; the install needs about "
                           f"{need / 2 ** 30:.1f} GB")
    lock = _lock(models)
    staging = models / f".staging-{r.name}"
    old = models / f"{r.name}.old"
    try:
        out(f"{r.tag}: downloading {r.asset} ({r.size / 2 ** 20:,.0f} MB)")
        archive = download(r, models / ".downloads", out, url)
        out(f"{r.tag}: extracting")
        shutil.rmtree(staging, ignore_errors=True)
        new = safe_extract(archive, staging, r.name)
        out(f"{r.tag}: checking the model files against the manifest")
        try:
            verify_folder(new, r)
        except ArtifactError as e:
            raise ReleaseError(f"the downloaded model does not pass the checks: {e}") from e
        (new / INSTALLED).write_text(json.dumps(
            {"tag": r.tag, "asset": r.asset, "sha256": r.sha256, "url": url or r.url,
             "installed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1), encoding="utf-8")
        if target.exists():
            shutil.rmtree(old, ignore_errors=True)
            os.replace(target, old)
        try:
            os.replace(new, target)
        except OSError:
            if old.exists() and not target.exists():
                os.replace(old, target)          # put the working model back
            raise
        out(f"{r.tag}: installed in {target}" + (f" (the earlier folder is {old})" if old.exists() else ""))
        if not keep_archive:
            archive.unlink(missing_ok=True)
        return {"tag": r.tag, "name": r.name, "folder": str(target), "action": "installed"}
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        lock.unlink(missing_ok=True)


def rollback(models: Path, name: str, out: Callable[[str], None] = print) -> None:
    """Swap models/<name> and models/<name>.old (the model that the last install replaced)."""
    models = Path(models)
    cur, old = models / name, models / f"{name}.old"
    if not old.is_dir():
        raise ReleaseError(f"no earlier model {old}")
    try:
        read_manifest(old)
    except ArtifactError as e:
        raise ReleaseError(f"{old} is not a usable model: {e}") from e
    tmp = models / f".rollback-{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    if cur.exists():
        os.replace(cur, tmp)
    os.replace(old, cur)
    if tmp.exists():
        os.replace(tmp, old)
    out(f"{name}: the earlier model is back in {cur}" + (f"; the replaced one is {old}" if old.exists() else ""))


def listing(models: Path, configured: str, path: Path = RELEASES_FILE) -> list[dict]:
    default, rel = releases(path)
    rows = []
    for r in rel.values():
        folder = Path(models) / r.name
        info = {}
        if (folder / INSTALLED).is_file():
            try:
                info = json.loads((folder / INSTALLED).read_text(encoding="utf-8"))
            except ValueError:
                info = {}
        rows.append({"tag": r.tag, "name": r.name, "default": r.tag == default, "configured": r.name == configured,
                     "present": folder.is_dir(), "earlier_copy": (Path(models) / f"{r.name}.old").is_dir(),
                     "installed_at": info.get("installed"), "size_mb": round(r.size / 2 ** 20, 1)})
    return rows


def stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
