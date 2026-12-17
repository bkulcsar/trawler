"""The models: the model store, the local model files, and which model is active.

The model store is a list of trained models (model_index.json in the package) whose files are
assets of the GitHub releases of the project. `trawler model pull NAME` downloads a file and
checks its SHA-256 hash against the index. A model of the store loads only with that hash.

Local models are in data/models/NAME.zip. data/models/state.json says which model is active,
and which candidate model runs in shadow mode (training modes candidate and automatic).
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import paths

INDEX = Path(__file__).with_name("model_index.json")


class ModelError(ValueError):
    pass


def index() -> dict:
    return json.loads(INDEX.read_text(encoding="utf-8"))


def store_entry(name: str) -> dict | None:
    return next((m for m in index().get("models", []) if m["name"] == name), None)


def model_dir() -> Path:
    return paths.data("models")


def local_path(name: str) -> Path:
    return model_dir() / f"{name}.zip"


def local_models() -> list[str]:
    d = model_dir()
    return sorted(p.stem for p in d.glob("*.zip")) if d.is_dir() else []


def pull(name: str) -> Path:
    """Download a model of the store and check its hash. A file with a wrong hash is deleted."""
    from .classifier.modelfile import sha256
    entry = store_entry(name)
    if entry is None:
        raise ModelError(f"no model {name!r} in the model store")
    base = index()["base_url"].rstrip("/")
    if "OWNER" in base or not base.startswith("https://"):
        raise ModelError("the model store address is not set (model_index.json, base_url)")
    url = f"{base}/{entry.get('release', name)}/{entry['file']}"
    dest = local_path(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "trawler"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while block := resp.read(1 << 20):
            f.write(block)
    if sha256(tmp) != entry["sha256"]:
        tmp.unlink()
        raise ModelError(f"{name}: the downloaded file does not have the hash of the index; it is deleted")
    tmp.replace(dest)
    return dest


# --- Which model is active ---

def state_path() -> Path:
    return model_dir() / "state.json"


def get_state() -> dict:
    try:
        return json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def set_state(**changes) -> dict:
    s = {**get_state(), **changes}
    s = {k: v for k, v in s.items() if v is not None}
    state_path().parent.mkdir(parents=True, exist_ok=True)
    state_path().write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve(spec: str) -> tuple[Path, str | None]:
    """(file, expected SHA-256 or None) of a model: a store name ("store:NAME" or NAME), or a path."""
    name = spec.removeprefix("store:")
    entry = store_entry(name)
    if entry is not None or spec.startswith("store:"):
        path = local_path(name)
        if not path.exists():
            raise ModelError(f"model {name} is not downloaded: run trawler model pull {name}")
        return path, entry["sha256"] if entry else None
    path = Path(spec)
    if not path.exists() and local_path(spec).exists():
        path = local_path(spec)
    if not path.exists():
        raise ModelError(f"model file not found: {spec}")
    return path, None


def active_spec(configured: str) -> str:
    """The active model: the one of state.json, else the one of the config."""
    return get_state().get("active") or configured


def use(name: str) -> None:
    resolve(name)   # stops if the model does not exist
    set_state(active=name, active_since=now())


def promote() -> str:
    s = get_state()
    if not s.get("candidate"):
        raise ModelError("no candidate model")
    set_state(active=s["candidate"], active_since=now(), candidate=None, candidate_since=None,
              previous=s.get("active"))
    return s["candidate"]


def load(spec: str) -> dict:
    """The model {"model", "thresholds", "card"} of a store name or a path."""
    from .classifier import modelfile
    path, sha = resolve(spec)
    return modelfile.load(path, expect_sha256=sha)
