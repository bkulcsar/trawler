"""Settings that the web app can change: an overlay over trawler.yaml, with a change log.

Only safe settings are here: pause, the collection rate, the LLM switch and its limits, the audit
sample, the hybrid threads and variant. API keys, sources, providers, prices and model folders are
not: a person who gets into the web app must not be able to steal a key, redirect Trawler, or
raise the cost without a limit.

The overlay is data/settings.json. The worker reads it at the start of each cycle, so a change
takes effect at the next cycle, never in the middle of one. Each change goes into
data/settings-log.jsonl: when, which setting, the old and the new value.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from . import config, paths

# setting -> (kind, allowed values or (low, high))
SAFE: dict[str, tuple] = {
    "paused": ("bool", None),
    "source.searches_per_day": ("number", (1, 1000)),
    "source.every_minutes": ("number", (5, 1440)),
    "kits.enabled": ("bool", None),
    "hybrid.variant": ("choice", ("fp32", "int8")),
    "hybrid.threads": ("number", (1, 4)),
    "audit.local_sample": ("number", (0.0, 1.0)),
    "filter.llm_sample": ("number", (0.0, 1.0)),
    "llm.enabled": ("bool", None),
    "llm.daily_budget_usd": ("number", (0.0, 100.0)),
    "llm.monthly_budget_usd": ("number", (0.0, 1000.0)),
    "llm.max_pages_per_cycle": ("number", (1, 1000)),
}


class SettingsError(ValueError):
    pass


def overlay_path() -> Path:
    return paths.data("settings.json")


def log_path() -> Path:
    return paths.data("settings-log.jsonl")


def load() -> dict:
    """The overlay: {"kits.mode": "shadow", ...}."""
    try:
        d = json.loads(overlay_path().read_text(encoding="utf-8"))
        return {k: v for k, v in d.items() if k in SAFE}
    except (OSError, ValueError):
        return {}


def as_overrides(flat: dict) -> dict:
    """{"kits.mode": "x"} -> {"kits": {"mode": "x"}} for config.load. 'paused' is not a config setting."""
    out: dict = {}
    for key, value in flat.items():
        if key == "paused":
            continue
        node = out
        *parents, last = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value
    return out


def effective(config_path: str | Path | None) -> config.Config:
    """The config of the file with the overlay of the web app."""
    p = Path(config_path) if config_path else None
    return config.load(p if p and p.exists() else None, overrides=as_overrides(load()))


def paused() -> bool:
    return bool(load().get("paused"))


def _check(key: str, value):
    if key not in SAFE:
        raise SettingsError(f"{key}: this setting cannot be changed here")
    kind, allowed = SAFE[key]
    if value is None:
        return None                       # remove the override: the value of trawler.yaml again
    if kind == "choice":
        if value not in allowed:
            raise SettingsError(f"{key}: {value!r} is not one of {', '.join(allowed)}")
        return value
    if kind == "bool":
        if not isinstance(value, bool):
            raise SettingsError(f"{key}: must be true or false")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SettingsError(f"{key}: must be a number")
    low, high = allowed
    if not low <= float(value) <= high:
        raise SettingsError(f"{key}: must be between {low} and {high}")
    if isinstance(low, int) and isinstance(high, int):
        if float(value) != int(value):
            raise SettingsError(f"{key}: must be a whole number")
        return int(value)
    return float(value)


def change(config_path: str | Path | None, changes: dict, who: str = "web") -> dict:
    """Check and save changes (a value None removes an override). The whole config must still be
    valid. Return the new overlay."""
    old = load()
    new = dict(old)
    for key, value in changes.items():
        v = _check(key, value)
        if v is None:
            new.pop(key, None)
        else:
            new[key] = v
    p = Path(config_path) if config_path else None
    try:
        config.load(p if p and p.exists() else None, overrides=as_overrides(new))
    except config.ConfigError as e:
        raise SettingsError(str(e)) from e
    path = overlay_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(new, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(log_path(), "a", encoding="utf-8") as f:
        for key in sorted(set(old) | set(new)):
            if old.get(key) != new.get(key):
                f.write(json.dumps({"at": at, "who": who, "setting": key, "old": old.get(key),
                                    "new": new.get(key)}) + "\n")
    return new


def history(limit: int = 20) -> list[dict]:
    try:
        lines = log_path().read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return list(reversed(out))
