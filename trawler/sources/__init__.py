"""Source adapters. `get("urlscan", key=...)` or `get("mypackage.mysource:MySource", ...)`."""

from __future__ import annotations

import importlib

from .base import Discovery, Source

BUILT_IN = {"urlscan": "trawler.sources.urlscan:UrlscanSource", "offline": "trawler.sources.offline:OfflineSource"}


def get(name: str, **options) -> Source:
    path = BUILT_IN.get(name, name)
    module, sep, cls = path.partition(":")
    if not sep:
        raise ValueError(f"unknown source {name!r}: use one of {sorted(BUILT_IN)} or 'module.path:ClassName'")
    return getattr(importlib.import_module(module), cls)(**options)


__all__ = ["BUILT_IN", "Discovery", "Source", "get"]
