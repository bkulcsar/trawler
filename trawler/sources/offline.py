"""The offline source: it finds nothing and downloads nothing.

Use it on a development computer, in tests, and for a store of imported pages: the pipeline then
works only on the pages that are already in the store (with their saved evidence).
"""

from __future__ import annotations

from ..snapshot import Candidate, Snapshot
from .base import Discovery


class OfflineSource:
    name = "offline"

    def __init__(self, key: str | None = None, **_) -> None:
        pass

    def discover(self, pack, since: str, until: str, budget: int) -> Discovery:
        return Discovery(note="offline source: no discovery")

    def similar(self, title: str, since: str, until: str, budget: int) -> Discovery:
        return Discovery()

    def snapshot(self, candidate: Candidate) -> Snapshot | None:
        return None

    def screenshot(self, candidate: Candidate) -> bytes | None:
        return None
