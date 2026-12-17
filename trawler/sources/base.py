"""The interface of a source adapter.

A source finds candidate pages for a country pack and gives the stored evidence of each one.
To add a source, write a class with these methods and set it in the config, by its name or by
its Python path (for example `source.type: mypackage.mysource:MySource`).

Rules:
- Never open a candidate page. Give only evidence that the source already stored.
- Leave out the verdicts of the source and of other people (see trawler.snapshot).
- Respect the limits of the service: stop when `budget` searches are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..snapshot import Candidate, Snapshot


@dataclass
class Discovery:
    candidates: list[Candidate] = field(default_factory=list)
    searches: int = 0           # the searches (API calls) that this discovery used
    complete: bool = True       # False if the budget or a rate limit stopped it before the end
    note: str = ""


class Source(Protocol):
    name: str

    def discover(self, pack, since: str, until: str, budget: int) -> Discovery:
        """The pages of the pack (its languages, its brand titles) scanned between `since` and
        `until` (ISO 8601 UTC). The same hostname can come more than once."""
        ...

    def similar(self, title: str, since: str, until: str, budget: int) -> Discovery:
        """Pages with the same title: other copies of a kit. Return an empty Discovery if the
        source cannot search titles."""
        ...

    def snapshot(self, candidate: Candidate) -> Snapshot | None:
        """The stored evidence of the scan, or None if the source has none."""
        ...

    def screenshot(self, candidate: Candidate) -> bytes | None:
        """The PNG screenshot of the scan, or None. Used by the LLM and the review page."""
        ...
