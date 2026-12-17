"""Load and check the brand list of a pack (brands.yaml).

Scope: national (the brand operates only in the country of the pack) or international.
Lures: the list "english" holds the international lure words; every other list (for example
"local", or the name of the language) holds the lure words of the country.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .normalise import clean

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "packs" / "hu" / "brands.yaml"

# Tokens with this many characters or more use substring and fuzzy matching.
LONG_TOKEN_MIN = 6

VALID_SCOPES = {"national", "international"}
SCOPE_ALIASES = {"hungary": "national"}   # the name of the first version


class WatchlistError(ValueError):
    """The watchlist file has an error."""


@dataclass(frozen=True)
class Brand:
    id: str
    name: str
    group: str
    scope: str
    domains: tuple[str, ...]
    long_tokens: tuple[str, ...]
    short_tokens: tuple[str, ...]  # includes exact_tokens
    exact_tokens: frozenset[str] = frozenset()
    ignore_words: tuple[str, ...] = ()
    lures: tuple[str, ...] = ()


@dataclass
class Watchlist:
    brands: list[Brand]
    lures: tuple[str, ...]  # all global lures
    abused_tlds: frozenset[str]
    local_lures: frozenset[str] = frozenset()   # the lure words of the country
    allowlist: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        self.allowlist = frozenset(d for b in self.brands for d in b.domains)

    def brand(self, brand_id: str) -> Brand:
        for b in self.brands:
            if b.id == brand_id:
                return b
        raise KeyError(brand_id)


def _check_normalised(value: str, where: str) -> str:
    if clean(value) != value:
        raise WatchlistError(f"{where}: '{value}' is not normalised; use '{clean(value)}'")
    return value


def load(path: Path | str = DEFAULT_PATH) -> Watchlist:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    glob = data.get("global", {})

    lures: list[str] = []
    local: list[str] = []
    for language, words in (glob.get("lures") or {}).items():
        checked = [_check_normalised(w, "global lure") for w in words or []]
        lures.extend(checked)
        if language != "english":
            local.extend(checked)

    brands: list[Brand] = []
    seen_ids: set[str] = set()
    token_owner: dict[str, str] = {}
    for entry in data.get("brands", []):
        bid = entry["id"]
        if bid in seen_ids:
            raise WatchlistError(f"duplicate brand id '{bid}'")
        seen_ids.add(bid)
        scope = SCOPE_ALIASES.get(entry.get("scope"), entry.get("scope"))
        if scope not in VALID_SCOPES:
            raise WatchlistError(f"{bid}: scope must be one of {sorted(VALID_SCOPES)}")
        if not entry.get("domains"):
            raise WatchlistError(f"{bid}: needs at least one legitimate domain")

        tokens = [_check_normalised(t, f"{bid} token") for t in entry.get("tokens", [])]
        exact = [_check_normalised(t, f"{bid} exact token") for t in entry.get("exact_tokens", [])]
        for t in tokens + exact:
            if t in token_owner:
                raise WatchlistError(f"token '{t}' is in both '{token_owner[t]}' and '{bid}'")
            token_owner[t] = bid

        long_tokens = tuple(t for t in tokens if len(t) >= LONG_TOKEN_MIN)
        short_tokens = tuple([t for t in tokens if len(t) < LONG_TOKEN_MIN] + exact)

        brands.append(
            Brand(
                id=bid,
                name=entry["name"],
                group=entry["group"],
                scope=scope,
                domains=tuple(d.lower() for d in entry["domains"]),
                long_tokens=long_tokens,
                short_tokens=short_tokens,
                exact_tokens=frozenset(exact),
                ignore_words=tuple(
                    _check_normalised(w, f"{bid} ignore word") for w in entry.get("ignore_words", [])
                ),
                lures=tuple(_check_normalised(w, f"{bid} lure") for w in entry.get("lures", [])),
            )
        )

    return Watchlist(
        brands=brands,
        lures=tuple(dict.fromkeys(lures)),
        abused_tlds=frozenset(t.lower().lstrip(".") for t in glob.get("abused_tlds", [])),
        local_lures=frozenset(local),
    )
