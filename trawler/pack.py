"""Load a country pack: local knowledge for one country.

A pack is a folder with pack.yaml and its brand list. The built-in packs are in trawler/packs/.
`load("hu")` loads a built-in pack; `load("path/to/my-pack")` loads a pack folder of your own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from trawler.match.watchlist import Watchlist, load as load_watchlist

PACKS = Path(__file__).resolve().parent / "packs"


@dataclass
class Pack:
    country: str
    country_name: str
    languages: list[str]
    institutions: list[str]
    typical_scams: list[str]
    verify_hints: list[str]
    gambling_authority: str
    licensed_gambling: frozenset[str]
    watchlist: Watchlist
    title_phrases: dict[str, list[str]] = field(default_factory=dict)
    lure_words: list[str] = field(default_factory=list)
    gambling_words: list[str] = field(default_factory=list)
    intl_brands: list[str] = field(default_factory=list)  # a brand sign only on a pack-language page
    tlds: list[str] = field(default_factory=list)      # the top-level domains of the country

    @property
    def country_tokens(self) -> tuple[str, ...]:
        """The country code and the top-level domains: a hostname label "hu" points at Hungary."""
        return tuple(dict.fromkeys([self.country.lower(), *self.tlds]))

    def brand_ids(self) -> list[str]:
        return [b.id for b in self.watchlist.brands]

    def brand_table(self) -> str:
        """One line for each brand: id, name, group, legitimate domains."""
        return "\n".join(
            f"- {b.id} | {b.name} | {b.group} | {', '.join(b.domains)}" for b in self.watchlist.brands
        )

    @property
    def legitimate_domains(self) -> frozenset[str]:
        """Registered domains that the collector never lists: brand domains and licensed operators."""
        return self.watchlist.allowlist | self.licensed_gambling


def pack_dir(name: str) -> Path:
    """The folder of a pack: a built-in pack by its country code, or a folder path."""
    built_in = PACKS / name
    if built_in.joinpath("pack.yaml").exists():
        return built_in
    folder = Path(name)
    if folder.joinpath("pack.yaml").exists():
        return folder
    raise SystemExit(f"no pack {name!r}: use a built-in pack ({', '.join(available())}) or a folder with pack.yaml")


def available() -> list[str]:
    return sorted(p.parent.name for p in PACKS.glob("*/pack.yaml"))


def load(country: str = "hu") -> Pack:
    folder = pack_dir(country)
    raw = yaml.safe_load((folder / "pack.yaml").read_text(encoding="utf-8"))
    gambling = raw.get("gambling", {})
    return Pack(
        country=raw["country"],
        country_name=raw["country_name"],
        languages=list(raw["languages"]),
        institutions=list(raw.get("institutions", [])),
        typical_scams=list(raw.get("typical_scams", [])),
        verify_hints=list(raw.get("verify_hints", [])),
        gambling_authority=gambling.get("authority", ""),
        licensed_gambling=frozenset(gambling.get("licensed_domains", [])),
        watchlist=load_watchlist(folder / raw["brands_file"]),
        title_phrases={k: list(v) for k, v in (raw.get("title_phrases") or {}).items()},
        lure_words=list(raw.get("lure_words", [])),
        gambling_words=list(raw.get("gambling_words", [])),
        intl_brands=list(raw.get("intl_brands", [])),
        tlds=[str(t).lower().lstrip(".") for t in raw.get("tlds") or []],
    )
