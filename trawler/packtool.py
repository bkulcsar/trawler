"""Country packs: make a new pack from a template, and check a pack.

    trawler pack list               the built-in packs
    trawler pack new de --name Germany --language de     a new pack in packs/de/
    trawler pack check packs/de     errors (the pack does not load) and warnings (it is weak)

The guide is docs/packs.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .match.watchlist import WatchlistError

PACK_TEMPLATE = """\
# Country pack: {name}.
# All local knowledge of Trawler for this country is in this file and in brands.yaml.
# The guide: docs/packs.md. Check the pack with: trawler pack check {folder}

country: {code}                 # the ISO 3166 code of the country
country_name: {name}
languages: [{language}]         # ISO 639-1 codes of the page languages to watch
tlds: [{code}]                  # the top-level domains of the country
brands_file: brands.yaml

# Page-title phrases for each brand id (a source searches them on pages in other languages).
# Give accented and plain forms. Phrases of 3 characters or less need a page in a pack language.
title_phrases:
  TODO-brand-id: ["TODO Brand Name"]

# Words in a page title that make an old domain a risk (a hacked old site), in the language
# of the country: parcel, customs, fine, payment, login, card, refund ...
lure_words: [TODO]

# Words of casino pages in the language of the country.
gambling_words: [casino, slot, TODO]

# International brands that are NOT in brands.yaml. They are a brand sign only on a page in a
# pack language, because they are common on foreign pages.
intl_brands: [Facebook, Instagram, WhatsApp, Amazon, Netflix, Apple, iCloud, PayPal, Microsoft, Google]

# Context for the LLM: one fact on each line, in English.
institutions:
  - "TODO: the tax office is ... Its real site is ..."
  - "TODO: the national post is ... The parcel companies are ..."

typical_scams:
  - "TODO: an SMS about a parcel or a customs fee, with a link to a page that asks for card data."

# Local examples for the rules of the LLM. Add one when the review finds an error.
verify_hints: []

gambling:
  authority: "TODO: the gambling authority"
  # Domains of operators with a licence of this country. Take them from the official register.
  licensed_domains: []
"""

BRANDS_TEMPLATE = """\
# Brand list of the pack {name}.
#
# Each brand:
#   id            a stable identifier (lower case)
#   name          the display name
#   group         couriers | state | utilities | banks | marketplaces | telecom | other
#   scope         national = the brand operates only in this country; international = also abroad
#   domains       ALL legitimate registered domains of the brand. A page on one of these is never a scam.
#   tokens        strings to find in hostnames: lower case, no accents. 6 characters or more:
#                 substring and near spellings; shorter: a complete part of a label only
#   exact_tokens  short tokens that are also common words: they need local context
#   ignore_words  common words that contain a token ("revolution" contains "revolut")
#   lures         extra lure words of this brand only
#
# Check every domain list on the brand's own website. A missing domain makes false matches.

global:
  lures:
    local: []       # TODO: lure words in the language of the country, lower case, no accents
    english:
      - login
      - secure
      - verify
      - update
      - account
      - payment
      - refund
      - delivery
      - parcel
      - tracking
      - customs
      - invoice
      - support
  abused_tlds: [top, xyz, sbs, cfd, icu, cyou, bond, buzz, click, rest, lol, vip, shop, online, site, live, info]

brands:
  - id: TODO-brand-id
    name: TODO Brand Name
    group: couriers
    scope: national
    domains: [todo-brand.example]
    tokens: [todobrand]
"""


def new_pack(code: str, name: str, language: str, out: Path) -> Path:
    """Write a new pack from the template. It does not overwrite."""
    if not re.fullmatch(r"[a-z]{2}", code):
        raise SystemExit("the country code must be 2 lower-case letters (ISO 3166), for example de")
    if not re.fullmatch(r"[a-z]{2}", language):
        raise SystemExit("the language must be 2 lower-case letters (ISO 639-1), for example de")
    folder = out / code
    if folder.exists():
        raise SystemExit(f"{folder} exists; it is not overwritten")
    folder.mkdir(parents=True)
    rel = folder.as_posix()
    (folder / "pack.yaml").write_text(PACK_TEMPLATE.format(code=code, name=name, language=language, folder=rel),
                                      encoding="utf-8")
    (folder / "brands.yaml").write_text(BRANDS_TEMPLATE.format(name=name), encoding="utf-8")
    return folder


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)


DOMAIN = re.compile(r"^(?=.{4,253}$)([a-z0-9-]{1,63}\.)+[a-z]{2,63}$")


def check(name: str) -> Report:
    """Errors: the pack does not load. Warnings: the pack loads, but a part is missing or doubtful."""
    from .pack import load, pack_dir
    r = Report()
    try:
        folder = pack_dir(name)
    except SystemExit as e:
        r.errors.append(str(e))
        return r
    try:
        raw = yaml.safe_load((folder / "pack.yaml").read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        r.errors.append(f"pack.yaml is not valid YAML: {e}")
        return r
    for key in ("country", "country_name", "languages", "brands_file"):
        if not raw.get(key):
            r.errors.append(f"pack.yaml: '{key}' is missing")
    if r.errors:
        return r
    try:
        pack = load(name)
    except (WatchlistError, KeyError, TypeError, ValueError, OSError) as e:
        r.errors.append(f"the pack does not load: {e}")
        return r

    w = r.warnings
    text = (folder / "pack.yaml").read_text(encoding="utf-8") + (folder / raw["brands_file"]).read_text(encoding="utf-8")
    todo = len(re.findall(r"\bTODO\b", text))
    if todo:
        w.append(f"{todo} TODO places are left in the pack files")
    if "NOT VERIFIED" in text:
        w.append("a list is marked NOT VERIFIED: check it against the official source")
    for lang in pack.languages:
        if not re.fullmatch(r"[a-z]{2}", lang):
            w.append(f"language '{lang}' is not a 2-letter ISO 639-1 code")
    brands = pack.watchlist.brands
    if not brands:
        w.append("brands.yaml has no brands: only the LLM and the classifier can find brand scams")
    owner: dict[str, str] = {}
    for b in brands:
        if not (b.long_tokens or b.short_tokens):
            w.append(f"brand {b.id}: no tokens: the hostname matcher cannot find it")
        for d in b.domains:
            if not DOMAIN.match(d):
                w.append(f"brand {b.id}: '{d}' does not look like a registered domain")
            if d in owner and owner[d] != b.id:
                w.append(f"domain {d} is in brand {owner[d]} and brand {b.id}")
            owner[d] = b.id
        if b.id not in pack.title_phrases:
            w.append(f"brand {b.id}: no title phrases: pages with its name in another language are not searched")
    ids = {b.id for b in brands}
    for bid in pack.title_phrases:
        if bid not in ids:
            w.append(f"title_phrases: '{bid}' is not a brand id of brands.yaml")
    if not pack.watchlist.local_lures:
        w.append("brands.yaml: no local lure words (global.lures.local)")
    if not pack.lure_words:
        w.append("pack.yaml: no lure_words: an old hacked site with a lure title is not found")
    if not pack.institutions or not pack.typical_scams:
        w.append("pack.yaml: institutions or typical_scams is empty: the LLM has no local context")
    if not pack.licensed_gambling:
        w.append("pack.yaml: no licensed gambling domains: licensed casinos can be listed as scams")
    if not pack.gambling_authority or "TODO" in pack.gambling_authority:
        w.append("pack.yaml: the gambling authority is not set")
    r.facts = {"country": f"{pack.country} ({pack.country_name})", "languages": pack.languages,
               "country labels": list(pack.country_tokens), "brands": len(brands),
               "national brands": sum(b.scope == "national" for b in brands),
               "legitimate domains": len(pack.legitimate_domains), "title phrases": sum(map(len, pack.title_phrases.values())),
               "local lure words": len(pack.watchlist.local_lures), "facts for the LLM": len(pack.institutions) +
               len(pack.typical_scams) + len(pack.verify_hints)}
    return r
