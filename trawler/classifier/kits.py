"""Kit memory (stage S2 of design section 4.11): recognize a near copy of a confirmed page.

Criminals copy one kit to many domains. For each page with a confirmed verdict, the memory keeps
5 fingerprints:

    structure   SimHash of the sequence of HTML tags (4 tags in a row as one token)
    text        SimHash of the visible text (3 words in a row as one token)
    resources   the SHA-256 hashes of the files that the page loaded (Snapshot.files),
                without the common files (libraries, fonts, the favicon)
    favicon     the hash of the favicon file
    form        the sorted names of the form fields and the host that receives the form

A new page inherits a class only when the same confirmed page matches in 2 or more fingerprints
with the text or the form among them, or in 3 or more (strong_match), and all strongly matched
pages have the same class. Generic platforms (WordPress themes, website builders, parking pages)
give many structure and file matches, so these two alone are never sufficient.

Confirmed: a human verdict, or a Sonnet verdict with high confidence. Haiku verdicts are not
references.

Safety: a "legit" match never clears a page with a brand or form sign. A phishing kit is a copy
of a real page, so it can be very near to a legit reference.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urlsplit

import numpy as np

from ..snapshot import Snapshot

KIT_VERSION = 1
TAG_LIMIT = 5000
MIN_TAGS = 40           # a structure fingerprint needs at least this many tags
MIN_WORDS = 30          # a text fingerprint needs at least this many words
STRUCTURE_BITS = 4      # the largest Hamming distance (of 64 bits) that counts as a match
TEXT_BITS = 3
MIN_SHARED_FILES = 3    # resources: at least this many shared rare files
MIN_FILE_SHARE = 0.5    # ... and this share of the smaller set of rare files
COMMON_SHARE = 0.01     # a file, favicon or form on more than this share of the pages is common
COMMON_MIN = 20         # ... but never fewer pages than this
ICON_TYPES = {"image/x-icon", "image/vnd.microsoft.icon"}
KINDS = ("structure", "text", "resources", "favicon", "form")


class _Tags(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.tags: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        if len(self.tags) < TAG_LIMIT:
            self.tags.append(tag)


def tag_sequence(dom: str) -> list[str]:
    p = _Tags()
    try:
        p.feed(dom)
    except Exception:  # broken HTML: keep the tags found so far
        pass
    return p.tags


def _h64(tokens: set[str]) -> np.ndarray:
    return np.array([int.from_bytes(hashlib.blake2b(t.encode("utf-8", "replace"), digest_size=8).digest(),
                                    "little") for t in tokens], dtype=np.uint64)


def simhash(tokens: set[str]) -> int:
    """A 64-bit SimHash: near sets of tokens give hashes with a small Hamming distance."""
    bits = np.unpackbits(_h64(tokens).view(np.uint8).reshape(-1, 8), axis=1, bitorder="little")
    votes = bits.sum(axis=0, dtype=np.int64) * 2 - len(tokens)
    return int(np.packbits(votes > 0, bitorder="little").view(np.uint64)[0])


def _shingles(items: list[str], n: int) -> set[str]:
    return {" ".join(items[i:i + n]) for i in range(max(0, len(items) - n + 1))}


def _host(url: str | None) -> str:
    try:
        return (urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return ""


@dataclass
class Prints:
    structure: int | None = None
    text: int | None = None
    resources: frozenset[str] = frozenset()
    favicon: str = ""
    form: str = ""

    def to_json(self) -> dict:
        return {"s": self.structure, "t": self.text, "r": sorted(self.resources), "f": self.favicon,
                "m": self.form}

    @classmethod
    def from_json(cls, d: dict) -> "Prints":
        return cls(d.get("s"), d.get("t"), frozenset(d.get("r") or ()), d.get("f") or "", d.get("m") or "")


def fingerprints(snap: Snapshot, fields: dict, hostname: str) -> Prints:
    """The fingerprints of one page. fields: classifier.features.page_fields of the same DOM."""
    p = Prints()
    tags = tag_sequence(snap.html) if snap.html else []
    if len(tags) >= MIN_TAGS:
        p.structure = simhash(_shingles(tags, 4))
    words = re.findall(r"\w+", (fields.get("text") or "").lower())
    if len(words) >= MIN_WORDS:
        p.text = simhash(_shingles(words, 3))
    favicon = ""
    for r in snap.requests:
        if r.hash and ("favicon" in r.url.lower() or r.mime in ICON_TYPES):
            favicon = r.hash
            break
    p.favicon = favicon
    p.resources = frozenset(h for h in snap.files if h != favicon)
    inputs = fields.get("inputs") or []
    if len(inputs) >= 2:
        own = hostname.lower()
        targets = sorted({"self" if (h == own or not h) else "other" for h in fields.get("form_hosts") or []})
        p.form = "|".join(sorted(inputs)) + "->" + ",".join(targets or ["self"])
    return p


def strong_match(kinds: set[str]) -> bool:
    """2 kinds or more, with the content of the kit (text or form), or 3 kinds or more.
    Structure + files alone is not sufficient: parking pages and site builders share both
    (27 Nov 2026: 4 parked pages matched a Jófogás lookalike in this way)."""
    return len(kinds) >= 3 or (len(kinds) >= 2 and bool(kinds & {"text", "form"}))


@dataclass
class Match:
    label: str
    uuid: str
    hostname: str
    kinds: tuple[str, ...]


@dataclass
class KitMemory:
    """Confirmed pages and an index of their fingerprints."""
    common: set[str] = field(default_factory=set)   # common files, favicons and forms: not used
    labels: list[str] = field(default_factory=list)
    uuids: list[str] = field(default_factory=list)
    hosts: list[str] = field(default_factory=list)
    _s: list[int] = field(default_factory=list)
    _t: list[int] = field(default_factory=list)
    _files: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    _n_files: list[int] = field(default_factory=list)
    _icons: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    _forms: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    _cache: tuple | None = None

    @staticmethod
    def common_values(all_prints: list[Prints]) -> set[str]:
        """Files, favicons and forms that are on many pages (of any class): libraries, fonts,
        platform icons, search forms. They do not identify a kit."""
        count: Counter[str] = Counter()
        for p in all_prints:
            count.update(p.resources)
            count.update(v for v in (p.favicon, p.form) if v)
        limit = max(COMMON_MIN, COMMON_SHARE * len(all_prints))
        return {v for v, n in count.items() if n > limit}

    def __len__(self) -> int:
        return len(self.labels)

    def add(self, p: Prints, label: str, uuid: str, hostname: str) -> None:
        i = len(self.labels)
        self.labels.append(label)
        self.uuids.append(uuid)
        self.hosts.append(hostname)
        self._s.append(-1 if p.structure is None else p.structure)
        self._t.append(-1 if p.text is None else p.text)
        files = p.resources - self.common
        for h in files:
            self._files[h].append(i)
        self._n_files.append(len(files))
        if p.favicon and p.favicon not in self.common:
            self._icons[p.favicon].append(i)
        if p.form and p.form not in self.common:
            self._forms[p.form].append(i)
        self._cache = None

    def _arrays(self):
        if self._cache is None:
            s = np.array([v if v >= 0 else 0 for v in self._s], dtype=np.uint64)
            t = np.array([v if v >= 0 else 0 for v in self._t], dtype=np.uint64)
            self._cache = (s, np.array([v >= 0 for v in self._s]), t, np.array([v >= 0 for v in self._t]))
        return self._cache

    def kinds_matched(self, p: Prints) -> dict[int, set[str]]:
        """For each reference page with at least one match: the kinds of fingerprints that match."""
        hits: dict[int, set[str]] = defaultdict(set)
        if not self.labels:
            return hits
        s, s_ok, t, t_ok = self._arrays()
        if p.structure is not None:
            d = np.bitwise_count(s ^ np.uint64(p.structure))
            for i in np.where(s_ok & (d <= STRUCTURE_BITS))[0]:
                hits[int(i)].add("structure")
        if p.text is not None:
            d = np.bitwise_count(t ^ np.uint64(p.text))
            for i in np.where(t_ok & (d <= TEXT_BITS))[0]:
                hits[int(i)].add("text")
        files = p.resources - self.common
        shared: Counter[int] = Counter()
        for h in files:
            shared.update(self._files.get(h, ()))
        for i, n in shared.items():
            if n >= MIN_SHARED_FILES and n >= MIN_FILE_SHARE * min(len(files), self._n_files[i]):
                hits[i].add("resources")
        if p.favicon and p.favicon not in self.common:
            for i in self._icons.get(p.favicon, ()):
                hits[i].add("favicon")
        if p.form and p.form not in self.common:
            for i in self._forms.get(p.form, ()):
                hits[i].add("form")
        return hits

    def match(self, p: Prints, brand_sign: bool = False) -> Match | None:
        """The inherited class, or None (no match, a conflict, or a legit match on a brand page)."""
        strong = {i: k for i, k in self.kinds_matched(p).items() if strong_match(k)}
        if not strong:
            return None
        labels = {self.labels[i] for i in strong}
        if len(labels) != 1:
            return None   # copies of pages with different classes: the LLM decides
        label = labels.pop()
        if label == "legit" and brand_sign:
            return None
        best = max(strong, key=lambda i: len(strong[i]))
        return Match(label, self.uuids[best], self.hosts[best], tuple(k for k in KINDS if k in strong[best]))
