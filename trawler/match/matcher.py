"""The hostname matcher: decide which new hostnames look like a brand of the pack.

The matcher sees only the hostname. It never opens a page. Its job is to drop
almost all of the certificate stream and to put a short list in the crawl
queue. The crawler and the verdict engine decide what is phishing.

Rules (see the design document, "Matching rules"):

- long_token   A token of 6+ characters inside a label, or inside a label with
               its hyphens removed. One side of the token must touch a label
               edge, a hyphen, or a glued lure word, a country label or digits. So
               "foxpostcsomag" matches and "privateranger" (vatera) does not.
               Brand `ignore_words` are removed first.
- short_token  A shorter token as a complete label part. Lure words, a country
               label and digits may be glued to it. It needs context: a lure
               word or a country label. An `exact_tokens` entry needs local
               context: a country label, a local lure word, or a lure of its own.

Country labels: the country code and the top-level domains of the pack (Hungary: "hu").
- fuzzy        A label part near a long token: edit distance 1 for tokens of
               6 to 8 characters, 2 for 9 or more.

Look-alike folding (digits, "rn" for "m") is a separate pass. It adds a match
only when it gives a better rule than the plain hostname.

The public suffix (including private suffixes such as `pages.dev`) is never
searched for tokens. Hostnames on any brand's allowlist never match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import tldextract
from rapidfuzz.distance import Levenshtein

from .normalise import had_lookalikes, variants
from .watchlist import Watchlist, load
from .. import paths

_PSL_CACHE = paths.data("psl_cache")

# Lure words shorter than this match only as a complete label part.
LURE_SUBSTRING_MIN = 5

# Higher is a stronger rule.
_RULE_RANK = {"fuzzy": 1, "short_token": 2, "long_token": 3}


@dataclass(frozen=True)
class Scoring:
    long_token: int = 50
    short_token: int = 40
    fuzzy: tuple[tuple[int, int], ...] = ((1, 40), (2, 30))  # (distance, score)
    # International brands have many legitimate sites abroad (raiffeisen.ch,
    # telekom.rs). Without local context, a token is weak evidence for them.
    international_penalty: int = 10
    lookalike: int = 10
    per_lure: int = 15
    max_lures: int = 2
    country_context: int = 20
    abused_tld: int = 10
    queue_threshold: int = 50


@dataclass(frozen=True)
class FuzzyRule:
    """Maximum edit distance for long tokens, by token length.

    `steps` holds (minimum token length, maximum distance), in ascending order.
    """

    steps: tuple[tuple[int, int], ...] = ((6, 1), (9, 2))

    def max_distance(self, token_len: int) -> int:
        best = 0
        for min_len, dist in self.steps:
            if token_len >= min_len:
                best = dist
        return best


@dataclass(frozen=True)
class Match:
    brand: str
    rule: str  # long_token | short_token | fuzzy
    token: str
    part: str  # the label or label part that matched
    distance: int
    lookalike: bool
    lures: tuple[str, ...]
    country_context: bool
    abused_tld: bool
    score: int


@dataclass
class Result:
    hostname: str
    normalised: str
    registered_domain: str
    shared_host: bool
    allowlisted: bool
    matches: list[Match] = field(default_factory=list)
    queue_threshold: int = Scoring.queue_threshold

    @property
    def best(self) -> Match | None:
        return max(self.matches, key=lambda m: m.score, default=None)

    @property
    def queued(self) -> bool:
        best = self.best
        return best is not None and best.score >= self.queue_threshold


def _alternation(words) -> str:
    # Longest first, so "fizetes" wins over "fizet".
    return "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))


def _parts(labels: list[str]) -> list[str]:
    out = []
    for label in labels:
        out.extend(p for p in label.split("-") if p)
    return out


class Matcher:
    def __init__(
        self,
        watchlist: Watchlist | None = None,
        scoring: Scoring | None = None,
        fuzzy: FuzzyRule | None = None,
        country_tokens: tuple[str, ...] = ("hu",),
    ) -> None:
        self.wl = watchlist or load()
        self.country = frozenset(t.lower() for t in country_tokens)
        self.scoring = scoring or Scoring()
        self.fuzzy = fuzzy or FuzzyRule()
        self._extract = tldextract.TLDExtract(
            include_psl_private_domains=True, cache_dir=str(_PSL_CACHE)
        )

        self._owner: dict[str, str] = {}
        self._exact: set[str] = set()
        self._international = {b.id for b in self.wl.brands if b.scope == "international"}
        long_tokens, short_tokens, ignore = [], [], []
        for b in self.wl.brands:
            for t in b.long_tokens:
                self._owner[t] = b.id
                long_tokens.append(t)
            for t in b.short_tokens:
                self._owner[t] = b.id
                short_tokens.append(t)
            self._exact |= b.exact_tokens
            ignore.extend(b.ignore_words)
        self._long_tokens = tuple(long_tokens)

        # Lures: global ones count for every brand, brand lures only for their brand.
        self._global_lures = frozenset(self.wl.lures)
        self._brand_lures = {b.id: frozenset(b.lures) for b in self.wl.brands}
        self._local = {
            b.id: self.wl.local_lures | self._brand_lures[b.id] for b in self.wl.brands
        }
        all_lures = set(self._global_lures).union(*self._brand_lures.values())
        long_lures = [w for w in all_lures if len(w) >= LURE_SUBSTRING_MIN]
        short_lures = [w for w in all_lures if len(w) < LURE_SUBSTRING_MIN]

        self._re_long = re.compile(_alternation(long_tokens))
        self._re_ignore = re.compile(_alternation(ignore)) if ignore else None
        self._re_lure_long = re.compile(_alternation(long_lures))
        self._re_lure_short = re.compile(
            rf"(?<![a-z0-9])(?:{_alternation(short_lures)})(?![a-z0-9])"
        )
        country = _alternation(self.country)
        affix = rf"(?:{country}|\d+|{_alternation(all_lures)})"
        # In a repeated group, one digit for each step: (?:\d+)* can split a run of n digits
        # in 2^n ways, and a hostname with 40 digits then needs days. The matches are the same.
        affix_step = rf"(?:{country}|\d|{_alternation(all_lures)})"
        self._re_short = re.compile(
            rf"(?<![a-z0-9])(?P<pre>{affix_step}*)(?P<tok>{_alternation(short_tokens)})"
            rf"(?P<post>{affix_step}*)(?![a-z0-9])"
        )
        self._re_affix = re.compile(affix)
        self._re_affix_end = re.compile(rf"{affix}$")

    # ------------------------------------------------------------------ helpers

    def _allowlisted(self, labels: list[str]) -> bool:
        allow = self.wl.allowlist
        return any(".".join(labels[i:]) in allow for i in range(len(labels)))

    def _find_lures(self, text: str) -> set[str]:
        found = set(self._re_lure_long.findall(text))
        found.update(self._re_lure_short.findall(text))
        return found

    def _lures_for(self, brand: str, found: set[str]) -> tuple[str, ...]:
        allowed = self._global_lures | self._brand_lures[brand]
        return tuple(sorted(w for w in found if w in allowed))

    def _anchored(self, text: str, start: int, end: int) -> bool:
        """True when one side of text[start:end] touches an edge, a hyphen or an affix."""
        if start == 0 or text[start - 1] == "-" or self._re_affix_end.search(text[:start]):
            return True
        if end == len(text) or text[end] == "-" or self._re_affix.match(text, end):
            return True
        return False

    def _score(self, brand: str, rule: str, distance: int, lookalike: bool, lures, hu: bool, tld: bool) -> int:
        s = self.scoring
        if rule == "long_token":
            score = s.long_token
        elif rule == "short_token":
            score = s.short_token
        else:
            score = dict(s.fuzzy).get(distance, 0)
        # The penalty does not apply when a country label or a local lure points at the country.
        if brand in self._international and not hu and not (set(lures) & self._local[brand]):
            score -= s.international_penalty
        if lookalike:
            score += s.lookalike
        score += s.per_lure * min(len(lures), s.max_lures)
        if hu:
            score += s.country_context
        if tld:
            score += s.abused_tld
        return score

    # -------------------------------------------------------------------- match

    def match(self, hostname: str) -> Result:
        base, folded = variants(hostname)
        labels = [l for l in base.split(".") if l]
        result = Result(
            hostname=hostname,
            normalised=base,
            registered_domain="",
            shared_host=False,
            allowlisted=False,
            queue_threshold=self.scoring.queue_threshold,
        )
        if len(labels) < 2:
            return result

        ext = self._extract(base)
        suffix_len = len(ext.suffix.split(".")) if ext.suffix else 1
        result.registered_domain = (
            f"{ext.domain}.{ext.suffix}" if ext.domain and ext.suffix else base
        )
        result.shared_host = bool(ext.is_private)

        if self._allowlisted(labels):
            result.allowlisted = True
            return result

        idn = had_lookalikes(hostname)
        tld = labels[-1] in self.wl.abused_tlds
        hu_anywhere = bool(self.country & set(_parts(labels)))

        best: dict[str, Match] = {}
        base_rank: dict[str, int] = {}  # best rule per brand from the plain hostname
        in_folded_pass = False

        def add(brand, rule, token, part, distance, lookalike, lures_found, glued_hu=False):
            if in_folded_pass and _RULE_RANK[rule] <= base_rank.get(brand, 0):
                return  # folding found nothing better than the plain hostname
            # A lure inside the brand token itself ("ugyfel" in "ugyfelkapu") is not context.
            lures = tuple(w for w in self._lures_for(brand, lures_found) if w not in token)
            hu = hu_anywhere or glued_hu
            score = self._score(brand, rule, distance, lookalike, lures, hu, tld)
            m = Match(brand, rule, token, part, distance, lookalike, lures, hu, tld, score)
            if not in_folded_pass:
                base_rank[brand] = max(base_rank.get(brand, 0), _RULE_RANK[rule])
            if brand not in best or m.score > best[brand].score:
                best[brand] = m

        forms = [(base, idn)] + [(f, True) for f in folded]
        for form, lookalike in forms:
            search_labels = form.split(".")[:-suffix_len] or form.split(".")[:1]
            area = ".".join(search_labels)
            lures_found = self._find_lures(area)

            # long_token
            for label in search_labels:
                cleaned = self._re_ignore.sub("-", label) if self._re_ignore else label
                for text in {cleaned, cleaned.replace("-", "")}:
                    for mt in self._re_long.finditer(text):
                        if self._anchored(text, mt.start(), mt.end()):
                            tok = mt.group(0)
                            add(self._owner[tok], "long_token", tok, label, 0, lookalike, lures_found)

            # short_token
            for label in search_labels:
                for mt in self._re_short.finditer(label):
                    glued = self._re_affix.findall(mt["pre"]) + self._re_affix.findall(mt["post"])
                    glued_lures = {g for g in glued if not g.isdigit() and g not in self.country}
                    glued_hu = bool(self.country & set(glued))
                    context = lures_found | glued_lures
                    tok = mt["tok"]
                    brand = self._owner[tok]
                    if tok in self._exact:
                        ok = hu_anywhere or glued_hu or bool(context & self._local[brand])
                    else:
                        ok = hu_anywhere or glued_hu or bool(self._lures_for(brand, context))
                    if ok:
                        add(brand, "short_token", tok, mt.group(0), 0, lookalike, context, glued_hu)

            # fuzzy
            for part in set(_parts(search_labels)):
                for tok in self._long_tokens:
                    max_d = self.fuzzy.max_distance(len(tok))
                    if max_d == 0 or abs(len(part) - len(tok)) > max_d or tok in part:
                        continue
                    d = Levenshtein.distance(part, tok, score_cutoff=max_d)
                    if 0 < d <= max_d:
                        add(self._owner[tok], "fuzzy", tok, part, d, lookalike, lures_found)

            in_folded_pass = True

        result.matches = sorted(best.values(), key=lambda m: -m.score)
        return result
