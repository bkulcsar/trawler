"""Hostname normalisation for the Radar matcher.

The matcher compares hostnames with brand tokens. Attackers hide brand names
with punycode, accents, look-alike letters from other scripts, and digits that
look like letters. This module removes those differences.

`variants()` returns more than one form, because one digit can stand for
different letters ("1" can be "i" or "l").
"""

from __future__ import annotations

import unicodedata

# Characters from other scripts that look like Latin letters.
# NFKD does not decompose these, so they need an explicit map.
_LOOKALIKES = {
    # Cyrillic
    "а": "a", "в": "b", "с": "c", "ԁ": "d", "е": "e", "ё": "e", "һ": "h",
    "і": "i", "ї": "i", "ј": "j", "к": "k", "ӏ": "l", "м": "m", "н": "h",
    "о": "o", "р": "p", "ԛ": "q", "ѕ": "s", "т": "t", "у": "y", "х": "x",
    "ԝ": "w", "ь": "b",
    # Greek
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k", "ν": "v",
    "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    # Latin letters that NFKD leaves unchanged
    "ı": "i", "ł": "l", "đ": "d", "ð": "d", "ø": "o", "ħ": "h", "ŧ": "t",
    "ɡ": "g", "ß": "ss", "æ": "ae", "œ": "oe",
}

# Digits and letter pairs that look like one letter.
_DIGITS_COMMON = {"0": "o", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b"}
_SEQUENCES = (("rn", "m"), ("vv", "w"))


def decode_punycode(hostname: str) -> str:
    """Decode each `xn--` label. A label that does not decode stays as it is."""
    labels = []
    for label in hostname.split("."):
        if label.startswith("xn--"):
            try:
                label = label[4:].encode("ascii").decode("punycode")
            except (UnicodeError, ValueError):
                pass
        labels.append(label)
    return ".".join(labels)


def clean(hostname: str) -> str:
    """Return the base form: lower case, no wildcard, punycode decoded,
    accents removed, look-alike letters folded to Latin.

    Digits stay as they are. `variants()` folds them.
    """
    host = hostname.strip().strip(".").lower()
    if host.startswith("*."):
        host = host[2:]
    host = decode_punycode(host)
    # NFKC folds full-width letters; NFKD then splits accents from letters.
    host = unicodedata.normalize("NFKC", host)
    host = unicodedata.normalize("NFKD", host)
    out = []
    for ch in host:
        if unicodedata.combining(ch):
            continue
        out.append(_LOOKALIKES.get(ch, ch))
    host = "".join(out).lower()
    # Keep only characters that can appear in a hostname.
    return "".join(ch for ch in host if ch.isascii() and (ch.isalnum() or ch in ".-_"))


def _fold_digits(host: str, one_as: str) -> str:
    out = []
    for ch in host:
        if ch == "1":
            out.append(one_as)
        else:
            out.append(_DIGITS_COMMON.get(ch, ch))
    host = "".join(out)
    for seq, letter in _SEQUENCES:
        host = host.replace(seq, letter)
    return host


def variants(hostname: str) -> tuple[str, list[str]]:
    """Return (base, folded_variants).

    `base` is the cleaned hostname. `folded_variants` holds the forms with
    digits and letter pairs folded, without duplicates and without `base`.
    A match that appears only in a folded variant is a look-alike signal.
    """
    base = clean(hostname)
    folded: list[str] = []
    for one_as in ("i", "l"):
        form = _fold_digits(base, one_as)
        if form != base and form not in folded:
            folded.append(form)
    return base, folded


def had_lookalikes(hostname: str) -> bool:
    """True when the raw hostname used punycode or non-Latin look-alikes."""
    host = hostname.lower()
    if "xn--" in host:
        decoded = decode_punycode(host)
        return any(ch in _LOOKALIKES for ch in decoded) or not decoded.isascii()
    return False
