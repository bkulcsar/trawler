"""C2 input: the head lines of A (`plain`) unchanged, a new body selection in the same 512 tokens.

The body comes from the saved page (the whole visible text, not only the first 4,000 characters),
parsed again with roles for each line:
    H  heading (h1 to h6, legend)
    B  button text or submit value
    F  a label, or the line where a form field (input, select, textarea) is
    and from the text: call to act (ACT), sensitive data (SENSITIVE). A "relevant line" has one
    of these roles. Pack brand names are counted, but they are not a priority.
Steps:
    1. collapse: repeated lines (digits ignored) after the first one; runs of 8 or more short
       lines (40 characters or less, no call to act or sensitive word) keep their first 3 lines
       and a marker (phone country-code lists, countdown digits, long menus);
    2. if the collapsed body fits the budget (512 tokens less the head), keep all of it;
    3. else: first the lines with a role and the lines next to a form, button, call to act or
       sensitive line (in page order, up to 60% of the budget), then the other lines from the top
       of the page until the budget is full. The output keeps the page order; "…" marks a gap.

Everything comes from the saved page at scoring time. The same tokenizer as A (mmBERT-base).

Input check (before any training). Decision rule, fixed before the check was run:
    "long" = A's tokenized `plain` input is longer than 512 tokens (A cuts it).
    On the long other-scam pages of the October development data, C2 goes to training only if
      R1  C2 shows at least one relevant line (role or regex) that A does not show on >= 50% of pages,
      R2  relevant lines newly shown > relevant lines that A shows and C2 hides, on >= 60% of pages,
      R3  the median share of the distinct body text in view rises by >= 10 points.
    Otherwise C2 mostly rearranges the same content: stop.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/c2.py --store data/gap.db [--examples FILE]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import models  # noqa: E402  (sets HF_HOME)
from audit_input import ACT, SENSITIVE, anonymize, brand_pattern, host_words  # noqa: E402
from common import DATA, HOLDOUT_START, load  # noqa: E402
from trawler import evidence  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

C2 = DATA / "c2"
R = DATA / "results"
MAX_LEN, SEP = 512, "\n---\n"
SHORT, RUN, KEEP = 40, 8, 3
PRIORITY_SHARE = 0.6
PRI = {"h", "b", "f", "act", "sens"}   # a brand name alone is not a priority (short tokens are common words)
MARK = {"h": "\x02H", "b": "\x02B", "f": "\x02F"}


class RolePageText(evidence._PageText):
    """The page text parser of Trawler, with a role marker on the text of headings, buttons and forms."""

    def __init__(self, own_host: str = "") -> None:
        super().__init__(own_host)
        self._form = 0
        self._role: list[str] = []

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        if tag == "form":
            self._form += 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6", "legend"):
            self.parts.append("\n")
            self._role.append("h")
        elif tag == "button":
            self._role.append("b")
        elif tag == "label":
            self._role.append("f")
        elif tag in ("input", "select", "textarea"):
            a = {k: (v or "") for k, v in attrs}
            kind = a.get("type", "text").lower()
            if tag == "input" and kind in ("submit", "button") and a.get("value", "").strip():
                self.parts.append(f"\n{MARK['b']}{a['value'].strip()}\n")
            elif not (tag == "input" and kind in ("hidden", "image")):
                self.parts.append(MARK["f"])   # the field marks the line it is on

    def handle_endtag(self, tag):
        super().handle_endtag(tag)
        if tag == "form" and self._form:
            self._form -= 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6", "legend", "button", "label") and self._role:
            self._role.pop()
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip and data.strip():
            marks = "".join(MARK[r] for r in set(self._role))
            if marks:
                self.parts.append(marks)
        super().handle_data(data)


def role_lines(html: str, host: str) -> list[tuple[str, set[str]]]:
    p = RolePageText(host)
    try:
        p.feed(html)
    except Exception:
        pass
    out = []
    for raw in "".join(p.parts).split("\n"):
        roles = {k for k, m in MARK.items() if m in raw}
        for m in MARK.values():
            raw = raw.replace(m, "")
        line = " ".join(raw.split())
        if line:
            out.append((line, roles))
    return out


def key(line: str) -> str:
    return re.sub(r"\d", "0", line.lower())


class Selector:
    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(models.local_path("mmbert-base"))
        self.brand = brand_pattern()

    def text_roles(self, line: str, roles: set[str]) -> set[str]:
        r = set(roles)
        if ACT.search(line):
            r.add("act")
        if SENSITIVE.search(line):
            r.add("sens")
        if self.brand.search(line):
            r.add("brand")
        return r

    def build(self, head: str, lines: list[tuple[str, set[str]]]) -> tuple[str, dict]:
        lines = [(t, self.text_roles(t, r)) for t, r in lines]
        # 1. collapse
        seen, kept, collapsed = set(), [], set()
        for t, r in lines:
            k = key(t)
            if k in seen and "sens" not in r:
                continue
            seen.add(k)
            kept.append((t, r))
        out, i = [], 0
        while i < len(kept):
            j = i
            while j < len(kept) and len(kept[j][0]) <= SHORT and not kept[j][1] & {"act", "sens"}:
                j += 1
            if j - i >= RUN:
                out += kept[i:i + KEEP] + [(f"[… {j - i - KEEP} more short lines]", set())]
                collapsed.update(key(t) for t, _ in kept[i + KEEP:j])
                i = j
            else:
                out.append(kept[i])
                i += 1
        # 2. budget
        head_tokens = len(self.tok(head + SEP)["input_ids"])
        budget = MAX_LEN - head_tokens - 2
        lt = [len(x) + 1 for x in self.tok([t for t, _ in out], add_special_tokens=False)["input_ids"]] if out else []
        if sum(lt) <= budget:
            chosen = set(range(len(out)))
        else:
            pri = {i for i, (_, r) in enumerate(out) if r & PRI}
            near = {j for i, (_, r) in enumerate(out) if r & {"f", "b", "act", "sens"} for j in (i - 1, i + 1)}
            chosen, used = set(), 0
            for i in sorted((pri | near) & set(range(len(out)))):
                if used + lt[i] + 1 <= PRIORITY_SHARE * budget:
                    chosen.add(i)
                    used += lt[i] + 1
            for i in range(len(out)):
                if i in chosen:
                    continue
                if used + lt[i] + 1 > budget:
                    break
                chosen.add(i)
                used += lt[i] + 1
        body, last = [], -1
        for i in sorted(chosen):
            if i != last + 1 and body:
                body.append("…")
            body.append(out[i][0])
            last = i
        return head + SEP + ("\n".join(body) or "(no saved page)"), {"collapsed": collapsed}

    def visible(self, text: str) -> int:
        enc = self.tok(text, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
        offs = [o for o in enc["offset_mapping"] if o[1] > 0]
        return offs[-1][1] if offs else 0

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text)["input_ids"])


def seen_keys(text: str, cut: int) -> set[str]:
    """The keys of the body lines that are wholly inside the first `cut` characters."""
    start = text.find(SEP)
    if start < 0:
        return set()
    pos, out = start + len(SEP), set()
    for line in text[start + len(SEP):].split("\n"):
        end = pos + len(line)
        if end <= cut and line and line != "…" and not line.startswith("[… "):
            out.add(key(line))
        pos = end + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--examples", type=Path)
    args = ap.parse_args()
    from export import DBS
    from trawler.classifier import dataset

    store = Path(args.store)
    db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    if db.execute("SELECT COUNT(*) FROM sites WHERE first_scan >= ?", (HOLDOUT_START,)).fetchone()[0]:
        sys.exit("the store has holdout pages: stop")
    rows = load()
    with gzip.open(DATA / "gap" / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        gap = [json.loads(x) for x in h]
    with gzip.open(DATA / "c1" / "c1.jsonl.gz", "rt", encoding="utf-8") as h:
        login = {o["uuid"]: o["login"] for o in map(json.loads, h)}
    items = [(r, "october") for r in rows] + [(g, "gap") for g in gap]
    want = {r["uuid"] for r, _ in items}
    pages = {p.uuid: p for p in dataset.load(DBS + [store], with_content=False) if p.uuid in want}
    by_name = {p.name: p for p in DBS + [store]}
    sel = Selector()
    C2.mkdir(parents=True, exist_ok=True)
    per, examples = [], []
    with gzip.open(C2 / "c2.jsonl.gz", "wt", encoding="utf-8") as h:
        for r, part in items:
            p = pages[r["uuid"]]
            snap = dataset.load_snapshot(by_name[p.store], p.uuid)
            lines = role_lines(snap.html, p.hostname) if snap.html else []
            head = r["plain"].split(SEP, 1)[0]
            c2, info = sel.build(head, lines)
            h.write(json.dumps({"uuid": r["uuid"], "c2": c2}, ensure_ascii=False) + "\n")
            a_text = r["plain"]
            n_a = sel.n_tokens(a_text)
            roles = {}
            for t, rr in lines:
                roles.setdefault(key(t), set()).update(sel.text_roles(t, rr))
            full = set(roles)
            rel = {k for k, v in roles.items() if v & PRI}
            a_seen = seen_keys(a_text, sel.visible(a_text)) & full
            c_seen = seen_keys(c2, sel.visible(c2)) & full
            chars = lambda ks: sum(len(k) for k in ks)
            kind = (r["raw"] if r["label"] == "scam" else "casino" if r["label"] == "casino"
                    else "legit login/payment" if login.get(r["uuid"]) else "legit other")
            per.append({
                "part": part, "kind": kind, "long": n_a > MAX_LEN, "saved": bool(lines),
                "a_tokens": n_a, "c2_tokens": sel.n_tokens(c2),
                "distinct_chars": chars(full),
                "a_share": chars(a_seen) / max(chars(full), 1), "c2_share": chars(c_seen) / max(chars(full), 1),
                "rel": len(rel), "rel_a": len(rel & a_seen), "rel_c2": len(rel & c_seen),
                "rel_new": len(rel & (c_seen - a_seen)), "rel_hidden": len(rel & (a_seen - c_seen)),
                "hidden_collapsed": len((a_seen - c_seen) & info["collapsed"]),
                "hidden": len(a_seen - c_seen), "new": len(c_seen - a_seen),
                **{f"{t}_{w}": any(t in roles[k] for k in ks) for t in ("act", "sens", "h", "f", "b", "brand")
                   for w, ks in (("present", full), ("a", a_seen), ("c2", c_seen))},
            })
            if args.examples and part == "october" and kind == "other_scam" and n_a > MAX_LEN and len(examples) < 4:
                examples.append((r, c2))
    res = summarize(per)
    (R / "c2-input-check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["decision"], indent=1))
    if args.examples:
        hw_brand = brand_pattern()
        with open(args.examples, "w", encoding="utf-8") as f:
            for r, c2 in examples:
                hw = host_words(r["plain"].split("\n")[0])
                f.write("## A (seen part, end)\n" + anonymize(r["plain"][:sel.visible(r["plain"])][-1200:], hw, hw_brand)
                        + "\n\n## C2 (seen part)\n" + anonymize(c2[:sel.visible(c2)], hw, hw_brand) + "\n\n=====\n")


def summarize(per: list[dict]) -> dict:
    cells = defaultdict(list)
    for x in per:
        cells[(x["part"], x["kind"], "long" if x["long"] else "short")].append(x)
    out = {}
    for (part, kind, ln), xs in sorted(cells.items()):
        n = len(xs)
        med = lambda f: round(float(np.median([f(x) for x in xs])), 3)
        cnt = lambda f: int(sum(bool(f(x)) for x in xs))
        out[f"{part} | {kind} | {ln}"] = {
            "pages": n,
            "a_tokens_median": med(lambda x: x["a_tokens"]),
            "distinct_body_share_in_view_median": {"A": med(lambda x: x["a_share"]), "C2": med(lambda x: x["c2_share"])},
            "share_gain_points_median": round(100 * med(lambda x: x["c2_share"] - x["a_share"]), 1),
            "relevant_lines_median": {"present": med(lambda x: x["rel"]), "A": med(lambda x: x["rel_a"]),
                                      "C2": med(lambda x: x["rel_c2"])},
            "pages_with_new_relevant_line": cnt(lambda x: x["rel_new"] > 0),
            "pages_with_relevant_line_hidden": cnt(lambda x: x["rel_hidden"] > 0),
            "pages_net_relevant_gain": cnt(lambda x: x["rel_new"] > x["rel_hidden"]),
            "pages_net_relevant_loss": cnt(lambda x: x["rel_new"] < x["rel_hidden"]),
            "hidden_lines_that_were_collapsed_repeats_share": round(
                sum(x["hidden_collapsed"] for x in xs) / max(sum(x["hidden"] for x in xs), 1), 3),
            "in_view_present_A_C2": {t: [cnt(lambda x, t=t: x[f"{t}_present"]), cnt(lambda x, t=t: x[f"{t}_a"]),
                                         cnt(lambda x, t=t: x[f"{t}_c2"])]
                                     for t in ("act", "sens", "h", "f", "b", "brand")},
        }
    g = out.get("october | other_scam | long", {})
    n = g.get("pages", 0)
    r1 = g.get("pages_with_new_relevant_line", 0) / max(n, 1)
    r2 = g.get("pages_net_relevant_gain", 0) / max(n, 1)
    r3 = g.get("share_gain_points_median", 0.0)
    decision = {"group": "october | other_scam | long", "pages": n,
                "R1_new_relevant_line_share": round(r1, 3), "R1_pass": r1 >= 0.5,
                "R2_net_relevant_gain_share": round(r2, 3), "R2_pass": r2 >= 0.6,
                "R3_median_share_gain_points": r3, "R3_pass": r3 >= 10}
    decision["proceed"] = decision["R1_pass"] and decision["R2_pass"] and decision["R3_pass"]
    return {"rule": "see c2.py docstring (fixed before the check)", "decision": decision, "cells": out}


if __name__ == "__main__":
    main()
