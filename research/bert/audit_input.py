"""Audit of the BERT input: what one mmBERT-base model sees of a page after 512 tokens.

Development pages only (the exported dataset: no gap page, no holdout page). The decision of one
model: the time-train pages get the out-of-fold probabilities (each page from the one fold model
that did not train on it); the time-test pages get the fold model with the best validation scam
average precision. Decision = the class with the highest probability (standalone, no thresholds).

For each page: the token count of the `plain` input, the character where the 512 tokens end, and
whether the brand, the form fields, the requests for sensitive data and the calls to act are in
the part that the model sees. The groups: missed scams, false scam decisions on legitimate pages,
correct scams and correct legitimate pages.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/audit_input.py [--examples FILE]

Output: data/research/bert/results/audit-input.json (counts only, no hostnames). With --examples:
a few anonymized examples in FILE (hostnames, links, emails, numbers and brand names removed).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import models  # noqa: E402,F401  (sets HF_HOME)
from common import DATA, arrays, load  # noqa: E402
from trawler.classifier.dataset import CLASSES  # noqa: E402
from trawler.pack import load as load_pack  # noqa: E402
from trawler.stages.filter import Filter  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

R = DATA / "results"
RUN = "mmbert-base-plain-512"
CKPT = DATA / "ckpt" / "mmbert-base-plain-512-rebuild-f0"   # the same tokenizer as the base model
MAX_LEN = 512
LEGIT, CASINO, SCAM = (CLASSES.index(c) for c in ("legit", "casino", "scam"))

# Text that asks the visitor to do something (Hungarian and English stems).
ACT = re.compile(
    r"kattint|regisztr|jelentkez|ig[eé]nyel|ig[eé]nyl|t[oö]ltse ki|t[oö]ltsd ki|adja meg|add meg|"
    r"bel[eé]p|bejelentkez|l[eé]pjen be|l[eé]pj be|friss[ií]t|ellen[oő]r[ií]z|er[oő]s[ií]tse meg|"
    r"meger[oő]s[ií]t|fizess|fizessen|utal|rendelje|rendeld|v[aá]s[aá]rolj|h[ií]vjon|h[ií]vj |"
    r"let[oö]lt|csatlakozz|csatlakozzon|k[eé]rje|k[eé]rd|nyerj|befektet|kezdje|kezdd|aktiv[aá]l|"
    r"igazol|azonos[ií]t|vegye [aá]t|vedd [aá]t|"
    r"click|sign in|log in|register|verify|confirm|claim|pay now|buy now|order now|download|join|"
    r"invest|get started", re.I)
# Requests for sensitive data.
SENSITIVE = re.compile(
    r"jelsz[oó]|k[aá]rtyasz[aá]m|bankk[aá]rtya|cvv|cvc|lej[aá]rat|pin[- ]?k[oó]d|sz[aá]mlasz[aá]m|"
    r"szem[eé]lyi igazolv[aá]ny|ad[oó]azonos[ií]t|taj[- ]?sz[aá]m|egyszer haszn[aá]latos|sms[- ]?k[oó]d|"
    r"password|card number|expiry|one-time", re.I)
SEP = "\n---\n"


def brand_pattern() -> re.Pattern:
    words = set()
    for b in Filter(load_pack("hu")).matcher.wl.brands:
        words.add(b.name.lower())
        words.update(t.lower() for t in (b.long_tokens or []) if len(t) >= 4)
        words.update(t.lower() for t in (b.exact_tokens or []) if len(t) >= 3)
    words = sorted(words, key=len, reverse=True)
    return re.compile(r"(?<![\w])(" + "|".join(re.escape(w) for w in words) + r")(?![\w])", re.I)


def decisions(a: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Probabilities of one model for each development page (see the docstring)."""
    p = np.full((len(a["y"]), 3), np.nan)
    best, best_ap = 0, -1.0
    for k in range(5):
        p[np.load(R / f"ft-{RUN}-f{k}-val-index.npy")] = np.load(R / f"ft-{RUN}-f{k}-val.npy")
        ap = json.loads((R / f"ft-{RUN}-f{k}.json").read_text())["validation"]["metrics"]["scam"]["avg_precision"]
        if ap > best_ap:
            best, best_ap = k, ap
    te = np.load(R / "ft-test-index.npy")
    p[te] = np.load(R / f"ft-{RUN}-f{best}-test.npy")
    have = ~np.isnan(p).any(1)
    return p, have, best


def first(rx: re.Pattern, text: str) -> int:
    m = rx.search(text)
    return m.start() if m else -1


def anonymize(text: str, host_words: set[str], brands: re.Pattern) -> str:
    t = re.sub(r"https?://\S+", "[link]", text)
    t = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "[email]", t)
    t = re.sub(r"\b[\w-]+(\.[\w-]+)*\.(hu|com|net|org|eu|io|info|online|site|shop|store|xyz|top|app|"
               r"live|pro|club|co|de|uk|us|ru|cz|sk|ro|pl|at)\b", "[domain]", t, flags=re.I)
    t = re.sub(r"\+?\d[\d \-/().]{5,}\d", "[number]", t)
    t = re.sub(r"\d{3,}", "[n]", t)
    t = brands.sub("[BRAND]", t)
    for w in sorted(host_words, key=len, reverse=True):
        t = re.sub(re.escape(w), "[site]", t, flags=re.I)
    return t


def host_words(url_line: str) -> set[str]:
    host = url_line.removeprefix("url: ").split("/")[0]
    return {w for w in re.split(r"[.\-]", host) if len(w) >= 4 and w not in ("www", "com", "info", "online")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=Path, help="write anonymized examples to this file")
    args = ap.parse_args()

    rows = load()
    a = arrays(rows)
    p, have, best = decisions(a)
    pred = p.argmax(1)
    y = a["y"]
    with gzip.open(DATA / "fulltext.jsonl.gz", "rt", encoding="utf-8") as h:
        full = {r["uuid"]: r["text"] for r in map(json.loads, h)}
    tok = AutoTokenizer.from_pretrained(CKPT)
    brands = brand_pattern()

    idx = np.where(have)[0]
    groups = {
        "missed_scam": idx[(y[idx] == SCAM) & (pred[idx] != SCAM)],
        "correct_scam": idx[(y[idx] == SCAM) & (pred[idx] == SCAM)],
        "false_scam_on_legit": idx[(y[idx] == LEGIT) & (pred[idx] == SCAM)],
        "correct_legit": idx[(y[idx] == LEGIT) & (pred[idx] == LEGIT)],
    }
    per = {}
    for i in idx:
        r = rows[i]
        text = r["plain"]
        enc = tok(text, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
        n_all = len(tok(text)["input_ids"])
        offs = [o for o in enc["offset_mapping"] if o[1] > 0]
        cut = offs[-1][1] if offs else 0
        head, _, body = text.partition(SEP)
        body_start = len(head) + len(SEP)
        form_line = next((x for x in head.split("\n") if x.startswith("form: ")), "form: none")
        brand_line = next((x for x in head.split("\n") if x.startswith("brand: ")), "brand: none")
        whole = full.get(r["uuid"], body)
        pos = {"act": first(ACT, body), "sensitive": first(SENSITIVE, body), "brand_body": first(brands, body)}
        per[i] = {
            "tokens": n_all, "truncated": n_all > MAX_LEN,
            "head_tokens": len(tok(head)["input_ids"]),
            "body_chars": len(body), "body_seen": max(0, min(cut, len(text)) - body_start),
            "full_chars": len(whole),
            "form": form_line != "form: none" and "none |" not in form_line,
            "password_field": "password" in form_line,
            "brand_head": brand_line != "brand: none",
            **{f"{k}_in_input": v >= 0 for k, v in pos.items()},
            **{f"{k}_seen": v >= 0 and body_start + v < cut for k, v in pos.items()},
            "act_in_full_only": pos["act"] < 0 and bool(ACT.search(whole)),
            "sensitive_in_full_only": pos["sensitive"] < 0 and bool(SENSITIVE.search(whole)),
        }

    def share(ix, key, base=None):
        ix = [i for i in ix if base is None or per[i][base]]
        return {"n": len(ix), "yes": int(sum(per[i][key] for i in ix))}

    out = {"pages": int(len(idx)), "single_model_for_time_test": f"fold {best}",
           "decision": "argmax of the 3 probabilities", "groups": {}}
    for name, ix in groups.items():
        ix = list(ix)
        g = {"pages": len(ix)}
        if ix:
            tk = np.array([per[i]["tokens"] for i in ix])
            seen = np.array([per[i]["body_seen"] for i in ix])
            chars = np.array([per[i]["body_chars"] for i in ix])
            g |= {
                "tokens_median": int(np.median(tk)), "truncated": share(ix, "truncated"),
                "head_tokens_median": int(np.median([per[i]["head_tokens"] for i in ix])),
                "body_chars_median": int(np.median(chars)), "body_chars_seen_median": int(np.median(seen)),
                "body_share_seen_median": round(float(np.median(seen / np.maximum(chars, 1))), 2),
                "full_text_over_4000_chars": int(sum(per[i]["full_chars"] > 4000 for i in ix)),
                "brand_in_head": share(ix, "brand_head"),
                "brand_in_body": share(ix, "brand_body_in_input"),
                "brand_in_body_seen": share(ix, "brand_body_seen", "brand_body_in_input"),
                "form_in_head": share(ix, "form"), "password_field": share(ix, "password_field"),
                "act_text_in_input": share(ix, "act_in_input"),
                "act_text_seen": share(ix, "act_seen", "act_in_input"),
                "act_text_only_after_4000_chars": share(ix, "act_in_full_only"),
                "sensitive_text_in_input": share(ix, "sensitive_in_input"),
                "sensitive_text_seen": share(ix, "sensitive_seen", "sensitive_in_input"),
                "sensitive_text_only_after_4000_chars": share(ix, "sensitive_in_full_only"),
                "raw_labels": dict(sorted({lab: sum(rows[i]["raw"] == lab for i in ix)
                                           for lab in {rows[i]["raw"] for i in ix}}.items())),
                "brand_rule": int(sum(a["rule"][i] for i in ix)),
            }
        out["groups"][name] = g
    (R / "audit-input.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))

    if args.examples:
        rng = np.random.default_rng(3)
        lines = []
        for name, n in (("missed_scam", 4), ("false_scam_on_legit", 3), ("correct_scam", 2), ("correct_legit", 1)):
            ix = groups[name]
            for i in rng.choice(ix, size=min(n, len(ix)), replace=False):
                r, q = rows[i], per[i]
                text = r["plain"]
                head, _, body = text.partition(SEP)
                hw = host_words(head.split("\n")[0])
                enc = tok(text, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
                cut = [o for o in enc["offset_mapping"] if o[1] > 0][-1][1]
                seen_body = body[:max(0, cut - len(head) - len(SEP))]
                hidden = body[len(seen_body):]
                head_lines = [x for x in head.split("\n") if not x.startswith("url: ")]
                lines += [f"## {name} | label {r['raw']} | P(scam) {p[i, SCAM]:.3f} P(legit) {p[i, LEGIT]:.3f} "
                          f"P(casino) {p[i, CASINO]:.3f} | tokens {q['tokens']} | body seen "
                          f"{len(seen_body)}/{len(body)} chars | brand rule {bool(a['rule'][i])}",
                          "url: [site]/[path]"]
                lines += [anonymize(x, hw, brands)[:300] for x in head_lines]
                lines += ["--- seen (start):", anonymize(seen_body[:500], hw, brands),
                          "--- seen (end):", anonymize(seen_body[-200:], hw, brands) if len(seen_body) > 500 else "",
                          "--- not seen (start):", anonymize(hidden[:300], hw, brands) or "(nothing)",
                          f"act text: in input {q['act_in_input']}, seen {q['act_seen']}; "
                          f"sensitive: in input {q['sensitive_in_input']}, seen {q['sensitive_seen']}", ""]
        args.examples.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
