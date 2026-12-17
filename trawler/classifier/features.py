"""Features of one page, from the data of the scan time only (the same in training and live use).

Inputs: the search fields of the page (the sites row), and the Snapshot of the scan (the
neutral format of trawler.snapshot, with the saved page). The extractor never opens the live
page, and it reads no data of one source directly.

Not used, because they come from how we collected the page: the source name and the query. The
Snapshot has no verdicts of the source or of other people (leakage).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlsplit

from trawler.evidence import Evidence, Trust, page_text
from trawler.stages.filter import CARD_FIELD, Filter

from ..snapshot import Snapshot

FEATURE_VERSION = 2   # 2: post_requests read from the short request form of the store
# The trust signs (trust_features) are not S3 features: on 1 Dec 2026 they improved the
# cross-validation a little (scam AP 0.795 -> 0.806) but not the time test (LLM share 35.9% ->
# 44.2%, scams lost 1 -> 3 of 39). The BERT research uses them in its text input.
TEXT_CHARS = 1500
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "is.gd", "rb.gy", "cutt.ly", "shorturl.at", "ow.ly",
              "buff.ly", "rebrand.ly", "t.ly", "goo.su", "qrco.de", "tiny.cc", "s.id", "lnkd.in"}
EMAIL_FIELD = re.compile(r"mail", re.I)
PHONE_FIELD = re.compile(r"phone|tel|mobil|telefon", re.I)
NAME_FIELD = re.compile(r"name|nev|név|vezetek|keresztnev", re.I)

# Categorical features: the model encodes them, rare values become one "rare" value.
CATEGORICAL = ("tld", "language", "tls_issuer", "country", "asn", "server", "method", "redirected",
               "match_rule")


def _host(url: str | None) -> str:
    try:
        return (urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return ""


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _longest_run(s: str, chars: str) -> int:
    best = cur = 0
    for ch in s:
        cur = cur + 1 if ch in chars else 0
        best = max(best, cur)
    return best


def page_fields(dom: str | None, hostname: str) -> dict:
    """The fields of the saved page (text, inputs, form hosts, description, link hosts)."""
    if not dom:
        return {"dom": False, "text": "", "inputs": [], "form_hosts": [], "description": "", "link_hosts": [],
                "trust": None}
    p = page_text(dom, hostname)
    return {"dom": True, "text": p.text, "inputs": p.inputs, "form_hosts": p.form_hosts,
            "description": p.description, "link_hosts": p.link_hosts, "trust": p.trust}


def _own_domain(domain: str, host: str, reg: str) -> bool:
    return domain in (host, reg) or domain.endswith("." + reg)


def trust_features(t: Trust | None, host: str, reg: str) -> dict:
    """The trust signs of the page as numbers. NaN if the saved page is not available."""
    if t is None:
        return {k: math.nan for k in TRUST_KEYS}
    own = [d for d in t.email_domains if _own_domain(d, host, reg)]
    return {
        "internal_links": float(t.internal_links),
        "external_links": float(t.external_links),
        "header_links": float(t.header_links),
        "footer_links": float(t.footer_links),
        "policy_links": float(t.policy_links),
        "own_email": float(bool(own)),
        "other_email": float(len(t.email_domains) > len(own)),
        "cookie_words": float(t.cookie_words),
        "consent_script": float(t.consent_script),
        "captcha": float(t.captcha),
        "og_image": float(t.og_image),
        "meta_keywords": float(t.meta_keywords),
        "meta_author": float(t.meta_author),
        "video": float(t.video),
    }


TRUST_KEYS = tuple(trust_features(Trust(), "", "x").keys())


def text_of(site: dict, fields: dict) -> str:
    """The text for the text model: title, description, and the start of the visible text."""
    return "\n".join([site.get("title") or "", fields.get("description") or "",
                      (fields.get("text") or "")[:TEXT_CHARS]])


def extract(site: dict, fields: dict, snap: Snapshot, flt: Filter) -> dict:
    """One row of features. Numbers are floats (NaN if unknown); CATEGORICAL values are strings."""
    host = site["hostname"].lower()
    labels = host.split(".")
    reg = (site.get("registered_domain") or host).lower()
    reg_label = reg.split(".")[0]
    inputs = fields.get("inputs") or []
    form_hosts = fields.get("form_hosts") or []
    link_hosts = [h.split(" (")[0] for h in fields.get("link_hosts") or []]
    title = site.get("title") or ""

    match = flt.matcher.match(host)
    best = match.best
    ev = Evidence(hostname=host, registered_domain=reg, shared_host=bool(site.get("shared_host")),
                  url_path="", title=title, language=site.get("language") or "", domain_age_days="",
                  tls_issuer="", tls_valid_from="", server_country="", asn="", scan_time="",
                  inputs=inputs)
    sig = flt.signals(site, ev, match)

    first_hop = _host(snap.first_url) or _host(site.get("first_hop"))
    post_hosts = {_host(r.url) for r in snap.requests if r.method == "POST"}
    post_hosts.discard("")
    own = {host, reg}

    f = {
        # hostname
        "host_len": len(host),
        "host_labels": len(labels),
        "reg_label_len": len(reg_label),
        "host_digits": sum(ch.isdigit() for ch in host),
        "host_hyphens": host.count("-"),
        "host_digit_run": _longest_run(host, "0123456789"),
        "reg_entropy": _entropy(reg_label),
        "reg_vowel_share": sum(ch in "aeiou" for ch in reg_label) / max(1, len(reg_label)),
        "shared_host": float(bool(site.get("shared_host"))),
        "punycode": float("xn--" in host),
        "www": float(labels[0] == "www"),
        "tld": labels[-1] if len(labels) > 1 else "",
        # brand matcher and filter signs
        "match_score": float(best.score) if best else 0.0,
        "match_queued": float(match.queued),
        "match_rule": best.rule if best else "",
        "match_lookalike": float(bool(best and best.lookalike)),
        "match_lures": float(len(best.lures)) if best else 0.0,
        "abused_tld": float(bool(best and best.abused_tld)),
        "brand_in_title": float(sig.brand_in_title),
        "lure_in_title": float(sig.lure_in_title),
        "gambling_in_title": float(sig.gambling_in_title),
        "intl_brand": float(sig.intl_brand),
        # domain and certificate
        "apex_age_days": _num(site.get("apex_age_days")),
        "domain_age_days": _num(snap.domain_age_days),
        "tls_age_days": _num(snap.tls_age_days),
        "tls_valid_days": _num(snap.tls_valid_days),
        "tls_issuer": site.get("tls_issuer") or snap.tls_issuer or "",
        "country": site.get("country") or snap.country or "",
        "asn": site.get("asn") or snap.asn or "",
        "server": (snap.server or "").split("/")[0].lower(),
        "in_tranco": float(bool(site.get("tranco_rank"))),
        "language": site.get("language") or "",
        # page
        "dom": float(bool(fields.get("dom"))),
        "title_len": float(len(title)),
        "text_len": float(len(fields.get("text") or "")),
        "description": float(bool(fields.get("description"))),
        "inputs": float(len(inputs)),
        "password_field": float(any(i.startswith("password") for i in inputs)),
        "card_field": float(any(CARD_FIELD.search(i) for i in inputs)),
        "email_field": float(any(EMAIL_FIELD.search(i) for i in inputs)),
        "phone_field": float(any(PHONE_FIELD.search(i) for i in inputs)),
        "name_field": float(any(NAME_FIELD.search(i) for i in inputs)),
        "form_other_host": float(any(h not in own for h in form_hosts)),
        "link_hosts": float(len(link_hosts)),
        # scan
        "method": snap.scan_method or "",
        "redirected": snap.redirected or "",
        "first_hop_other": float(bool(first_hop) and first_hop not in own),
        "first_hop_shortener": float(first_hop in SHORTENERS),
        "status": _num(snap.status),
        "n_domains": float(len(snap.domains)),
        "n_urls": float(snap.urls or 0),
        "n_ips": float(len(snap.ips)),
        "n_countries": float(len(snap.countries)),
        "n_link_domains": float(len(snap.link_domains)),
        "secure_share": _num(snap.secure_share),
        "total_links": _num(snap.total_links),
        "post_requests": float(len(post_hosts)),
        "post_other_host": float(any(h not in own for h in post_hosts)),
    }
    return f


def brand_rule(f: dict) -> bool:
    """The brand-or-form rule of step 2: these pages always go to the LLM."""
    return bool(f["match_queued"] or f["brand_in_title"] or f["intl_brand"]
                or f["password_field"] or f["card_field"])
