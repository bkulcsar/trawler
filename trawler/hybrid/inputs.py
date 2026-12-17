"""The inputs of the two hybrid models, built from one parsed page.

S3 input    the 58 page, host and scan features (trawler.classifier.features.extract) and the
            text head input (title, description, the first 1,500 characters of visible text).
BERT input  the "plain" text form of the BERT research (research/bert/export.py, input form
            version 1): URL with path, title, description, a brand line, a form line, then the
            visible text (at most 4,000 characters). The tokenizer cuts it at 512 tokens.

The plain form must stay byte-identical to the research form: the frozen BERT C model learned it.
A change here needs a new model and a new input form version.
"""

from __future__ import annotations

from ..evidence import path_of

PLAIN_FORM_VERSION = 1


def brand_line(host: str, f: dict, flt, brands: dict) -> str:
    best = flt.matcher.match(host).best
    if best:
        b = brands.get(best.brand)
        official = ", ".join(b.domains[:4]) if b else ""
        rel = "lookalike" if best.lookalike else "name in hostname"
        return f"brand: {b.name if b else best.brand} | official: {official} | relation: {rel}"
    if f.get("brand_in_title"):
        return "brand: named in the title | relation: not an official domain"
    return "brand: none"


def plain_text(site: dict, fields: dict, f: dict, flt, brands: dict) -> str:
    """The BERT input of one page. `fields` comes from trawler.classifier.features.page_fields
    (or the same keys from a parse with a time limit); `f` is the S3 feature row."""
    host = site["hostname"]
    inputs = fields.get("inputs") or []
    form_to = ("other host" if f.get("form_other_host") else "same site") if inputs else "no form"
    head = [f"url: {host}{path_of(site.get('url') or '')}",
            f"title: {site.get('title') or ''}",
            f"description: {fields.get('description') or 'none'}",
            brand_line(host, f, flt, brands),
            f"form: {', '.join(inputs[:12]) or 'none'} | posts to: {form_to}"]
    body = (fields.get("text") or "") or "(no saved page)"
    return "\n".join(head + ["---", body])
