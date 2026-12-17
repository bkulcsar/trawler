"""S2 kit memory and the hybrid classifier: the free stages between the filter and the LLM.

For each pending page (it passed the filter):
1. Parse the saved page one time (with a time limit) and make its row: the S3 features, the text
   head input and the kit fingerprints. The row is small and stays.
2. S2: a strict copy of a confirmed page takes the class of that page (final, source "kit").
3. Hybrid: S3-B4k and BERT C, the mean, and the frozen cutoff (trawler.hybrid). A confident page
   gets its local class (final, source "hybrid"). An uncertain page goes to the LLM (llm_wait).
4. An optional audit sample of the local decisions goes to the LLM too (audit.local_sample).

If the hybrid cannot run (a missing artifact, a load error, an exception on one page), the page
stays 'pending' with the error. The next cycle tries again. No page is sent to the LLM because a
local model is down: that would make the LLM cost follow the failures.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time

from .. import store
from ..classifier import features, kits
from ..evidence import parse_page
from ..snapshot import Snapshot
from ..hybrid.inputs import plain_text
from ..store import event, finish_site, now
from .filter import Filter, record_evidence_failure
from .llm import sampled

log = logging.getLogger("trawler")

CLASS_OF = {"benign": "legit", "parked": "legit", "gambling": "casino", "phishing": "scam", "lookalike": "scam",
            "other_scam": "scam"}
FINAL_OF_LOCAL = {"legit": "legit", "casino": "gambling", "scam": "scam"}
CATEGORY_OF_LOCAL = {"legit": "", "casino": "gambling", "scam": ""}   # the local models do not know the detail


def page_fields(html: str | None, host: str) -> dict:
    """The fields of the saved page, parsed in a child process with a time limit (Linux)."""
    if not html or not html.strip():
        return {"dom": False, "text": "", "inputs": [], "form_hosts": [], "description": "", "link_hosts": []}
    got = parse_page(html, host)
    if got is None:
        log.warning("classify: the saved page of %s could not be parsed in time; title only", host)
        return {"dom": False, "text": "", "inputs": [], "form_hosts": [], "description": "", "link_hosts": []}
    text, inputs, form_hosts, description, link_hosts = got
    return {"dom": True, "text": text, "inputs": inputs, "form_hosts": form_hosts, "description": description,
            "link_hosts": link_hosts}


def save_row(db: sqlite3.Connection, uuid: str, host: str, f: dict, text: str, prints: kits.Prints) -> None:
    db.execute("INSERT OR REPLACE INTO rows (uuid, hostname, feature_version, features, text, kit_version, prints, "
               "created) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
               (uuid, host, features.FEATURE_VERSION, json.dumps(f), text, kits.KIT_VERSION,
                json.dumps(prints.to_json()), now()))


def reference_labels(db: sqlite3.Connection, which: str) -> dict[str, tuple[str, str, str]]:
    """uuid -> (class, category, brand) of the confirmed pages of this store: a human correction, or
    (which = confirmed) a high-confidence label of a page that went through all LLM layers."""
    out = {}
    for uuid, cat, conf, src, brand, depth, total in db.execute(
            "SELECT uuid, category, confidence, source, brand, depth, total FROM labels"):
        deep = store.reached_bottom(src, depth, total)
        if which == "confirmed" and deep and conf == "high" and cat in CLASS_OF:
            out[uuid] = (CLASS_OF[cat], cat, brand or "")
    for uuid, cat in db.execute("SELECT uuid, category FROM reviews WHERE id IN "
                                "(SELECT MAX(id) FROM reviews GROUP BY hostname)"):
        if cat in CLASS_OF:
            out[uuid] = (CLASS_OF[cat], cat, "")
        else:
            out.pop(uuid, None)
    return out


def build_memory(db: sqlite3.Connection, which: str) -> tuple[kits.KitMemory, dict]:
    """The kit memory: the imported references (kit_refs) and the confirmed pages of this store."""
    refs = reference_labels(db, which)
    all_prints, entries = [], []
    for uuid, host, cls, cat, brand, p in db.execute("SELECT uuid, hostname, class, category, brand, prints FROM kit_refs"):
        pr = kits.Prints.from_json(json.loads(p))
        all_prints.append(pr)
        if cls:
            entries.append((uuid, host, pr, (cls, cat or "", brand or "")))
    for uuid, host, p in db.execute("SELECT uuid, hostname, prints FROM rows WHERE prints IS NOT NULL"):
        pr = kits.Prints.from_json(json.loads(p))
        all_prints.append(pr)
        if uuid in refs:
            entries.append((uuid, host, pr, refs[uuid]))
    mem = kits.KitMemory(common=kits.KitMemory.common_values(all_prints))
    info = {}
    for uuid, host, pr, ref in entries:
        mem.add(pr, ref[0], uuid, host)
        info[uuid] = ref
    return mem, info


class Classifier:
    """The S2 and hybrid stage. `hybrid` is a loaded trawler.hybrid.Hybrid, or None when it could not
    load (then `hybrid_error` says why, and the pages wait)."""

    def __init__(self, db: sqlite3.Connection, cfg, flt: Filter, hybrid=None, hybrid_error: str = "") -> None:
        self.cfg, self.flt = cfg, flt
        self.hybrid, self.hybrid_error = hybrid, hybrid_error
        self.brands = {b.id: b for b in flt.matcher.wl.brands}
        self.memory, self.refs = (build_memory(db, cfg.kits.references) if cfg.kits.enabled else (None, {}))

    def brand_hint(self, host: str, f: dict) -> str:
        best = self.flt.matcher.match(host).best
        if best:
            b = self.brands.get(best.brand)
            return b.name if b else best.brand
        return ""

    def process(self, db: sqlite3.Connection, row: dict) -> str:
        """Decide one pending page. Return: kit, local, llm or wait (the hybrid is down)."""
        uuid, host = row.get("uuid") or row["hostname"], row["hostname"]
        try:
            snap = store.load_snapshot(db, row.get("uuid") or "")
            fields = page_fields(snap.html if snap else None, host)
        except Exception:
            log.exception("cannot read stored page for %s", host)
            fields = None
        if fields is None or not fields["dom"]:
            record_evidence_failure(db, row, "hybrid")
            return "wait"
        snap = snap or Snapshot(ref=uuid)
        f = features.extract(row, fields, snap, self.flt)
        text = features.text_of(row, fields)
        prints = kits.fingerprints(snap, fields, host)
        hint = self.brand_hint(host, f)
        # All computation (kit match, models) comes before the first write: the write transaction
        # stays short, so the web app can save a review between two pages.
        m = None
        if self.memory is not None and len(self.memory):
            m = self.memory.match(prints, brand_sign=features.brand_rule(f))
        r = err = None
        if not m and self.hybrid is not None:
            try:
                r = self.hybrid.classify(f, text, plain_text(row, fields, f, self.flt, self.brands))
            except Exception as e:   # one bad page must not stop the stage
                log.exception("hybrid failed on %s", host)
                err = e
        save_row(db, uuid, host, f, text, prints)
        db.execute("UPDATE sites SET brand_hint = ? WHERE hostname = ?", (hint, host))

        if m:
            cls, category, brand = self.refs.get(m.uuid, (m.label, "", ""))
            category = category or CATEGORY_OF_LOCAL[cls]
            db.execute("INSERT OR REPLACE INTO decisions (uuid, hostname, stage, decision, mode, audit, kit_ref, at) "
                       "VALUES (?, ?, 'kits', ?, 'active', 0, ?, ?)",
                       (uuid, host, {"legit": "drop", "casino": "casino", "scam": "scam"}[cls], m.uuid, now()))
            finish_site(db, host, FINAL_OF_LOCAL[cls], "kit", category, brand or (hint if cls == "scam" else ""))
            event(db, host, uuid, "kit", "ok", f"copy of the confirmed page {m.hostname} ({cls}; matched: "
                                               f"{', '.join(sorted(m.kinds))})")
            return "kit"

        if self.hybrid is None:
            db.execute("UPDATE sites SET error = ?, updated_at = ? WHERE hostname = ?",
                       (f"classifier unavailable: {self.hybrid_error}"[:300], now(), host))
            return "wait"
        if r is None:
            db.execute("UPDATE sites SET error = ?, updated_at = ? WHERE hostname = ?",
                       (f"classifier error: {err}"[:300], now(), host))
            event(db, host, uuid, "hybrid", "error", str(err))
            return "wait"
        audit = r.route == "local" and sampled(uuid, self.cfg.audit.local_sample, "audit")
        db.execute("INSERT OR REPLACE INTO classifications (uuid, hostname, model, variant, s3_legit, s3_casino, s3_scam, "
                   "bert_legit, bert_casino, bert_scam, p_legit, p_casino, p_scam, top, local_class, route, reason, "
                   "audit, ms_s3, ms_bert, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (uuid, host, self.hybrid.name, self.hybrid.variant, *r.p_s3, *r.p_bert, *r.p_hybrid, r.top,
                    r.local_class, r.route, r.reason, int(audit), r.ms_s3, r.ms_bert, now()))
        if r.route == "local" and not audit:
            finish_site(db, host, FINAL_OF_LOCAL[r.local_class], "hybrid", CATEGORY_OF_LOCAL[r.local_class],
                        hint if r.local_class == "scam" else "", "high")
            event(db, host, uuid, "hybrid", "ok", r.reason)
            return "local"
        db.execute("UPDATE sites SET state = 'llm_wait', error = '', updated_at = ? WHERE hostname = ?", (now(), host))
        event(db, host, uuid, "hybrid", "refer", r.reason + (" (audit sample)" if audit else ""))
        return "llm"


def run_classify(db: sqlite3.Connection, clf: Classifier, limit: int) -> dict:
    """S2 and the hybrid for the pending pages, oldest first, at most `limit` pages."""
    stats = {"kit": 0, "local": 0, "llm": 0, "wait": 0, "seconds": 0.0}
    rows = [dict(r) for r in db.execute("SELECT * FROM sites WHERE state = 'pending' ORDER BY first_scan LIMIT ?",
                                        (limit,))]
    t0 = time.monotonic()
    for row in rows:
        stats[clf.process(db, row)] += 1
        db.commit()
    stats["seconds"] = round(time.monotonic() - t0, 1)
    if rows:
        log.info("classify: %s", stats)
    return stats
