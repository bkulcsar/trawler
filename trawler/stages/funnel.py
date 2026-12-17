"""S2 (kit memory) and S3 (classifier): the free stages between the filter and the LLM.

For each page that passed the filter:
1. Make its training row (features, text, kit fingerprints) and save it. The row is small and
   stays forever, also when the saved page is deleted (store.keep_raw_days).
2. S2: does it copy a confirmed page? A kit match gives its class (scam, casino or legit).
3. S3: if S2 did not decide, the classifier gives p(legit), p(casino), p(scam):
   sure legit -> drop, sure casino -> casino, else -> LLM. A page with a brand or form sign
   always goes to the LLM.
4. Mode of the stage:
   shadow  the decision is saved, and the LLM reads the page anyway (to compare them).
   active  the decision is final: the LLM does not read the page. An audit sample of the
           dropped and casino decisions (audit.dropped, audit.casino) goes to the LLM anyway.
           Its labels measure the errors of the free stages and teach the next model.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import numpy as np

from .. import models, store
from ..classifier import dataset, features, kits
from ..store import now
from .filter import Filter
from .llm import sampled

log = logging.getLogger("trawler")


def save_row(db: sqlite3.Connection, uuid: str, host: str, f: dict, text: str, prints: kits.Prints) -> None:
    db.execute("INSERT OR IGNORE INTO rows (uuid, hostname, feature_version, features, text, kit_version, prints, "
               "created) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
               (uuid, host, features.FEATURE_VERSION, json.dumps(f), text, kits.KIT_VERSION,
                json.dumps(prints.to_json()), now()))


def make_row(row: dict, snap, flt: Filter) -> tuple[dict, str, kits.Prints]:
    fields = features.page_fields(snap.html if snap else None, row["hostname"])
    snap = snap or store_empty_snapshot(row)
    return (features.extract(row, fields, snap, flt), features.text_of(row, fields),
            kits.fingerprints(snap, fields, row["hostname"]))


def store_empty_snapshot(row: dict):
    from ..snapshot import Snapshot
    return Snapshot(ref=row.get("uuid") or "")


def reference_labels(db: sqlite3.Connection, which: str) -> dict[str, tuple[str, str, str]]:
    """uuid -> (class, category, brand) of the confirmed pages: a human verdict, or (which =
    confirmed) a high-confidence verdict of a page that went through all LLM layers."""
    out = {}
    for uuid, cat, conf, src, human, brand, depth, total in db.execute(
            "SELECT uuid, category, confidence, source, human_verdict, brand, depth, total FROM labels"):
        deep = store.reached_bottom(src, depth, total)
        raw = human or (cat if which == "confirmed" and deep and conf == "high" else None)
        cls = dataset.CLASS_OF.get(raw or "")
        if cls:
            out[uuid] = (cls, raw, brand or "")
    return out


def build_memory(db: sqlite3.Connection, which: str, flt: Filter) -> tuple[kits.KitMemory, dict]:
    """The kit memory from the training rows of the confirmed pages. A confirmed page without a
    row (a store of an older version) gets its row from its saved snapshot."""
    refs = reference_labels(db, which)
    have = {u for (u,) in db.execute("SELECT uuid FROM rows")}
    for uuid in [u for u in refs if u not in have]:
        site = db.execute("SELECT s.* FROM sites s JOIN labels l ON l.hostname = s.hostname WHERE l.uuid = ?",
                          (uuid,)).fetchone()
        snap = store.load_snapshot(db, uuid)
        if site is None or snap is None:
            continue
        f, text, prints = make_row(dict(site), snap, flt)
        save_row(db, uuid, site["hostname"], f, text, prints)
    db.commit()
    all_prints, ref_prints = [], []
    for uuid, host, p in db.execute("SELECT uuid, hostname, prints FROM rows WHERE prints IS NOT NULL"):
        pr = kits.Prints.from_json(json.loads(p))
        all_prints.append(pr)
        if uuid in refs:
            ref_prints.append((uuid, host, pr))
    mem = kits.KitMemory(common=kits.KitMemory.common_values(all_prints))
    for uuid, host, pr in ref_prints:
        mem.add(pr, refs[uuid][0], uuid, host)
    return mem, refs


def load_model(spec: str) -> dict | None:
    """The model {"model", "thresholds", "card"} of a store name or a file, or None. A model that
    cannot load safely leaves the classifier stage off: the LLM reads the pages."""
    if not spec:
        return None
    from ..classifier.modelfile import ModelFileError
    try:
        return models.load(spec)
    except (models.ModelError, ModelFileError) as e:
        log.warning("classifier model %s not used: %s; the classifier stage is off", spec, e)
        return None


class Funnel:
    def __init__(self, db: sqlite3.Connection, pack, cfg, flt: Filter | None = None) -> None:
        self.cfg = cfg
        self.flt = flt or Filter(pack)
        self.memory, self.refs = None, {}
        if cfg.kits.mode != "off":
            self.memory, self.refs = build_memory(db, cfg.kits.references, self.flt)
        self.model = self.candidate = None
        self.candidate_name = ""
        if cfg.classifier.mode != "off":
            self.model = load_model(models.active_spec(cfg.classifier.model))
            self.candidate_name = models.get_state().get("candidate", "")
            self.candidate = load_model(self.candidate_name) if self.candidate_name else None

    @staticmethod
    def classify(model: dict, f: dict, text: str, rule: bool) -> tuple[str, list[float]]:
        from ..classifier.model import route
        proba = model["model"].predict_proba([f], np.array([text], dtype=object))
        return str(route(proba, np.array([rule]), model["thresholds"])[0]), [float(x) for x in proba[0]]

    def process(self, db: sqlite3.Connection, row: dict, snap) -> str:
        """Decide one pending page. Return the decision: llm, drop, casino or scam."""
        uuid, host = row.get("uuid") or row["hostname"], row["hostname"]
        f, text, prints = make_row(row, snap, self.flt)
        save_row(db, uuid, host, f, text, prints)
        rule = features.brand_rule(f)
        stage, decision, proba, ref = "", "llm", [None, None, None], ""
        if self.memory is not None and len(self.memory):
            m = self.memory.match(prints, brand_sign=rule)
            if m:
                stage, ref = "kits", m.uuid
                decision = {"legit": "drop", "casino": "casino", "scam": "scam"}[m.label]
        if self.candidate is not None:   # a candidate model in shadow mode: only recorded
            c_decision, c_proba = self.classify(self.candidate, f, text, rule)
            db.execute("INSERT OR REPLACE INTO candidate_decisions (uuid, model, decision, p_legit, p_casino, p_scam, at) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?)", (uuid, self.candidate_name, c_decision, *c_proba, now()))
        if not stage and self.model is not None:
            stage = "classifier"
            decision, proba = self.classify(self.model, f, text, rule)
        if not stage:
            return "llm"
        mode = self.cfg.kits.mode if stage == "kits" else self.cfg.classifier.mode
        rate = {"drop": self.cfg.audit.dropped, "casino": self.cfg.audit.casino}.get(decision, 0.0)
        audit = mode == "active" and decision in ("drop", "casino") and sampled(uuid, rate, "audit")
        db.execute("INSERT OR REPLACE INTO decisions (uuid, hostname, stage, decision, mode, audit, p_legit, "
                   "p_casino, p_scam, kit_ref, model, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (uuid, host, stage, decision, mode, int(audit), *proba, ref,
                    (self.model["card"].get("name", "") if stage == "classifier" else ""), now()))
        if mode != "active" or decision == "llm" or audit:
            return "llm"
        if decision == "drop":
            db.execute("UPDATE sites SET state = 'dropped', category = 'benign', verified_at = ?, updated_at = ? "
                       "WHERE hostname = ?", (now(), now(), host))
        elif decision == "casino":
            db.execute("UPDATE sites SET state = 'scam', category = 'gambling', verified_at = ?, updated_at = ? "
                       "WHERE hostname = ?", (now(), now(), host))
        else:   # a copy of a confirmed scam: its category and brand
            _, category, brand = self.refs.get(ref, ("scam", "other_scam", ""))
            db.execute("UPDATE sites SET state = 'scam', category = ?, brand = ?, verified_at = ?, updated_at = ? "
                       "WHERE hostname = ?", (category, brand, now(), now(), host))
        return decision


def run_funnel(db: sqlite3.Connection, funnel: Funnel, limit: int = 1000) -> dict:
    """S2 and S3 for the pending pages that have no decision yet."""
    stats = {"llm": 0, "drop": 0, "casino": 0, "scam": 0}
    rows = [dict(r) for r in db.execute(
        "SELECT * FROM sites WHERE state = 'pending' AND COALESCE(uuid, hostname) NOT IN (SELECT uuid FROM decisions) "
        "AND COALESCE(uuid, hostname) NOT IN (SELECT uuid FROM rows) ORDER BY first_scan LIMIT ?", (limit,))]
    for row in rows:
        snap = store.load_snapshot(db, row.get("uuid") or "")
        stats[funnel.process(db, row, snap)] += 1
    db.commit()
    if rows:
        log.info("funnel: %s", stats)
    return stats
