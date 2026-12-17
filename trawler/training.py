"""Training: a new classifier from all the labels, then a shadow test against the active model.

A training makes a NEW model from all the training rows and labels (old and new). It does not
continue the training of the old model: tree models cannot correct old trees, and a model that
learns only new pages forgets the old kits. The knowledge is in the labels.

With a model from the model store, the new model gets the scores of the store model as inputs
(the "prior"), so the store knowledge stays when the own labels are still few.

Training modes (training.mode):
  manual      only `trawler train`; `trawler model promote` makes a candidate active
  candidate   each every_days, the service trains a candidate. It runs in shadow mode next to
              the active model; you compare them (trawler model compare) and promote it
  automatic   as candidate; after SHADOW_DAYS the service promotes the candidate if it loses no
              more scams than the active model and sends not much more pages to the LLM
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import models, paths
from .config import Config

log = logging.getLogger("trawler")

MIN_LABELS = 500          # a training needs at least this many labels
MIN_SCAMS = 30            # ... and this many scam labels
SHADOW_DAYS = 7           # automatic mode: the shadow test runs at least this long
MIN_COMPARED = 200        # ... and compares at least this many labelled pages
LLM_SHARE_MARGIN = 0.02   # the candidate may send this much more of the pages to the LLM


def stores(cfg: Config) -> list[Path]:
    from .pipeline import STORE_FILE
    return [p for p in (paths.data(STORE_FILE), paths.data("backfill.db"), paths.data("labels.db")) if p.exists()]


def train(cfg: Config, name: str | None = None, prior: str | None = None, folds: int = 5, seed: int = 1) -> dict:
    """Train a model from the labels of the stores and save it as data/models/NAME.zip.
    Return its card (with the SHA-256 of the file)."""
    from .classifier import modelfile
    from .classifier.model import FunnelModel, choose_thresholds, funnel_stats
    from .classifier.records import arrays, build, class_metrics, oof_proba

    dbs = stores(cfg)
    if not dbs:
        raise SystemExit("no store with labels")
    recs = build(dbs, cfg.pack, audit={"drop": cfg.audit.dropped, "casino": cfg.audit.casino})
    rows, texts, y, w, groups, rule, rnd = arrays(recs)
    n_scam = int((y == 2).sum())
    if len(y) < MIN_LABELS or n_scam < MIN_SCAMS:
        raise SystemExit(f"too few labels for a training: {len(y)} labels, {n_scam} scams "
                         f"(at least {MIN_LABELS} and {MIN_SCAMS})")
    prior = prior if prior is not None else models.get_state().get("prior")
    prior_model = models.load(prior)["model"] if prior else None
    log.info("training on %d pages (%d scams) from %s%s", len(y), n_scam, ", ".join(p.name for p in dbs),
             f", with the prior model {prior}" if prior else "")
    proba = oof_proba(rows, texts, y, w, groups, folds, seed, prior=prior_model)
    t = choose_thresholds(proba, y, rule, cfg.classifier.max_scam_loss)
    model = FunnelModel(seed, folds, prior=prior_model).fit(rows, texts, y, w, groups)
    name = name or f"{cfg.pack}-{datetime.now(timezone.utc):%Y%m%d-%H%M}"
    scans = sorted(r["first_scan"] for r in recs if r["first_scan"])
    card = {
        "name": name, "pack": cfg.pack, "created": models.now(), "prior": prior or "",
        "data": {"pages": len(y), "first_scan": scans[0] if scans else "", "last_scan": scans[-1] if scans else "",
                 "classes": {c: int((y == i).sum()) for i, c in enumerate(("legit", "casino", "scam"))},
                 "sources": {s: sum(r["source"] == s for r in recs) for s in ("human", "deep", "first")}},
        "cross_validation": {"metrics": class_metrics(proba, y),
                             "funnel_random": funnel_stats(proba[rnd], y[rnd], rule[rnd], t) if rnd.any() else {},
                             "funnel_all": funnel_stats(proba, y, rule, t)},
        "note": "Thresholds and results from grouped cross-validation (a domain and its kit copies are never "
                "in the training and the test part at the same time). Test a model in shadow mode first.",
    }
    path = models.local_path(name)
    card["sha256"] = modelfile.save(model, t, card, path)
    log.info("model %s written: %s (sha256 %s), thresholds %s", name, path, card["sha256"][:16], t)
    return card


# --- Shadow test and promotion ---

def compare(db: sqlite3.Connection, candidate: str, since: str) -> dict:
    """The candidate and the active model on the same labelled pages (LLM or human) since the
    candidate started. A page that the active model dropped without an audit has no label and is
    not in the comparison."""
    out = {}
    q = ("SELECT {d}.decision, COALESCE(l.human_verdict, l.category) AS label FROM {t} {d} "
         "JOIN labels l ON l.uuid = {d}.uuid WHERE {d}.at >= ? {extra}")
    for who, table, extra in (("candidate", "candidate_decisions", "AND c.model = ?"),
                              ("active", "decisions", "AND a.stage = 'classifier'")):
        alias = "c" if who == "candidate" else "a"
        args = (since, candidate) if who == "candidate" else (since,)
        rows = db.execute(q.format(d=alias, t=table, extra=extra), args).fetchall()
        n = len(rows)
        scams = [r for r in rows if r[1] in ("phishing", "lookalike", "other_scam")]
        out[who] = {"pages": n,
                    "llm_share": round(sum(r[0] == "llm" for r in rows) / n, 4) if n else None,
                    "scams": len(scams), "scams_dropped": sum(r[0] == "drop" for r in scams),
                    "casino_wrong": sum(r[0] == "casino" and r[1] != "gambling" for r in rows)}
    return out


def better(c: dict, max_scam_loss: float) -> tuple[bool, str]:
    """Is the candidate good enough to replace the active model? (automatic mode)"""
    cand, act = c["candidate"], c["active"]
    if cand["pages"] < MIN_COMPARED:
        return False, f"only {cand['pages']} labelled pages to compare (at least {MIN_COMPARED})"
    if act["pages"] == 0:   # no active model yet: the candidate must keep the scam loss limit
        ok = cand["scams_dropped"] <= max_scam_loss * max(1, cand["scams"])
        return ok, f"no active model; candidate lost {cand['scams_dropped']} of {cand['scams']} scams"
    if cand["scams_dropped"] > act["scams_dropped"]:
        return False, f"the candidate lost more scams ({cand['scams_dropped']} > {act['scams_dropped']})"
    if cand["llm_share"] > act["llm_share"] + LLM_SHARE_MARGIN:
        return False, f"the candidate sends more pages to the LLM ({cand['llm_share']:.1%} > {act['llm_share']:.1%})"
    return True, "the candidate loses no more scams and does not cost more LLM pages"


def _ago(ts: str | None) -> timedelta | None:
    if not ts:
        return None
    return datetime.now(timezone.utc) - datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def maintain(cfg: Config, db: sqlite3.Connection) -> str:
    """Called by the service after each cycle: train a candidate when it is due, and in
    automatic mode promote or drop it after the shadow test. Return what it did ('' if nothing)."""
    if cfg.training.mode == "manual" or cfg.classifier.mode == "off":
        return ""
    s = models.get_state()
    if s.get("candidate"):
        if cfg.training.mode != "automatic":
            return ""
        age = _ago(s.get("candidate_since"))
        if age is None or age < timedelta(days=SHADOW_DAYS):
            return ""
        result = compare(db, s["candidate"], s["candidate_since"])
        ok, why = better(result, cfg.classifier.max_scam_loss)
        if ok:
            models.promote()
            log.info("model %s promoted: %s", s["candidate"], why)
            return f"promoted {s['candidate']}"
        if result["candidate"]["pages"] >= MIN_COMPARED:
            models.set_state(candidate=None, candidate_since=None, rejected=s["candidate"])
            log.info("candidate %s rejected: %s", s["candidate"], why)
            return f"rejected {s['candidate']}"
        return ""
    last = _ago(s.get("last_training"))
    if last is not None and last < timedelta(days=cfg.training.every_days):
        return ""
    try:
        card = train(cfg)
    except SystemExit as e:   # too few labels: try again at the next interval
        models.set_state(last_training=models.now())
        log.info("training skipped: %s", e)
        return ""
    models.set_state(candidate=card["name"], candidate_since=models.now(), last_training=models.now())
    return f"trained {card['name']}"
