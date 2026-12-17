"""The LLM layers: each page goes deeper only while the verdicts send it on.

Layer 1 reads each page that the free stages sent (and the filter sample). After a verdict:
  - a verdict in pass_on (harmful, unsure)    -> the next layer reads the page
  - a casino verdict with high confidence      -> stops (stop_on_sure_casino), except a sample
  - another verdict                            -> stops, except the sample of the next layer
  - the last layer                             -> stops
The final label is the verdict of the deepest layer that gave a verdict.

Each layer has its own provider. A direct layer answers in this cycle; a batch layer sends its
requests as one batch and reads the answers in a later cycle. The jobs are in the store, so a
stop or a reboot loses nothing. The samples come from a hash of the scan id: the same page
always gets the same choice.

An API error at any layer: the page goes back to 'pending', and the next cycle starts again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from .. import evidence as evidence_mod
from .. import store
from ..llm import LLMUnavailable
from ..llm.verdict import HARMFUL, Result, Verdict
from ..store import now, today_total

log = logging.getLogger("trawler")


def sampled(uuid: str, rate: float, salt: str) -> bool:
    """A fixed random choice for each scan: the same uuid gives the same answer."""
    if rate <= 0:
        return False
    h = int(hashlib.sha256(f"{salt}:{uuid}".encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def retry(res: Result) -> bool:
    """An API or connection error: try again in a later cycle."""
    return bool(res.error) and res.error not in ("refusal", "max_tokens") and not res.error.startswith("bad ")


def result_to_json(res: Result) -> dict:
    return {"verdict": res.verdict.model_dump() if res.verdict else None, "error": res.error,
            "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
            "cache_read_tokens": res.cache_read_tokens, "cache_write_tokens": res.cache_write_tokens}


def result_from_json(d: dict) -> Result:
    d = dict(d)
    v = d.pop("verdict")
    return Result(Verdict.model_validate(v) if v else None, **d)


def state_of(res: Result) -> str:
    if res.verdict is None or res.category == "unsure":
        return "unsure"
    return "scam" if res.category in HARMFUL else "benign"


def _no_action(db: sqlite3.Connection, row: dict, state: str) -> None:
    pass


@dataclass
class Layer:
    name: str
    verifier: object            # trawler.llm.verifier.Verifier: .model, .request(text, id), .llm
    batch: bool = False
    workers: int = 4
    sample: float = 0.0

    @property
    def uses_batch(self) -> bool:
        return self.batch and bool(getattr(self.verifier.llm, "supports_batch", False))

    @property
    def price(self) -> float:
        return getattr(self.verifier.llm, "batch_price", 1.0) if self.uses_batch else 1.0

    def ask(self, text: str, rid: str) -> Result:
        return self.verifier.llm.verify(self.verifier.request(text, rid))


@dataclass
class LLMContext:
    layers: list[Layer]
    pass_on: tuple[str, ...] = ("harmful", "unsure")
    stop_on_sure_casino: bool = True
    casino_sample: float = 0.10
    filter_sample: float = 0.05
    # Called after each label: save the screenshot, apply the evidence retention.
    on_labelled: Callable[[sqlite3.Connection, dict, str], None] = field(default=_no_action)


def go_deeper(res: Result, key: str, level: int, sample: str, ctx: LLMContext) -> tuple[bool, str]:
    """After the verdict of layer `level` (1-based): does layer level + 1 read the page?
    Return (yes or no, the sample name of the page)."""
    if res.error or level >= len(ctx.layers):
        return False, sample
    nxt = ctx.layers[level]
    v = res.verdict
    if res.harmful:
        if ctx.stop_on_sure_casino and res.category == "gambling" and v is not None and v.confidence == "high":
            if sampled(key, ctx.casino_sample, "casino"):
                return True, sample or "casino_sample"
            return False, sample
        if "harmful" in ctx.pass_on:
            return True, sample
    # The sample is chosen before the unsure rule, so it stays a random sample of the stopped pages.
    if not sample and sampled(key, nxt.sample, f"sample:{nxt.name}"):
        return True, f"sample_{nxt.name}"
    if res.category == "unsure" and "unsure" in ctx.pass_on:
        return True, sample
    return False, sample


def new_stats() -> dict:
    return {"labelled": 0, "scam": 0, "benign": 0, "unsure": 0, "retry": 0, "deeper": 0, "filter_sample": 0,
            "cost_usd": 0.0, "queued": 0, "sent": 0, "open": 0, "new_confirmed": []}


def _store_verdict(db: sqlite3.Connection, host: str, level: int, layer: Layer, res: Result) -> float:
    v = res.verdict
    cost = res.cost(layer.verifier.model) * layer.price
    db.execute(
        "INSERT INTO verdicts (hostname, level, model, category, confidence, brand, asks_for, reasons, "
        "error, input_tokens, output_tokens, cost_usd, seconds, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (host, level, layer.verifier.model, res.category, v.confidence if v else "", v.brand if v else "",
         json.dumps(v.asks_for) if v else "", " ".join(v.reasons) if v else "", res.error,
         res.input_tokens + res.cache_read_tokens + res.cache_write_tokens, res.output_tokens,
         cost, res.seconds, now()))
    return cost


def finish(db: sqlite3.Connection, row: dict, sample: str, results: list[tuple[int, Result]],
           stats: dict, ctx: LLMContext) -> None:
    """Store the label (the deepest verdict) and the site state of one page."""
    host = row["hostname"]
    with_verdict = [(lv, r) for lv, r in results if r.verdict is not None]
    level, res = with_verdict[-1] if with_verdict else results[-1]
    layer = ctx.layers[level - 1]
    depth, total = results[-1][0], len(ctx.layers)
    v = res.verdict
    by_level = dict(results)
    first, second = by_level.get(1), by_level.get(2)
    layers_json = json.dumps([{"layer": ctx.layers[lv - 1].name, "model": ctx.layers[lv - 1].verifier.model,
                               "category": r.category, "confidence": r.verdict.confidence if r.verdict else ""}
                              for lv, r in results])
    db.execute(
        "INSERT OR REPLACE INTO labels (uuid, hostname, category, confidence, brand, source, sample, filter_reason, "
        "haiku_category, haiku_confidence, sonnet_category, sonnet_confidence, labelled_at, depth, total, layers) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (row["uuid"] or host, host, res.category, v.confidence if v else "", v.brand if v else "", layer.name,
         sample, row.get("filter_reason") or "",
         first.category if first else "", first.verdict.confidence if first and first.verdict else "",
         second.category if second else "", second.verdict.confidence if second and second.verdict else "",
         now(), depth, total, layers_json))
    state = state_of(res)
    if sample != "filter_sample":
        db.execute("UPDATE sites SET state = ?, category = ?, brand = ?, confidence = ?, verified_at = ?, "
                   "updated_at = ? WHERE hostname = ?",
                   (state, res.category, v.brand if v else "", v.confidence if v else "", now(), now(), host))
        stats[state] += 1
        if state == "scam" and v and v.confidence == "high" and (depth == total or res.category == "gambling"):
            stats["new_confirmed"].append(host)
    if sample:
        stats[sample] = stats.get(sample, 0) + 1
    ctx.on_labelled(db, row, state)
    stats["labelled"] += 1


def todo_pages(db: sqlite3.Connection, since: str, filter_rate: float, limit: int) -> list[tuple[dict, str]]:
    """The pending pages (an audited page has its sample name), and the filter sample of the
    pages filtered at or after `since`."""
    pending = [dict(r) for r in db.execute(
        "SELECT s.*, d.decision AS audit_of FROM sites s LEFT JOIN decisions d ON d.uuid = s.uuid AND d.audit = 1 "
        "WHERE s.state = 'pending' ORDER BY s.first_scan LIMIT ?", (limit,))]
    filtered = [dict(r) for r in db.execute(
        "SELECT * FROM sites WHERE state = 'filtered' AND filter_reason = 'old_no_risk' AND updated_at >= ? "
        "AND COALESCE(uuid, hostname) NOT IN (SELECT uuid FROM labels) "
        "AND COALESCE(uuid, hostname) NOT IN (SELECT uuid FROM jobs WHERE done IS NULL)", (since,))]
    return [(r, f"audit_{r['audit_of']}" if r.get("audit_of") else "") for r in pending] + \
        [(r, "filter_sample") for r in filtered if sampled(r["uuid"] or r["hostname"], filter_rate, "filter")]


def page_evidence(db: sqlite3.Connection, row: dict):
    snap = store.load_snapshot(db, row.get("uuid") or "")
    return evidence_mod.build(row, row.get("registered_domain") or row["hostname"], bool(row.get("shared_host")),
                              snap.html if snap else None)


class LLMStage:
    def __init__(self, db: sqlite3.Connection, ctx: LLMContext, budget_usd: float) -> None:
        self.db, self.ctx, self.budget = db, ctx, budget_usd
        self.stats = new_stats()

    def spent(self) -> float:
        return today_total(self.db, "cost_usd") + self.stats["cost_usd"]

    def apply(self, job: dict, level: int, res: Result) -> None:
        """The verdict of layer `level` for one job: go deeper, or finish the page."""
        db, layer = self.db, self.ctx.layers[level - 1]
        host = job["hostname"]
        self.stats["cost_usd"] += _store_verdict(db, host, level, layer, res)
        row = {"uuid": job["uuid"], "hostname": host, "filter_reason": job["filter_reason"]}
        if retry(res):
            self.stats["retry"] += 1
            log.warning("LLM error on %s (layer %s): %s", host, layer.name, res.error)
            if job["sample"] != "filter_sample":
                db.execute("UPDATE sites SET state = 'pending', updated_at = ? WHERE hostname = ? "
                           "AND state IN ('pending', 'labelling')", (now(), host))
            db.execute("UPDATE jobs SET done = ? WHERE id = ?", (now(), job["id"]))
            return
        before = json.loads(job["first_json"] or "[]")
        if isinstance(before, dict):   # a job of the first version: the result of the first model
            before = [[1, before]]
        results = [(lv, result_from_json(r)) for lv, r in before] + [(level, res)]
        deeper, sample = go_deeper(res, job["uuid"] or host, level, job["sample"], self.ctx)
        if deeper:
            self.stats["deeper"] += 1
            db.execute("UPDATE jobs SET level = ?, sample = ?, first_json = ?, batch_id = NULL WHERE id = ?",
                       (level + 1, sample, json.dumps([[lv, result_to_json(r)] for lv, r in results]), job["id"]))
            return
        finish(db, row, sample, results, self.stats, self.ctx)
        db.execute("UPDATE jobs SET done = ? WHERE id = ?", (now(), job["id"]))

    def collect(self) -> None:
        """Read the ended batches of the batch layers."""
        for level, layer in enumerate(self.ctx.layers, 1):
            if not layer.uses_batch:
                continue
            ids = [r[0] for r in self.db.execute("SELECT DISTINCT batch_id FROM jobs WHERE done IS NULL AND "
                                                 "batch_id IS NOT NULL AND level = ?", (level,))]
            for batch_id in ids:
                try:
                    results = layer.verifier.llm.results(batch_id)
                except LLMUnavailable as e:
                    log.warning("batch %s: cannot read it now: %s", batch_id, e)
                    continue
                if results is None:
                    continue
                for custom_id, res in results.items():
                    if not custom_id.startswith("job-"):
                        continue
                    job = self.db.execute("SELECT * FROM jobs WHERE id = ? AND done IS NULL AND level = ?",
                                          (int(custom_id[4:]), level)).fetchone()
                    if job is not None:
                        self.apply(dict(job), level, res)
                # Jobs of an ended batch with no result: send them again.
                self.db.execute("UPDATE jobs SET batch_id = NULL WHERE batch_id = ? AND done IS NULL AND level = ?",
                                (batch_id, level))
                self.db.commit()

    def queue(self, since: str, limit: int) -> int:
        n = 0
        for row, sample in todo_pages(self.db, since, self.ctx.filter_sample, limit):
            ev = page_evidence(self.db, row)
            self.db.execute("INSERT INTO jobs (uuid, hostname, filter_reason, sample, level, evidence, first_json, "
                            "created) VALUES (?, ?, ?, ?, 1, ?, '[]', ?)",
                            (row["uuid"] or row["hostname"], row["hostname"], row.get("filter_reason") or "",
                             sample, ev.render(), now()))
            if sample != "filter_sample":
                self.db.execute("UPDATE sites SET state = 'labelling', updated_at = ? WHERE hostname = ?",
                                (now(), row["hostname"]))
            n += 1
        self.db.commit()
        return n

    def run_layer(self, level: int, layer: Layer) -> None:
        jobs = [dict(r) for r in self.db.execute(
            "SELECT * FROM jobs WHERE done IS NULL AND batch_id IS NULL AND level = ? ORDER BY id", (level,))]
        if not jobs:
            return
        if layer.uses_batch:
            reqs = [layer.verifier.request(j["evidence"], f"job-{j['id']}") for j in jobs]
            try:
                batch_id = layer.verifier.llm.submit(reqs)
            except LLMUnavailable as e:
                log.warning("cannot send the batch of layer %s now (%d requests): %s", layer.name, len(jobs), e)
                return
            self.db.executemany("UPDATE jobs SET batch_id = ? WHERE id = ?", [(batch_id, j["id"]) for j in jobs])
            self.db.commit()
            log.info("batch %s sent: %d requests of layer %s (%s)", batch_id, len(jobs), layer.name,
                     layer.verifier.model)
            self.stats["sent"] += len(jobs)
            return
        step = layer.workers * 2
        for start in range(0, len(jobs), step):
            if self.spent() >= self.budget:
                log.warning("daily LLM budget reached; %d requests of layer %s wait", len(jobs) - start, layer.name)
                break
            chunk = jobs[start:start + step]
            with ThreadPoolExecutor(max_workers=layer.workers) as pool:
                answers = list(pool.map(lambda j: layer.ask(j["evidence"], f"job-{j['id']}"), chunk))
            for job, res in zip(chunk, answers):
                self.apply(job, level, res)
            self.db.commit()

    def run(self, since: str, limit: int = 250) -> dict:
        """One cycle: read the ended batches, queue the new pages, then each layer in order."""
        self.collect()
        if self.spent() >= self.budget:
            log.warning("daily LLM budget reached (%.2f of %.2f USD); no new pages", self.spent(), self.budget)
        else:
            self.stats["queued"] = self.queue(since, limit)
        for level, layer in enumerate(self.ctx.layers, 1):
            self.run_layer(level, layer)
        self.stats["open"] = self.db.execute("SELECT COUNT(*) FROM jobs WHERE done IS NULL").fetchone()[0]
        log.info("llm: %s", {k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in self.stats.items() if k != "new_confirmed"})
        return self.stats
