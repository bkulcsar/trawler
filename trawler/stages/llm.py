"""The LLM layers: they read only the pages that the hybrid referred (state llm_wait).

Layer 1 reads each referred page (and the optional filter sample). After a verdict:
  - a verdict in pass_on (harmful, unsure)    -> the next layer reads the page
  - a casino verdict with high confidence      -> stops (stop_on_sure_casino), except a sample
  - another verdict                            -> stops, except the sample of the next layer
  - the last layer                             -> stops
The final label is the verdict of the deepest layer that gave a verdict.

Cost and safety:
  - A page in an open job is in state llm_running: it is never queued two times. A page that has a
    label already is finished from that label (no second request).
  - The daily and the monthly budget are checked before each group of requests.
  - An API or connection error: the page goes back to llm_wait and its attempt count goes up.
    After llm.max_attempts failed requests it waits for a person ("retry" in the web app).
  - A credit or authentication error stops all requests for llm.credit_pause_minutes. The pages
    wait; nothing is lost.
  - A batch layer sends its requests as one batch and reads the answers in a later cycle.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
from typing import Callable
from urllib.parse import urlsplit

from .. import evidence as evidence_mod
from .. import store
from ..llm import LLMRequest, LLMUnavailable
from ..llm.verdict import PRICES, Result, SCHEMA, Verdict, price
from ..store import FINAL_CLASS, event, finish_site, now

log = logging.getLogger("trawler")

BLOCKING = re.compile(r"credit balance|billing|api 40[13]\b|authentication|permission|no .*api key", re.IGNORECASE)
SCHEMA_BYTES = len(json.dumps(SCHEMA).encode("utf-8"))


def sampled(uuid: str, rate: float, salt: str) -> bool:
    """A fixed random choice for each scan: the same uuid gives the same answer."""
    if rate <= 0:
        return False
    h = int(hashlib.sha256(f"{salt}:{uuid}".encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def retry(res: Result) -> bool:
    """An API or connection error: try again in a later cycle."""
    return bool(res.error) and res.error not in ("refusal", "max_tokens") and not res.error.startswith("bad ")


def blocking(error: str) -> bool:
    """No credit, a wrong key, no permission: every request fails until a person acts."""
    return bool(error) and bool(BLOCKING.search(error))


def result_to_json(res: Result) -> dict:
    return {"verdict": res.verdict.model_dump() if res.verdict else None, "error": res.error,
            "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
            "cache_read_tokens": res.cache_read_tokens, "cache_write_tokens": res.cache_write_tokens}


def result_from_json(d: dict) -> Result:
    d = dict(d)
    v = d.pop("verdict")
    return Result(Verdict.model_validate(v) if v else None, **d)


def final_class_of(res: Result) -> str:
    if res.verdict is None:
        return "unsure"
    return FINAL_CLASS.get(res.category, "unsure")


def _no_action(db: sqlite3.Connection, row: dict, final_class: str) -> None:
    pass


@dataclass
class Layer:
    name: str
    verifier: object            # trawler.llm.verifier.Verifier: .model, .request(text, id), .llm
    batch: bool = False
    workers: int = 2
    sample: float = 0.0

    @property
    def uses_batch(self) -> bool:
        return self.batch and bool(getattr(self.verifier.llm, "supports_batch", False))

    @property
    def price(self) -> float:
        return getattr(self.verifier.llm, "batch_price", 1.0) if self.uses_batch else 1.0

    @property
    def provider(self) -> str:
        return getattr(self.verifier.llm, "name", "")

    @property
    def requires_prices(self) -> bool:
        if self.provider != "openai-compatible":
            return self.provider == "anthropic"
        host = urlsplit(self.verifier.llm.base_url).hostname or ""
        try:
            address = ip_address(host)
        except ValueError:
            return "." in host.rstrip(".") and not host.rstrip(".").endswith((".local", ".lan"))
        return not (address.is_loopback or address.is_private or address.is_link_local)

    def estimate(self, req: LLMRequest) -> float:
        # Budget for a cold cache and the full output cap. Text byte counts and
        # framing overhead give a conservative estimate without a provider call.
        p_in, p_out, p_read, p_write = price(self.verifier.model)
        input_tokens = len(req.system.encode("utf-8")) + len(req.text.encode("utf-8")) + SCHEMA_BYTES + 128
        llm = self.verifier.llm
        extra = getattr(llm, "extra", {})
        output_tokens = extra.get("max_completion_tokens", extra.get("max_tokens", getattr(llm, "max_tokens", 4000)))
        return (input_tokens * max(p_in, p_read, p_write) + output_tokens * p_out) * self.price / 1_000_000

    def ask(self, request: LLMRequest) -> Result:
        try:
            return self.verifier.llm.verify(request)
        except LLMUnavailable as e:
            return Result(None, error=f"api unavailable: {e}")
        except Exception as e:   # a provider bug or a network error must not stop the cycle
            return Result(None, error=f"api error: {type(e).__name__}: {e}"[:300])


@dataclass
class LLMContext:
    layers: list[Layer]
    pass_on: tuple[str, ...] = ("harmful", "unsure")
    stop_on_sure_casino: bool = True
    casino_sample: float = 0.0
    filter_sample: float = 0.0
    max_attempts: int = 5
    credit_pause_minutes: int = 60
    # Called after each final label: save the screenshot, apply the evidence retention.
    on_labelled: Callable[[sqlite3.Connection, dict, str], None] = field(default=_no_action)


def go_deeper(res: Result, key: str, level: int, sample: str, ctx: LLMContext) -> tuple[bool, str]:
    """After the verdict of layer `level` (1-based): does layer level + 1 read the page?"""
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
    if not sample and sampled(key, nxt.sample, f"sample:{nxt.name}"):
        return True, f"sample_{nxt.name}"
    if res.category == "unsure" and "unsure" in ctx.pass_on:
        return True, sample
    return False, sample


def new_stats() -> dict:
    return {"labelled": 0, "scam": 0, "gambling": 0, "legit": 0, "unsure": 0, "retry": 0, "deeper": 0,
            "reused": 0, "cost_usd": 0.0, "queued": 0, "sent": 0, "open": 0, "blocked": ""}


def spent_since(db: sqlite3.Connection, since: str) -> float:
    return float(db.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM verdicts WHERE at >= ?", (since,)).fetchone()[0])


def day_start() -> str:
    return now()[:10]


def month_start() -> str:
    return now()[:7] + "-01"


def _store_verdict(db: sqlite3.Connection, job: dict, level: int, layer: Layer, res: Result) -> float:
    v = res.verdict
    cost = res.cost(layer.verifier.model) * layer.price
    db.execute(
        "INSERT INTO verdicts (hostname, uuid, level, layer, provider, model, category, confidence, brand, asks_for, "
        "reasons, error, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost_usd, seconds, at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (job["hostname"], job["uuid"], level, layer.name, layer.provider, layer.verifier.model, res.category,
         v.confidence if v else "", v.brand if v else "", json.dumps(v.asks_for) if v else "",
         json.dumps(v.reasons, ensure_ascii=False) if v else "", res.error, res.input_tokens, res.output_tokens,
         res.cache_read_tokens, res.cache_write_tokens, cost, res.seconds, now()))
    return cost


def finish(db: sqlite3.Connection, row: dict, sample: str, results: list[tuple[int, Result]],
           stats: dict, ctx: LLMContext) -> None:
    """Store the label (the deepest verdict) and the final verdict of one page."""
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
    fc = final_class_of(res)
    if sample != "filter_sample":
        finish_site(db, host, fc, "llm", res.category, v.brand if v else "", v.confidence if v else "")
        stats[fc] += 1
        event(db, host, row.get("uuid"), "final", "ok",
              f"LLM {layer.name} ({layer.verifier.model}): {res.category}"
              + (f", {v.confidence} confidence" if v else "") + (f" [{sample}]" if sample else ""))
    else:
        event(db, host, row.get("uuid"), "llm", "info", f"filter sample label: {res.category}")
    ctx.on_labelled(db, row, fc)
    stats["labelled"] += 1


def todo_pages(db: sqlite3.Connection, since: str, filter_rate: float, max_attempts: int,
               limit: int) -> list[tuple[dict, str]]:
    """The referred pages (an audit page has its sample name), and the filter sample of the pages
    filtered at or after `since`."""
    waiting = [dict(r) for r in db.execute(
        "SELECT s.*, c.audit AS audit FROM sites s LEFT JOIN classifications c ON c.uuid = s.uuid "
        "WHERE s.state = 'llm_wait' AND COALESCE(s.llm_attempts, 0) < ? ORDER BY s.first_scan LIMIT ?",
        (max_attempts, limit))]
    filtered = []
    if filter_rate > 0:
        filtered = [dict(r) for r in db.execute(
            "SELECT * FROM sites WHERE state = 'filtered' AND filter_reason = 'old_no_risk' AND updated_at >= ? "
            "AND COALESCE(uuid, hostname) NOT IN (SELECT uuid FROM labels) "
            "AND COALESCE(uuid, hostname) NOT IN (SELECT uuid FROM jobs WHERE done IS NULL)", (since,))]
    return [(r, "audit_local" if r.get("audit") else "") for r in waiting] + \
        [(r, "filter_sample") for r in filtered if sampled(r["uuid"] or r["hostname"], filter_rate, "filter")]


def page_evidence(db: sqlite3.Connection, row: dict):
    snap = store.load_snapshot(db, row.get("uuid") or "")
    return evidence_mod.build(row, row.get("registered_domain") or row["hostname"], bool(row.get("shared_host")),
                              snap.html if snap else None)


class Blocked(Exception):
    pass


class LLMStage:
    def __init__(self, db: sqlite3.Connection, ctx: LLMContext, daily_usd: float, monthly_usd: float) -> None:
        self.db, self.ctx, self.daily, self.monthly = db, ctx, daily_usd, monthly_usd
        self.stats = new_stats()
        self.budget_warning = ""
        self.missing_results = 0

    def committed(self) -> tuple[float, float]:
        """Recorded spend plus outstanding batch commitments for both periods."""
        reserved = self.db.execute("SELECT COALESCE(SUM(reserved_usd), 0) FROM jobs "
                                   "WHERE done IS NULL AND batch_id IS NOT NULL").fetchone()[0]
        for job in self.db.execute("SELECT id, level, evidence FROM jobs "
                                   "WHERE done IS NULL AND batch_id IS NOT NULL AND reserved_usd IS NULL"):
            if 1 <= job["level"] <= len(self.ctx.layers):
                # A batch submitted by an older version has no recorded estimate.
                layer = self.ctx.layers[job["level"] - 1]
                reserved += layer.estimate(layer.verifier.request(job["evidence"], f"job-{job['id']}"))
        return spent_since(self.db, day_start()) + reserved, spent_since(self.db, month_start()) + reserved

    def budget(self, day: float, month: float, requested: float = 0.0) -> str:
        if day >= self.daily or day + requested > self.daily:
            return f"daily LLM budget reached ({day:.2f} of {self.daily:.2f} USD)"
        if month >= self.monthly or month + requested > self.monthly:
            return f"monthly LLM budget reached ({month:.2f} of {self.monthly:.2f} USD)"
        return ""

    def block(self, error: str) -> None:
        until = (datetime.now(timezone.utc) + timedelta(minutes=self.ctx.credit_pause_minutes)).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        store.set_health(self.db, "llm", "error", f"requests stopped until {until}: {error}", until=until)
        self.stats["blocked"] = error
        log.error("LLM requests stopped until %s: %s", until, error)

    def apply(self, job: dict, level: int, res: Result) -> bool:
        """The verdict of layer `level` for one job: go deeper, or finish the page.
        Return True if the error blocks all requests (no credit, a wrong key)."""
        db, layer = self.db, self.ctx.layers[level - 1]
        host = job["hostname"]
        self.stats["cost_usd"] += _store_verdict(db, job, level, layer, res)
        row = {"uuid": job["uuid"], "hostname": host, "filter_reason": job["filter_reason"]}
        if retry(res):
            self.stats["retry"] += 1
            log.warning("LLM error on %s (layer %s): %s", host, layer.name, res.error)
            if job["sample"] != "filter_sample":
                db.execute("UPDATE sites SET state = 'llm_wait', llm_attempts = COALESCE(llm_attempts, 0) + 1, "
                           "error = ?, updated_at = ? WHERE hostname = ? AND state IN ('llm_wait', 'llm_running')",
                           (f"LLM {layer.name}: {res.error}"[:300], now(), host))
            event(db, host, job["uuid"], "llm", "error", f"{layer.name}: {res.error}")
            db.execute("UPDATE jobs SET done = ? WHERE id = ?", (now(), job["id"]))
            return blocking(res.error)
        before = json.loads(job["first_json"] or "[]")
        if isinstance(before, dict):   # a job of the first version: the result of the first model
            before = [[1, before]]
        results = [(lv, result_from_json(r)) for lv, r in before] + [(level, res)]
        event(db, host, job["uuid"], "llm", "ok", f"{layer.name} ({layer.verifier.model}): {res.category}"
              + (f", {res.verdict.confidence}" if res.verdict else f" ({res.error})"))
        deeper, sample = go_deeper(res, job["uuid"] or host, level, job["sample"], self.ctx)
        if deeper:
            self.stats["deeper"] += 1
            db.execute("UPDATE jobs SET level = ?, sample = ?, first_json = ?, batch_id = NULL, reserved_usd = NULL "
                       "WHERE id = ?",
                       (level + 1, sample, json.dumps([[lv, result_to_json(r)] for lv, r in results]), job["id"]))
            return False
        finish(db, row, sample, results, self.stats, self.ctx)
        db.execute("UPDATE jobs SET done = ? WHERE id = ?", (now(), job["id"]))
        return False

    def collect(self) -> None:
        """Read the ended batches of the batch layers."""
        stop = ""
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
                    if blocking(str(e)):
                        stop = str(e)
                    continue
                if results is None:
                    continue
                for custom_id, res in results.items():
                    if not custom_id.startswith("job-") or not custom_id[4:].isdigit():
                        continue
                    job = self.db.execute(
                        "SELECT * FROM jobs WHERE id = ? AND done IS NULL AND level = ? AND batch_id = ?",
                        (int(custom_id[4:]), level, batch_id)).fetchone()
                    if job is not None and self.apply(dict(job), level, res):
                        stop = res.error
                missing = self.db.execute("SELECT COUNT(*) FROM jobs WHERE batch_id = ? AND done IS NULL AND level = ?",
                                          (batch_id, level)).fetchone()[0]
                if missing:
                    self.missing_results += missing
                    log.warning("batch %s: %d results missing; requests remain reserved", batch_id, missing)
                self.db.commit()
        if stop:
            raise Blocked(stop)

    def reuse_label(self, row: dict) -> bool:
        """A page with a label already (an earlier cycle stopped after the answer): no new request."""
        lab = self.db.execute("SELECT category, confidence, brand FROM labels WHERE uuid = ?",
                              (row["uuid"] or row["hostname"],)).fetchone()
        if lab is None:
            return False
        finish_site(self.db, row["hostname"], FINAL_CLASS.get(lab[0], "unsure"), "llm", lab[0], lab[2], lab[1])
        event(self.db, row["hostname"], row["uuid"], "final", "ok", f"existing LLM label reused: {lab[0]}")
        self.stats["reused"] += 1
        return True

    def queue(self, since: str, limit: int) -> int:
        n = 0
        for row, sample in todo_pages(self.db, since, self.ctx.filter_sample, self.ctx.max_attempts, limit):
            key = row["uuid"] or row["hostname"]
            if sample != "filter_sample" and self.reuse_label(row):
                continue
            if self.db.execute("SELECT 1 FROM jobs WHERE uuid = ? AND done IS NULL", (key,)).fetchone():
                continue
            prior = self.db.execute(
                "SELECT level, evidence, sample, first_json FROM jobs "
                "WHERE uuid = ? AND done IS NOT NULL AND level > 1 ORDER BY id DESC LIMIT 1", (key,)
            ).fetchone()
            if prior is not None and prior["level"] <= len(self.ctx.layers):
                level, evidence, sample, first_json = prior
            else:
                level, evidence, first_json = 1, page_evidence(self.db, row).render(), "[]"
            self.db.execute("INSERT INTO jobs (uuid, hostname, filter_reason, sample, level, evidence, first_json, "
                            "created) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (key, row["hostname"], row.get("filter_reason") or "", sample, level, evidence,
                             first_json, now()))
            if sample != "filter_sample":
                self.db.execute("UPDATE sites SET state = 'llm_running', updated_at = ? WHERE hostname = ?",
                                (now(), row["hostname"]))
            n += 1
        self.db.commit()
        return n

    def run_layer(self, level: int, layer: Layer) -> None:
        jobs = [dict(r) for r in self.db.execute(
            "SELECT * FROM jobs WHERE done IS NULL AND batch_id IS NULL AND level = ? ORDER BY id", (level,))]
        if jobs and layer.requires_prices and not any(PRICES.get(layer.verifier.model, ())):
            self.budget_warning = f"no price for model {layer.verifier.model}; configure llm.prices before dispatch"
            log.warning("%s", self.budget_warning)
            return
        step = len(jobs) if layer.uses_batch else layer.workers * 2
        start = 0
        while start < len(jobs):
            chunk, requests, costs = [], [], []
            total = 0.0
            day, month = self.committed()
            for job in jobs[start:start + step]:
                req = layer.verifier.request(job["evidence"], f"job-{job['id']}")
                cost = layer.estimate(req)
                why = self.budget(day, month, total + cost)
                if why:
                    if not chunk or layer.uses_batch:
                        self.budget_warning = why
                        log.warning("%s; %d requests of layer %s wait", why, len(jobs) - start - len(chunk), layer.name)
                    break
                chunk.append(job)
                requests.append(req)
                costs.append(cost)
                total += cost
            if not chunk:
                break
            if layer.uses_batch:
                self.submit_batch(layer, chunk, requests, costs)
                break
            with ThreadPoolExecutor(max_workers=layer.workers) as pool:
                answers = list(pool.map(layer.ask, requests))
            self.stats["sent"] += len(chunk)
            # Store every answer of the group first (they are paid), then stop if one error blocks.
            stop = [res.error for job, res in zip(chunk, answers) if self.apply(job, level, res)]
            self.db.commit()
            if stop:
                raise Blocked(stop[0])
            start += len(chunk)

    def submit_batch(self, layer: Layer, jobs: list[dict], requests: list[LLMRequest], costs: list[float]) -> None:
        try:
            batch_id = layer.verifier.llm.submit(requests)
        except LLMUnavailable as e:
            log.warning("cannot send the batch of layer %s now (%d requests): %s", layer.name, len(jobs), e)
            if blocking(str(e)):
                raise Blocked(str(e)) from e
            return
        self.db.executemany("UPDATE jobs SET batch_id = ?, reserved_usd = ? WHERE id = ?",
                            [(batch_id, cost, job["id"]) for job, cost in zip(jobs, costs)])
        self.db.commit()
        log.info("batch %s sent: %d requests of layer %s (%s)", batch_id, len(jobs), layer.name,
                 layer.verifier.model)
        self.stats["sent"] += len(jobs)

    def run(self, since: str, limit: int = 100) -> dict:
        """One cycle: read the ended batches, queue the new pages, then each layer in order."""
        try:
            self.collect()
            self.budget_warning = self.budget(*self.committed())
            if self.budget_warning:
                log.warning("%s; no new pages for the LLM", self.budget_warning)
            else:
                self.stats["queued"] = self.queue(since, limit)
            for level, layer in enumerate(self.ctx.layers, 1):
                self.run_layer(level, layer)
            why = self.budget_warning or self.budget(*self.committed())
            if self.missing_results:
                missing = f"{self.missing_results} batch results missing. Requests remain reserved."
                why = f"{why}. {missing}" if why else missing
            if why:
                store.set_health(self.db, "llm", "degraded", why)
            else:
                store.set_health(self.db, "llm", "ok", f"{self.stats['labelled']} labels in the last cycle")
        except Blocked as e:
            # The open jobs stay: they continue after the pause, and no answer is asked again.
            self.block(str(e))
        self.stats["open"] = self.db.execute("SELECT COUNT(*) FROM jobs WHERE done IS NULL").fetchone()[0]
        log.info("llm: %s", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.stats.items()})
        return self.stats
