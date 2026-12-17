"""The Trawler pipeline: one cycle, the live service and the backfill.

One cycle:
  1. discover   the source finds the candidates of the time window (stages/discover)
  2. S1 filter  free rules; the source gives the snapshot of each page once (stages/filter)
  3. S2 + S3    kit memory and classifier (stages/funnel), shadow or active
  4. LLM        the LLM layers, each with its own provider, direct or batch (stages/llm)
  5. retention  delete old saved pages; the training rows stay

The live service runs one cycle every `source.every_minutes`. The backfill runs the same
cycle on random past windows (trawler.backfill).
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import backfill, paths, sources, store
from .config import Config
from .llm.verifier import Verifier
from .pack import load as load_pack
from .snapshot import Candidate
from .stages.discover import live_window, store_all
from .stages.filter import Filter, run_filter
from .stages.funnel import Funnel, run_funnel
from .stages.llm import Layer, LLMContext, LLMStage
from .store import now, today_total

log = logging.getLogger("trawler")

STORE_FILE = "trawler.db"
LOCK_FILE = "trawler.lock"
LOCK_STALE_S = 45 * 60
MAX_WINDOWS_PER_CYCLE = 25
BACKLOG = 40            # the backfill searches more windows only while fewer pages wait


# --- Lock: one cycle at a time for each data folder ---

def lock_owner_alive(lock: Path) -> bool:
    """True if the process in the lock file runs. Without /proc (Windows), a recent lock counts as alive."""
    try:
        pid = int(lock.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    if pid == os.getpid():
        return False   # a lock from before a reboot, with the same process id
    proc = Path("/proc")
    if proc.is_dir():
        return (proc / str(pid)).exists()
    return time.time() - lock.stat().st_mtime < LOCK_STALE_S


def take_lock(lock: Path) -> bool:
    """A running owner always keeps the lock (a slow cycle must not run twice); the lock of a
    process that does not run (a crash, a power loss) is released."""
    if lock.exists() and lock_owner_alive(lock):
        age = (time.time() - lock.stat().st_mtime) / 60
        if age * 60 > LOCK_STALE_S:
            log.warning("the cycle of process %s runs for %.0f minutes", lock.read_text().strip(), age)
        return False
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return True


class Pipeline:
    def __init__(self, cfg: Config, db: sqlite3.Connection | None = None, source=None, ctx: LLMContext | None = None):
        self.cfg = cfg
        paths.set_data(cfg.data_dir)
        self.pack = load_pack(cfg.pack)
        self.db = db or store.connect(paths.data(STORE_FILE))
        self.source = source or sources.get(cfg.source.type, key=cfg.key("source"), **cfg.source.options)
        self.ctx = ctx or self._llm_context()
        self.ctx.on_labelled = self.on_labelled
        self.filter = Filter(self.pack)

    def _llm_context(self) -> LLMContext:
        """One Layer for each configured LLM layer: its provider gets only its own settings."""
        layers = []
        for lc in self.cfg.llm.layers:
            opts = dict(lc.options)
            key = self.cfg.key(lc)
            if key:
                opts["api_key"] = key
            if lc.provider != "anthropic":
                opts["api_key_env"] = lc.api_key_env   # "" = no key (a local server)
            effort = opts.pop("effort", "medium")
            v = Verifier(self.pack, model=lc.model, effort=effort, provider=lc.provider, **opts)
            layers.append(Layer(name=lc.name, verifier=v, batch=lc.batch, workers=lc.workers, sample=lc.sample))
        llm = self.cfg.llm
        return LLMContext(layers=layers, pass_on=tuple(llm.pass_on), stop_on_sure_casino=llm.stop_on_sure_casino,
                          casino_sample=llm.casino_sample, filter_sample=llm.filter_sample)

    # --- Steps ---

    def snapshot_of(self, row: dict):
        c = Candidate(source=self.source.name, ref=row.get("uuid") or "", hostname=row["hostname"])
        return self.source.snapshot(c) if c.ref else None

    def on_labelled(self, db: sqlite3.Connection, row: dict, state: str) -> None:
        """After a label: save the screenshot, and apply store.snapshots (all, scams, none)."""
        uuid = row.get("uuid") or ""
        keep = self.cfg.store.snapshots == "all" or (self.cfg.store.snapshots == "scams" and state == "scam")
        if not keep:
            db.execute("UPDATE snapshots SET dom_gz = NULL, result_gz = NULL, snapshot_gz = NULL WHERE uuid = ?", (uuid,))
            return
        if self.cfg.llm.screenshots and uuid:
            have = db.execute("SELECT screenshot FROM snapshots WHERE uuid = ?", (uuid,)).fetchone()
            if have is not None and not have[0]:
                png = self.source.screenshot(Candidate(source=self.source.name, ref=uuid, hostname=row["hostname"]))
                if png:
                    shots = paths.data("shots")
                    shots.mkdir(parents=True, exist_ok=True)
                    (shots / f"{uuid}.png").write_bytes(png)
                    db.execute("UPDATE snapshots SET screenshot = ? WHERE uuid = ?",
                               (str((shots / f"{uuid}.png").relative_to(paths.DATA.parent)).replace("\\", "/"), uuid))

    def budget(self) -> int:
        return max(0, self.cfg.source.searches_per_day - int(today_total(self.db, "searches")))

    def after_discovery(self) -> dict:
        """S1, S2 + S3, and the LLM: the steps after the discovery."""
        cfg, db = self.cfg, self.db
        out = {"filter": run_filter(db, self.pack, self.snapshot_of, cfg.filter.old_days, cfg.filter.use_tranco,
                                    cfg.llm.filter_sample)}
        # Always: the funnel also makes the training row of each page, when S2 and S3 are off.
        out["funnel"] = run_funnel(db, Funnel(db, self.pack, cfg, self.filter))
        since = (datetime.now(timezone.utc) - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        out["label"] = LLMStage(db, self.ctx, cfg.llm.daily_budget_usd).run(since)
        return out

    def _start_run(self) -> int:
        rid = self.db.execute("INSERT INTO runs (started) VALUES (?)", (now(),)).lastrowid
        self.db.commit()
        return rid

    def _end_run(self, rid: int, searches: int, found: int, new: int, out: dict, note: str = "") -> None:
        lab = out.get("label") or {}
        self.db.execute("UPDATE runs SET finished = ?, searches = ?, found = ?, new_sites = ?, verified = ?, "
                        "cost_usd = ?, note = ? WHERE id = ?",
                        (now(), searches, found, new, lab.get("labelled", 0), lab.get("cost_usd", 0.0), note, rid))
        self.db.commit()

    def cycle(self) -> dict:
        """One live cycle: the time window since the last cycle."""
        rid = self._start_run()
        since, until = live_window(self.db)
        d = self.source.discover(self.pack, since, until, self.budget())
        new = store_all(self.db, d.candidates)
        log.info("discover %s to %s: %d results, %d new hostnames, %d searches%s", since, until,
                 len(d.candidates), new, d.searches, "" if d.complete else f" (stopped: {d.note})")
        out = self.after_discovery()
        self._end_run(rid, d.searches, len(d.candidates), new, out)
        prune(self.db, self.cfg.store.keep_raw_days)
        return out

    def backfill_cycle(self, days: int, minutes: int, count: int, seed: int, target: int,
                       history_days: int = 89, start: str | None = None, end: str | None = None) -> dict:
        """One backfill cycle: search the next windows of the plan, then the same steps."""
        rid = self._start_run()
        backfill.ensure_windows(self.db, days, minutes, count, seed, history_days, start, end)
        searches = found = new = windows = 0
        for w in backfill.open_windows(self.db, history_days):
            if windows >= MAX_WINDOWS_PER_CYCLE or backfill.waiting(self.db) >= BACKLOG:
                break
            if backfill.labelled(self.db) + backfill.waiting(self.db) >= target:
                break
            budget = self.budget() - searches
            if budget <= 0:
                log.warning("daily search limit reached")
                break
            d = self.source.discover(self.pack, w["start_at"], w["end_at"], budget)
            n = store_all(self.db, d.candidates)
            backfill.close_window(self.db, w["id"], d.searches, len(d.candidates), n, d.complete)
            searches, found, new, windows = searches + d.searches, found + len(d.candidates), new + n, windows + 1
            run_filter(self.db, self.pack, self.snapshot_of, self.cfg.filter.old_days, self.cfg.filter.use_tranco,
                       self.cfg.llm.filter_sample)
        left = self.db.execute("SELECT COUNT(*) FROM windows WHERE done IS NULL").fetchone()[0]
        log.info("backfill: %d windows searched (%d left), %d results, %d new sites, %d searches",
                 windows, left, found, new, searches)
        out = self.after_discovery()
        self._end_run(rid, searches, found, new, out, note="backfill")
        return out


def prune(db: sqlite3.Connection, keep_days: int) -> int:
    """Delete the saved pages and screenshots older than keep_days. The evidence of scams and of
    pages with a human verdict stays. The training rows (table rows) always stay."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    keep = ("SELECT uuid FROM labels WHERE human_verdict IS NOT NULL OR category IN "
            "('phishing', 'lookalike', 'gambling', 'other_scam')")
    old = db.execute(f"SELECT uuid, screenshot FROM snapshots WHERE saved_at < ? AND uuid NOT IN ({keep}) "
                     "AND (dom_gz IS NOT NULL OR result_gz IS NOT NULL OR snapshot_gz IS NOT NULL OR screenshot != '')",
                     (cutoff,)).fetchall()
    for uuid, shot in old:
        if shot:
            p = paths.DATA.parent / shot
            if p.is_file() and paths.DATA in p.resolve().parents:
                p.unlink()
        db.execute("UPDATE snapshots SET dom_gz = NULL, result_gz = NULL, snapshot_gz = NULL, screenshot = '' "
                   "WHERE uuid = ?", (uuid,))
    # The page cache of the urlscan.io adapter
    cache = paths.data("urlscan_dom")
    if cache.is_dir():
        limit = time.time() - keep_days * 86400
        for f in cache.iterdir():
            if f.is_file() and f.stat().st_mtime < limit:
                f.unlink()
    db.commit()
    if old:
        log.info("retention: deleted the saved evidence of %d pages older than %d days", len(old), keep_days)
    return len(old)


def run(cfg: Config, once: bool = False, backfill_args: dict | None = None, config_path=None) -> None:
    """The service: one cycle every source.every_minutes (or once). With config_path, the config
    and the settings of the web app are read again at the start of each cycle."""
    from . import settings
    while True:
        start = time.monotonic()
        if config_path is not None:
            try:
                cfg = settings.effective(config_path)
            except Exception as e:   # a broken file: keep the last good config
                log.error("config not read again, the last good config is used: %s", e)
        lock = paths.data(LOCK_FILE)
        if settings.paused():
            log.info("paused (web app settings); no cycle")
        elif take_lock(lock):
            try:
                p = Pipeline(cfg)
                if backfill_args:
                    p.backfill_cycle(**backfill_args)
                else:
                    p.cycle()
                from .training import maintain
                done = maintain(cfg, p.db)
                if done:
                    log.info("training: %s", done)
                p.db.close()
            except Exception:
                log.exception("cycle failed")
            finally:
                lock.unlink(missing_ok=True)
        else:
            log.warning("another cycle runs; this cycle is skipped")
        if once:
            return
        time.sleep(max(60, cfg.source.every_minutes * 60 - (time.monotonic() - start)))
