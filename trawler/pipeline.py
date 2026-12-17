"""The Trawler pipeline: one cycle, the worker of the service, and the backfill.

One cycle:
  1. discover    the source finds the candidates of the time window (stages/discover)
  2. S1 filter   free rules; the source gives the snapshot of each page one time (stages/filter)
  3. S2 + hybrid kit memory, then S3-B4k + BERT C with the frozen routing (stages/classify)
  4. LLM         only the referred pages; daily and monthly limits (stages/llm)
  5. screenshots of the harmful and the LLM-read pages
  6. campaigns   groups of related harmful sites (campaigns.py)
  7. retention   old saved pages, screenshots and events

Each step reads its input from the store, so a cycle that stops (a reboot, an error) loses at most
the page in progress. The worker keeps one loaded hybrid model for all cycles.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import backfill, campaigns, paths, sources, store
from .config import Config
from .llm.verifier import Verifier
from .pack import load as load_pack
from .snapshot import Candidate
from .stages import discover as discover_mod
from .stages.classify import Classifier, run_classify
from .stages.discover import live_window, store_all
from .stages.filter import Filter, run_filter
from .stages.llm import Layer, LLMContext, LLMStage
from .store import now, set_health

log = logging.getLogger("trawler")

STORE_FILE = "trawler.db"
LOCK_FILE = "trawler.lock"
LOCK_STALE_S = 45 * 60
MAX_WINDOWS_PER_CYCLE = 25
BACKLOG = 40            # the backfill searches more windows only while fewer pages wait
SCREENSHOTS_PER_CYCLE = 60


# --- Lock: one cycle at a time for each data folder (the service and a command line run) ---

def lock_owner_alive(lock: Path) -> bool:
    """True if the process in the lock file runs. Without /proc (Windows), a recent lock counts as alive."""
    try:
        pid = int(lock.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    if pid == os.getpid():
        return False   # a lock of this process (an earlier cycle that stopped), or from before a reboot
    proc = Path("/proc")
    if proc.is_dir():
        return (proc / str(pid)).exists()
    return time.time() - lock.stat().st_mtime < LOCK_STALE_S


def take_lock(lock: Path) -> bool:
    if lock.exists() and lock_owner_alive(lock):
        return False
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return True


def store_path(cfg: Config | None = None) -> Path:
    if cfg is not None:
        paths.set_data(cfg.data_dir)
    return paths.data(STORE_FILE)


def apply_prices(cfg: Config) -> None:
    from .llm.verdict import PRICES
    for model, p in cfg.llm.prices.items():
        PRICES[model] = tuple(float(x) for x in p)


def llm_context(cfg: Config, pack) -> LLMContext:
    """One Layer for each configured LLM layer. Raise if a provider cannot start (no key, bad file)."""
    layers = []
    for lc in cfg.llm.layers:
        opts = dict(lc.options)
        key = cfg.key(lc)
        if key:
            opts["api_key"] = key
        if lc.provider != "anthropic":
            opts["api_key_env"] = lc.api_key_env
        effort = opts.pop("effort", "medium")
        v = Verifier(pack, model=lc.model, effort=effort, provider=lc.provider, **opts)
        layers.append(Layer(name=lc.name, verifier=v, batch=lc.batch, workers=lc.workers, sample=lc.sample))
    llm = cfg.llm
    return LLMContext(layers=layers, pass_on=tuple(llm.pass_on), stop_on_sure_casino=llm.stop_on_sure_casino,
                      casino_sample=llm.casino_sample, filter_sample=cfg.filter.llm_sample,
                      max_attempts=llm.max_attempts, credit_pause_minutes=llm.credit_pause_minutes)


class Pipeline:
    """One cycle over the store. `hybrid` is the loaded model of the worker (or None with an error)."""

    def __init__(self, cfg: Config, db: sqlite3.Connection | None = None, source=None, ctx: LLMContext | None = None,
                 hybrid=None, hybrid_error: str = "") -> None:
        self.cfg = cfg
        paths.set_data(cfg.data_dir)
        discover_mod.HOLDOUT_START = cfg.research.holdout_start
        apply_prices(cfg)
        self.pack = load_pack(cfg.pack)
        self.db = db or store.connect(paths.data(STORE_FILE))
        self.source, self.source_error = source, ""
        if self.source is None:
            try:
                self.source = sources.get(cfg.source.type, key=cfg.key("source"), **cfg.source.options)
            except Exception as e:
                self.source_error = str(e)
                set_health(self.db, "collector", "error", f"the source does not start: {e}")
        self.ctx, self.llm_error = ctx, ""
        if self.ctx is None and cfg.llm.enabled:
            try:
                self.ctx = llm_context(cfg, self.pack)
            except Exception as e:
                self.llm_error = str(e)
                set_health(self.db, "llm", "error", f"the LLM provider does not start: {e}")
        if self.ctx is not None:
            self.ctx.on_labelled = self.on_labelled
        self.filter = Filter(self.pack)
        self.hybrid, self.hybrid_error = hybrid, hybrid_error

    # --- Evidence ---

    def snapshot_of(self, row: dict):
        """The snapshot of a scan: from the store if it is there (a restart, an import), else from the source."""
        uuid = row.get("uuid") or ""
        if not uuid:
            return None
        snap = store.load_snapshot(self.db, uuid)
        if snap is not None or self.source is None:
            return snap
        return self.source.snapshot(Candidate(source=self.source.name, ref=uuid, hostname=row["hostname"]))

    def on_labelled(self, db: sqlite3.Connection, row: dict, final_class: str) -> None:
        pass   # screenshots: fetch_screenshots() after the LLM step

    def fetch_screenshots(self, limit: int = SCREENSHOTS_PER_CYCLE) -> int:
        """The screenshot of each harmful page and of each page that the LLM read (one download each)."""
        if self.source is None or not self.cfg.llm.screenshots or not hasattr(self.source, "screenshot"):
            return 0
        rows = self.db.execute(
            "SELECT s.hostname, s.uuid FROM sites s JOIN snapshots n ON n.uuid = s.uuid "
            "WHERE s.state = 'done' AND (s.final_class IN ('scam', 'gambling') OR s.final_source = 'llm') "
            "AND COALESCE(n.screenshot, '') = '' AND COALESCE(s.screenshot, '') != 'none' "
            "ORDER BY s.verified_at DESC LIMIT ?", (limit,)).fetchall()
        got = 0
        shots = paths.data("shots")
        for host, uuid in rows:
            try:
                png = self.source.screenshot(Candidate(source=self.source.name, ref=uuid, hostname=host))
            except Exception as e:
                log.warning("screenshot of %s: %s", host, e)
                png = None
            if not png:
                self.db.execute("UPDATE sites SET screenshot = 'none' WHERE hostname = ?", (host,))
                continue
            shots.mkdir(parents=True, exist_ok=True)
            (shots / f"{uuid}.png").write_bytes(png)
            self.db.execute("UPDATE snapshots SET screenshot = ? WHERE uuid = ?", (f"shots/{uuid}.png", uuid))
            got += 1
        self.db.commit()
        return got

    def budget(self) -> int:
        return max(0, self.cfg.source.searches_per_day - int(store.today_total(self.db, "searches")))

    # --- Steps ---

    def after_discovery(self) -> dict:
        cfg, db = self.cfg, self.db
        out = {}
        try:
            out["filter"] = run_filter(db, self.pack, self.snapshot_of, cfg.filter.old_days, cfg.filter.use_tranco,
                                       cfg.filter.llm_sample)
            missing = out["filter"]["no_evidence"]
            set_health(db, "filter", "degraded" if missing else "ok",
                       f"{sum(out['filter'].values())} pages in the last cycle, {missing} without readable evidence")
        except Exception as e:
            log.exception("filter failed")
            set_health(db, "filter", "error", str(e))
        clf = Classifier(db, cfg, self.filter, self.hybrid, self.hybrid_error)
        out["classify"] = run_classify(db, clf, cfg.hybrid.pages_per_cycle)
        if self.hybrid is None:
            set_health(db, "classifier", "error", f"the hybrid model is not loaded: {self.hybrid_error}")
        else:
            c = out["classify"]
            set_health(db, "classifier", "ok", f"{self.hybrid.name} ({self.hybrid.variant}): {c['local']} local, "
                                               f"{c['llm']} referred, {c['kit']} kit in the last cycle")
        if not cfg.llm.enabled:
            set_health(db, "llm", "off", "the LLM step is off in the config; referred pages wait")
        elif self.ctx is None:
            set_health(db, "llm", "error", f"the LLM provider does not start: {self.llm_error}")
        else:
            h = store.health(db).get("llm", {})
            until = h.get("until") or ""
            if h.get("status") == "error" and until and until > now()[:19]:
                log.warning("LLM requests stopped until %s (%s)", until, h.get("detail"))
            else:
                since = (datetime.now(timezone.utc) - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
                out["llm"] = LLMStage(db, self.ctx, cfg.llm.daily_budget_usd, cfg.llm.monthly_budget_usd).run(
                    since, cfg.llm.max_pages_per_cycle)
        out["screenshots"] = self.fetch_screenshots()
        store.normalize_brands(db, {b.id: b.name for b in self.filter.matcher.wl.brands})
        out["campaigns"] = campaigns.rebuild(db)
        return out

    def _start_run(self, note: str = "") -> int:
        rid = self.db.execute("INSERT INTO runs (started, note) VALUES (?, ?)", (now(), note)).lastrowid
        self.db.commit()
        return rid

    def _end_run(self, rid: int, searches: int, found: int, new: int, out: dict, seconds: float, note: str = "") -> None:
        lab, c = out.get("llm") or {}, out.get("classify") or {}
        self.db.execute("UPDATE runs SET finished = ?, searches = ?, found = ?, new_sites = ?, verified = ?, "
                        "cost_usd = ?, classified = ?, referred = ?, errors = ?, seconds = ?, note = ? WHERE id = ?",
                        (now(), searches, found, new, lab.get("labelled", 0), lab.get("cost_usd", 0.0),
                         c.get("local", 0) + c.get("kit", 0) + c.get("llm", 0), c.get("llm", 0), c.get("wait", 0),
                         round(seconds, 1), note, rid))
        self.db.commit()

    def discover(self, rid: int | None = None) -> tuple[int, int, int]:
        if self.source is None:
            return 0, 0, 0
        since, until = live_window(self.db)
        try:
            d = self.source.discover(self.pack, since, until, self.budget())
        except Exception as e:
            log.exception("discovery failed")
            set_health(self.db, "collector", "error", f"discovery failed: {e}")
            return 0, 0, 0
        new = store_all(self.db, d.candidates)
        if d.complete and rid is not None:
            self.db.execute("UPDATE runs SET window_until = ? WHERE id = ?", (until, rid))
            self.db.commit()
        status = "ok" if d.complete else "degraded"
        set_health(self.db, "collector", status, f"{d.searches} searches, {len(d.candidates)} results, {new} new "
                                                 f"sites ({since[11:16]}-{until[11:16]} UTC)"
                                                 + ("" if d.complete else f"; stopped: {d.note}"))
        log.info("discover %s to %s: %d results, %d new hostnames, %d searches%s", since, until,
                 len(d.candidates), new, d.searches, "" if d.complete else f" (stopped: {d.note})")
        return d.searches, len(d.candidates), new

    def cycle(self) -> dict:
        t0 = time.monotonic()
        rid = self._start_run()
        searches, found, new = self.discover(rid)
        out = self.after_discovery()
        self._end_run(rid, searches, found, new, out, time.monotonic() - t0)
        prune(self.db, self.cfg)
        return out

    def backfill_cycle(self, days: int, minutes: int, count: int, seed: int, target: int,
                       history_days: int = 89, start: str | None = None, end: str | None = None) -> dict:
        """One backfill cycle: search the next windows of the plan, then the same steps."""
        t0 = time.monotonic()
        rid = self._start_run("backfill")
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
            if not d.complete:
                log.warning("backfill paused at window %s: %s", w["start_at"], d.note)
                break
        out = self.after_discovery()
        self._end_run(rid, searches, found, new, out, time.monotonic() - t0, note="backfill")
        return out


def prune(db: sqlite3.Connection, cfg: Config) -> int:
    """Delete old saved pages and screenshots, and old events. The evidence of harmful pages and of
    pages with a human correction stays. The rows (features, fingerprints) always stay."""
    now_dt = datetime.now(timezone.utc)
    cutoff = (now_dt - timedelta(days=cfg.store.keep_raw_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    if cfg.store.snapshots != "all":   # harmful | none: the legitimate pages lose their saved page at once
        cutoff = now()
    keep = ("SELECT uuid FROM sites WHERE final_class IN ('scam', 'gambling') OR final_source = 'human' "
            "OR state NOT IN ('done', 'filtered')")
    if cfg.store.snapshots == "none":
        keep = "SELECT uuid FROM sites WHERE final_source = 'human' OR state NOT IN ('done', 'filtered')"
    old = db.execute(f"SELECT uuid, screenshot FROM snapshots WHERE saved_at < ? AND uuid NOT IN ({keep}) "
                     "AND (dom_gz IS NOT NULL OR snapshot_gz IS NOT NULL OR COALESCE(screenshot, '') != '')",
                     (cutoff,)).fetchall()
    for uuid, shot in old:
        if shot:
            p = (paths.DATA / shot).resolve()
            if p.is_file() and paths.DATA in p.parents:
                p.unlink()
        db.execute("UPDATE snapshots SET dom_gz = NULL, result_gz = NULL, snapshot_gz = NULL, screenshot = '' "
                   "WHERE uuid = ?", (uuid,))
    ev_cut = (now_dt - timedelta(days=cfg.store.keep_events_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    db.execute("DELETE FROM events WHERE at < ?", (ev_cut,))
    cache = paths.data("urlscan_dom")
    if cache.is_dir():
        limit = time.time() - 2 * 86400     # the page cache of the source: only for a retry
        for f in cache.iterdir():
            if f.is_file() and f.stat().st_mtime < limit:
                f.unlink()
    db.commit()
    if old:
        log.info("retention: deleted the saved evidence of %d pages", len(old))
    return len(old)


# --- The worker of the service ---

class Worker:
    """The background loop: one cycle every source.every_minutes, or at once after `request_run()`.
    It loads the hybrid one time (and again only when its config changes or after a failure)."""

    def __init__(self, config_path: str | Path | None, cfg: Config | None = None) -> None:
        self.config_path = config_path
        self.cfg = cfg
        self.hybrid, self.hybrid_error, self.hybrid_key = None, "not loaded yet", None
        self.wake = threading.Event()
        self.stopping = threading.Event()
        self.state = {"running": False, "cycle_started": None, "last_finished": None, "last_error": "",
                      "next_at": None, "loading_model": False, "started": now()}

    def config(self) -> Config:
        from . import settings
        try:
            self.cfg = settings.effective(self.config_path)
        except Exception as e:
            log.error("config not read again, the last good config is used: %s", e)
            if self.cfg is None:
                raise
        return self.cfg

    def load_hybrid(self, cfg: Config) -> None:
        from . import hybrid
        country = load_pack(cfg.pack).country
        key = (str(cfg.model_folder()), cfg.hybrid.variant, cfg.hybrid.threads, country)
        if key == self.hybrid_key and (self.hybrid is not None or self.hybrid_error == "loading"):
            return
        self.state["loading_model"] = True
        self.hybrid_error = "loading"
        try:
            h = hybrid.load(cfg.model_folder(), cfg.hybrid.variant, cfg.hybrid.threads, country=country)
            test = hybrid.self_test(h)
            if not test["ok"]:
                raise hybrid.ArtifactError(f"self-test failed: {test}")
            self.hybrid, self.hybrid_error = h, ""
            log.info("hybrid self-test: %s", test)
        except Exception as e:
            self.hybrid, self.hybrid_error = None, str(e)
            log.error("the hybrid model is not available: %s", e)
        finally:
            self.hybrid_key = key
            self.state["loading_model"] = False

    def request_run(self) -> None:
        self.wake.set()

    def stop(self) -> None:
        self.stopping.set()
        self.wake.set()

    def one_cycle(self, cfg: Config) -> dict | None:
        from . import settings
        paths.set_data(cfg.data_dir)
        db = store.connect(paths.data(STORE_FILE))
        try:
            if settings.paused():
                set_health(db, "worker", "off", "paused in the web app")
                return None
            if self.hybrid is None:
                self.hybrid_key = None          # try to load it again in each cycle
            self.load_hybrid(cfg)
            lock = paths.data(LOCK_FILE)
            if not take_lock(lock):
                set_health(db, "worker", "degraded", "another process runs a cycle (command line?)")
                return None
            self.state.update(running=True, cycle_started=now())
            set_health(db, "worker", "ok", "cycle running")
            try:
                out = Pipeline(cfg, db=db, hybrid=self.hybrid, hybrid_error=self.hybrid_error).cycle()
                self.state["last_error"] = ""
                set_health(db, "worker", "ok", "idle")
                return out
            finally:
                lock.unlink(missing_ok=True)
        except Exception as e:
            log.exception("cycle failed")
            self.state["last_error"] = f"{e}\n{traceback.format_exc(limit=3)}"[:2000]
            try:
                set_health(db, "worker", "error", f"the last cycle failed: {e}")
            except sqlite3.Error:
                pass
            return None
        finally:
            self.state.update(running=False, last_finished=now())
            db.close()

    def run_forever(self) -> None:
        while not self.stopping.is_set():
            start = time.monotonic()
            cfg = self.config()
            self.one_cycle(cfg)
            wait = max(30.0, cfg.source.every_minutes * 60 - (time.monotonic() - start))
            self.state["next_at"] = (datetime.now(timezone.utc) + timedelta(seconds=wait)).strftime("%Y-%m-%dT%H:%M:%SZ")
            self.wake.wait(wait)
            self.wake.clear()


def run_once(cfg: Config, backfill_args: dict | None = None) -> dict | None:
    """One cycle from the command line (the same steps as the service)."""
    w = Worker(None, cfg)
    w.config = lambda: cfg       # no overlay reload for one run
    if backfill_args:
        paths.set_data(cfg.data_dir)
        db = store.connect(paths.data(STORE_FILE))
        w.load_hybrid(cfg)
        lock = paths.data(LOCK_FILE)
        if not take_lock(lock):
            log.warning("another process runs a cycle")
            return None
        try:
            return Pipeline(cfg, db=db, hybrid=w.hybrid, hybrid_error=w.hybrid_error).backfill_cycle(**backfill_args)
        finally:
            lock.unlink(missing_ok=True)
            db.close()
    return w.one_cycle(cfg)
