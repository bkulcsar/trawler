"""The benchmark of the hybrid classifier on this computer: start time, memory, latency, throughput.

    trawler model benchmark [--pages 50] [--variant fp32|int8] [--threads 2]

The pages come from the store (the saved pages, through the same steps as the pipeline). Without
a store it uses the synthetic golden pages, with a long body so that BERT reads 512 tokens (the
slowest case). Run it while the service is stopped, so that the two do not compete for the CPU.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from .. import sysinfo


def _rss() -> dict:
    s = sysinfo.snapshot()
    return {"rss_mb": s.get("process_rss_mb"), "peak_mb": s.get("process_peak_mb"),
            "system_available_mb": s.get("system_available_mb")}


def store_inputs(cfg, db_path: Path, n: int) -> list[tuple[dict, str, str]]:
    """(features, text, plain) of the latest n saved pages of the store, made as in the pipeline."""
    from .. import store
    from ..classifier import features
    from ..pack import load as load_pack
    from ..snapshot import Snapshot
    from ..stages.classify import page_fields
    from ..stages.filter import Filter
    from .inputs import plain_text
    if not Path(db_path).exists():
        return []
    db = store.connect(db_path, readonly=True)
    flt = Filter(load_pack(cfg.pack))
    brands = {b.id: b for b in flt.matcher.wl.brands}
    out = []
    for row in db.execute("SELECT s.* FROM sites s JOIN snapshots n ON n.uuid = s.uuid WHERE n.dom_gz IS NOT NULL "
                          "ORDER BY s.first_scan DESC LIMIT ?", (n,)):
        row = dict(row)
        snap = store.load_snapshot(db, row["uuid"])
        fields = page_fields(snap.html if snap else None, row["hostname"])
        snap = snap or Snapshot(ref=row["uuid"])
        f = features.extract(row, fields, snap, flt)
        out.append((f, features.text_of(row, fields), plain_text(row, fields, f, flt, brands)))
    db.close()
    return out


def synthetic_inputs(folder: Path, n: int) -> list[tuple[dict, str, str]]:
    golden = json.loads((folder / "golden.json").read_text(encoding="utf-8"))["pages"]
    filler = " ".join(f"sor {i} szöveg a termékről és a szállításról, rendelés feltételek." for i in range(400))
    out = []
    for i in range(n):
        g = golden[i % len(golden)]
        out.append((g["features"], g["text"], g["plain"] + "\n" + filler))
    return out


def run(cfg, pages: int = 50, variant: str | None = None, threads: int | None = None,
        db_path: Path | None = None) -> dict:
    from . import load
    sysinfo.snapshot()
    before = _rss()
    t0 = time.monotonic()
    h = load(cfg.model_folder(), variant or cfg.hybrid.variant, threads or cfg.hybrid.threads)
    load_s = time.monotonic() - t0
    loaded = _rss()
    inputs = store_inputs(cfg, db_path, pages) if db_path else []
    n_store = len(inputs)
    if n_store < pages:
        inputs += synthetic_inputs(h.folder, pages - n_store)
    source = ("store" if n_store == pages else "synthetic" if n_store == 0
              else f"{n_store} store + {pages - n_store} synthetic")
    h.classify(*inputs[0])            # the first call allocates the buffers
    lat, s3, bert, tokens = [], [], [], []
    t1 = time.monotonic()
    for f, text, plain in inputs:
        t = time.perf_counter()
        r = h.classify(f, text, plain)
        lat.append(1000 * (time.perf_counter() - t))
        s3.append(r.ms_s3)
        bert.append(r.ms_bert)
        tokens.append(len(h.bert.encode(plain)))
    wall = time.monotonic() - t1
    after = _rss()

    def pct(xs: list[float], q: float) -> float:
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1)

    info = sysinfo.snapshot()
    return {"model": h.name, "variant": h.variant, "threads": threads or cfg.hybrid.threads, "pages": len(inputs),
            "inputs": source, "mean_tokens": round(statistics.mean(tokens), 1),
            "load_seconds": round(load_s, 1), "load_detail": h.load_seconds,
            "memory_mb": {"before_load": before["rss_mb"], "after_load": loaded["rss_mb"],
                          "after_run": after["rss_mb"], "peak": after["peak_mb"]},
            "latency_ms": {"mean": round(statistics.mean(lat), 1), "p50": pct(lat, 0.5), "p95": pct(lat, 0.95),
                           "max": round(max(lat), 1), "s3_mean": round(statistics.mean(s3), 1),
                           "bert_mean": round(statistics.mean(bert), 1)},
            "pages_per_hour": round(3600 * len(inputs) / wall),
            "system": {k: info.get(k) for k in ("cpu_count", "system_total_mb", "cpu_temp_c", "load_1m")}}
