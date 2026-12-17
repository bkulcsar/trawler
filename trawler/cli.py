"""The trawler command.

    trawler init [--pack hu] [--source urlscan|offline]   write trawler.yaml (it does not overwrite)
    trawler serve                                     the service: the worker and the web app in one process
    trawler run --once                                one cycle without the web app
    trawler backfill [--days 85] [--windows 800]      the same pipeline on random past windows
    trawler status                                    the store: pages, states, health, cost
    trawler import pages|kit-refs|kit-refs-file ...   data of older Trawler stores (read-only)
    trawler export sites|reviews|kit-refs             harmful sites, human reviews, kit references
    trawler model download|list|rollback              the model releases (GitHub Releases)
    trawler model check|self-test|benchmark           the hybrid model artifact
    trawler backup [--out FILE] / restore FILE        a consistent copy of the store
    trawler pack list|new|check                       the country packs (docs/packs.md)

All commands read trawler.yaml (--config to choose). The API keys come from the environment
variables that the config names (URLSCAN_API_KEY, ANTHROPIC_API_KEY by default), or from the files
that it names. The web password comes from TRAWLER_WEB_PASSWORD.
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import sys
import time
from pathlib import Path

from . import __version__, config, paths

log = logging.getLogger("trawler")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"at": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
             "thread": record.threadName, "msg": record.getMessage()}
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)[-2000:]
        return json.dumps(d, ensure_ascii=False)


def setup_logging(quiet: bool = False) -> None:
    """A text log on stderr (journald on the Pi) and a JSON-lines log file with rotation (5 x 5 MB)."""
    paths.DATA.mkdir(parents=True, exist_ok=True)
    text = logging.StreamHandler(sys.stderr)
    text.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    text.setLevel(logging.WARNING if quiet else logging.INFO)
    jsonl = logging.handlers.RotatingFileHandler(paths.data("trawler.log.jsonl"), maxBytes=5 * 2 ** 20,
                                                 backupCount=4, encoding="utf-8")
    jsonl.setFormatter(JsonFormatter())
    log.handlers[:] = [text, jsonl]
    log.setLevel(logging.INFO)
    log.propagate = False


def load_config(args) -> config.Config:
    from . import settings
    path = Path(args.config)
    if not path.exists() and args.config != "trawler.yaml":
        sys.exit(f"config file not found: {path}")
    try:
        cfg = config.load(path if path.exists() else None)   # without a file: the defaults
        paths.set_data(cfg.data_dir)
        cfg = settings.effective(path if path.exists() else None)   # with the settings of the web app
    except config.ConfigError as e:
        sys.exit(f"config error: {e}")
    paths.set_data(cfg.data_dir)
    return cfg


def _store(args, must_exist: bool = True):
    from . import store
    from .pipeline import STORE_FILE
    path = paths.data(STORE_FILE)
    if must_exist and not path.exists():
        sys.exit(f"no store: {path} (run 'trawler serve' or 'trawler run --once' first)")
    return store.connect(path)


def cmd_init(args) -> None:
    path = Path(args.config)
    if path.exists():
        sys.exit(f"{path} exists; it is not overwritten")
    from .pack import pack_dir
    pack_dir(args.pack)   # stops if the pack does not exist
    path.write_text(config.template(pack=args.pack, data_dir=args.data_dir, models_dir=args.models_dir,
                                    source=args.source), encoding="utf-8")
    print(f"written {path} (pack {args.pack}, source {args.source})")
    print("Set the secrets in the environment (on the Pi: ~/.config/trawler/env), for example:")
    print("  URLSCAN_API_KEY=...        (urlscan.io)")
    print("  ANTHROPIC_API_KEY=...      (or the key of your LLM provider)")
    print("  TRAWLER_WEB_PASSWORD=...   (the password of the web app)")
    print("Then: trawler model check, and trawler serve")


def cmd_serve(args) -> None:
    cfg = load_config(args)
    setup_logging()
    from .web.server import serve
    serve(cfg, args.config, host=args.host, port=args.port, worker=not args.no_worker)


def cmd_run(args) -> None:
    cfg = load_config(args)
    setup_logging()
    from .pipeline import run_once
    out = run_once(cfg)
    print(json.dumps(out, indent=1, default=str) if out is not None else "no cycle (paused or locked; see the log)")


def cmd_backfill(args) -> None:
    cfg = load_config(args)
    setup_logging()
    from .pipeline import run_once
    bf = {"days": args.days, "minutes": args.minutes, "count": args.windows, "seed": args.seed,
          "target": args.target, "start": args.start, "end": args.end}
    while True:
        out = run_once(cfg, backfill_args=bf)
        if args.once or out is None:
            break
        time.sleep(30)


def cmd_status(args) -> None:
    load_config(args)
    from . import store
    db = _store(args)

    def table(title, sql):
        print(title)
        for r in db.execute(sql).fetchall():
            print("  " + "  ".join(f"{v if v is not None else '':<14}" for v in r))

    table("sites (state, final class, decided by):", "SELECT state, final_class, final_source, COUNT(*) FROM sites "
          "GROUP BY 1, 2, 3 ORDER BY 4 DESC")
    table("hybrid routes:", "SELECT route, local_class, COUNT(*) FROM classifications GROUP BY 1, 2 ORDER BY 3 DESC")
    print("health:")
    for comp, h in store.health(db).items():
        print(f"  {comp:<11} {h['status']:<9} {h['detail']}" + (f" (until {h['until']})" if h.get("until") else ""))
    r = db.execute("SELECT COUNT(*), COALESCE(SUM(cost_usd), 0) FROM verdicts").fetchone()
    print(f"LLM requests {r[0]}, cost {r[1]:.4f} USD")
    r = db.execute("SELECT COUNT(*), MAX(finished), COALESCE(SUM(searches), 0) FROM runs").fetchone()
    print(f"cycles {r[0]}, last finished {r[1]}, searches {r[2]}")


def cmd_import(args) -> None:
    cfg = load_config(args)
    setup_logging(quiet=True)
    from . import importer
    db = _store(args, must_exist=False)
    hs = cfg.research.holdout_start
    if args.what == "pages":
        for src in args.files:
            out = importer.import_pages(db, Path(src), hs, Path(args.replay) if args.replay else None, args.limit)
            print(f"{src}: {out}")
    elif args.what == "kit-refs":
        for src in args.files:
            print(f"{src}: {importer.import_kit_refs(db, Path(src), hs)}")
    else:
        for src in args.files:
            print(f"{src}: {importer.load_kit_refs_file(db, Path(src))} new references")


def cmd_export(args) -> None:
    load_config(args)
    from . import export
    db = _store(args)
    if args.what == "sites":
        deciders = tuple(args.decided_by) if args.decided_by else export.DECIDERS
        text = export.export(db, args.format, deciders)
    elif args.what == "reviews":
        text = export.export_reviews(db, include_holdout=args.include_holdout)
    else:
        if not args.out:
            sys.exit("give --out FILE.jsonl.gz")
        from .importer import export_kit_refs
        print(f"written {export_kit_refs(db, Path(args.out))} references to {args.out}")
        return
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written {args.out}")
    else:
        sys.stdout.write(text)


def cmd_model_release(args, cfg) -> None:
    from .hybrid import release
    models = Path(args.models_dir) if args.models_dir else cfg.models_path()
    try:
        if args.action == "download":
            r = release.install(models, args.version, force=args.force, keep_archive=args.keep_archive,
                                out=release.stderr, url=args.url)
            if Path(cfg.hybrid.model).name != r["name"]:
                release.stderr(f"note: the config uses hybrid.model {cfg.hybrid.model!r}. To use this model, set "
                               f"hybrid.model: {r['name']} in the config and restart Trawler.")
            print(json.dumps(r))
        elif args.action == "rollback":
            name = release.resolve(args.version).name if args.version else Path(cfg.hybrid.model).name
            release.rollback(models, name, out=release.stderr)
        else:
            rows = release.listing(models, Path(cfg.hybrid.model).name)
            print(f"models folder: {models}")
            for r in rows:
                flags = [k for k in ("default", "configured") if r[k]]
                state = "present" if r["present"] else "not installed"
                if r["earlier_copy"]:
                    state += ", earlier copy kept"
                print(f"  {r['tag']:<22} {r['name']:<22} {r['size_mb']:>8,.1f} MB  {state}"
                      + (f"  [{', '.join(flags)}]" if flags else ""))
    except release.ReleaseError as e:
        sys.exit(f"model {args.action}: {e}")


def cmd_model(args) -> None:
    cfg = load_config(args)
    if args.action in ("download", "rollback", "list"):
        return cmd_model_release(args, cfg)
    from . import hybrid
    from .pack import load as load_pack
    folder = Path(args.models_dir) / Path(cfg.hybrid.model).name if args.models_dir else cfg.model_folder()
    if args.action == "check":
        try:
            m = hybrid.read_manifest(folder, country=load_pack(cfg.pack).country)
            files = hybrid.check_files(folder, m, args.variant or cfg.hybrid.variant)
        except hybrid.ArtifactError as e:
            sys.exit(f"the model artifact is not usable: {e}")
        print(f"{m['name']} ({args.variant or cfg.hybrid.variant}): {folder}")
        for k, v in files.items():
            print(f"  {k}: {Path(v).name}  sha256 ok")
        print(f"  routing: mean of S3 and BERT; LLM when the top probability <= {m['routing']['cutoff']}")
        return
    if args.action == "self-test":
        t0 = time.monotonic()
        h = hybrid.load(folder, args.variant or cfg.hybrid.variant, args.threads or cfg.hybrid.threads,
                        country=load_pack(cfg.pack).country)
        out = hybrid.self_test(h)
        print(json.dumps({"load_seconds": round(time.monotonic() - t0, 1), **out}, indent=1))
        if not out["ok"]:
            sys.exit(1)
        return
    from .hybrid import bench
    print(json.dumps(bench.run(cfg, args.pages, args.variant, args.threads, paths.data("trawler.db")), indent=1))


def cmd_backup(args) -> None:
    load_config(args)
    import sqlite3
    from datetime import datetime, timezone
    src = paths.data("trawler.db")
    if not src.exists():
        sys.exit(f"no store: {src}")
    out = Path(args.out) if args.out else paths.data("backups") / (
        "trawler-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + ".db")
    out.parent.mkdir(parents=True, exist_ok=True)
    a, b = sqlite3.connect(src, timeout=60), sqlite3.connect(out)
    with b:
        a.backup(b)       # a consistent copy while the service runs
    a.close()
    b.close()
    keep = sorted(out.parent.glob("trawler-*.db"))
    if not args.out and args.keep > 0:
        for old in keep[:-args.keep]:
            old.unlink()
    print(f"written {out} ({out.stat().st_size / 2 ** 20:.1f} MB)")


def cmd_restore(args) -> None:
    load_config(args)
    import shutil
    import sqlite3
    src = Path(args.file)
    db = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    ok = db.execute("PRAGMA integrity_check").fetchone()[0]
    db.close()
    if ok != "ok":
        sys.exit(f"{src} is damaged: {ok}")
    dst = paths.data("trawler.db")
    lock = paths.data("trawler.lock")
    from .pipeline import lock_owner_alive
    if lock.exists() and lock_owner_alive(lock):
        sys.exit("a cycle runs (trawler.lock): stop the service first (sudo systemctl stop trawler)")
    lock.unlink(missing_ok=True)
    if dst.exists():
        keep = dst.with_suffix(".db.before-restore")
        shutil.copy2(dst, keep)
        print(f"the current store is kept as {keep}")
    for extra in (dst.with_suffix(".db-wal"), dst.with_suffix(".db-shm")):
        extra.unlink(missing_ok=True)
    shutil.copy2(src, dst)
    print(f"restored {dst} from {src}")


def cmd_pack(args) -> None:
    from . import packtool
    from .pack import available
    if args.action == "list":
        for name in available():
            print(name)
        return
    if args.action == "new":
        if not args.name_or_code:
            sys.exit("give the country code: trawler pack new de --name Germany --language de")
        folder = packtool.new_pack(args.name_or_code, args.name or args.name_or_code.upper(),
                                   args.language or args.name_or_code, Path(args.out))
        print(f"written {folder.as_posix()}/pack.yaml and {folder.as_posix()}/brands.yaml")
        print(f"Fill the TODO places (guide: docs/packs.md), then: trawler pack check {folder.as_posix()}")
        return
    r = packtool.check(args.name_or_code or "hu")
    for k, v in r.facts.items():
        print(f"  {k}: {v}")
    for e in r.errors:
        print(f"ERROR   {e}")
    for w in r.warnings:
        print(f"WARNING {w}")
    print("the pack loads" + (f", {len(r.warnings)} warnings" if r.warnings else ", no warnings") if not r.errors
          else "the pack does not load")
    if r.errors:
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="trawler", description="A localized scam, phishing and gambling radar.")
    ap.add_argument("--version", action="version", version=f"trawler {__version__}")
    ap.add_argument("--config", default="trawler.yaml", help="the config file (default trawler.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="write a config file")
    i.add_argument("--pack", default="hu")
    i.add_argument("--source", default="urlscan", choices=("urlscan", "offline"))
    i.add_argument("--data-dir", default="data")
    i.add_argument("--models-dir", default="models")
    s = sub.add_parser("serve", help="the service: the worker and the web app")
    s.add_argument("--host", help="default: web.host of the config")
    s.add_argument("--port", type=int, help="default: web.port of the config")
    s.add_argument("--no-worker", action="store_true", help="only the web app (no cycles)")
    r = sub.add_parser("run", help="one cycle without the web app")
    r.add_argument("--once", action="store_true", help="(always one cycle; kept for old scripts)")
    b = sub.add_parser("backfill", help="the pipeline on random past windows")
    b.add_argument("--days", type=int, default=85)
    b.add_argument("--minutes", type=int, default=60)
    b.add_argument("--windows", type=int, default=800, help="windows to search (0: all windows of --start/--end)")
    b.add_argument("--start", help="a fixed period in place of --days: first time, UTC (2026-11-23T02:00:00Z)")
    b.add_argument("--end", help="a fixed period: end time, UTC, not included")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--target", type=int, default=3000, help="stop at this many pages")
    b.add_argument("--once", action="store_true")
    sub.add_parser("status", help="the store")
    im = sub.add_parser("import", help="data of older Trawler stores")
    im.add_argument("what", choices=("pages", "kit-refs", "kit-refs-file"))
    im.add_argument("files", nargs="+")
    im.add_argument("--replay", help="pages: also write the recorded LLM verdicts to this JSON-lines file")
    im.add_argument("--limit", type=int)
    e = sub.add_parser("export", help="harmful sites, human reviews or kit references")
    e.add_argument("what", choices=("sites", "reviews", "kit-refs"))
    e.add_argument("--format", choices=("csv", "json"), default="csv")
    e.add_argument("--out", help="a file (default: standard output)")
    e.add_argument("--decided-by", action="append", choices=("human", "llm", "kit", "hybrid"))
    e.add_argument("--include-holdout", action="store_true", help="reviews: also the research holdout window")
    m = sub.add_parser("model", help="the hybrid model artifact")
    m.add_argument("action", choices=("download", "list", "rollback", "check", "self-test", "benchmark"))
    m.add_argument("--version", help="download/rollback: a model release tag (default: the pinned release)")
    m.add_argument("--models-dir", help="the folder of the model folders (default: models_dir of the config)")
    m.add_argument("--force", action="store_true", help="download: install again even if the model is correct")
    m.add_argument("--keep-archive", action="store_true", help="download: keep the downloaded archive")
    m.add_argument("--url", help="download: a mirror of the release asset (the recorded SHA-256 must match)")
    m.add_argument("--variant", choices=("fp32", "int8"))
    m.add_argument("--threads", type=int)
    m.add_argument("--pages", type=int, default=50, help="benchmark: pages from the store (or synthetic pages)")
    bk = sub.add_parser("backup", help="a consistent copy of the store")
    bk.add_argument("--out")
    bk.add_argument("--keep", type=int, default=14, help="keep this many automatic backups")
    rs = sub.add_parser("restore", help="replace the store with a backup (stop the service first)")
    rs.add_argument("file")
    pk = sub.add_parser("pack", help="the country packs")
    pk.add_argument("action", choices=("list", "new", "check"))
    pk.add_argument("name_or_code", nargs="?", help="new: the country code; check: a pack name or folder")
    pk.add_argument("--name", help="new: the country name")
    pk.add_argument("--language", help="new: the ISO 639-1 code of the main language")
    pk.add_argument("--out", default="packs", help="new: the parent folder (default packs)")
    args = ap.parse_args(argv)
    {"init": cmd_init, "serve": cmd_serve, "run": cmd_run, "backfill": cmd_backfill, "status": cmd_status,
     "import": cmd_import, "export": cmd_export, "model": cmd_model, "backup": cmd_backup, "restore": cmd_restore,
     "pack": cmd_pack}[args.cmd](args)


if __name__ == "__main__":
    main()
