"""The trawler command.

    trawler init [--pack hu] [--profile learning]     write trawler.yaml (it does not overwrite)
    trawler run [--once]                              the service: one cycle every source.every_minutes
    trawler backfill [--days 85] [--windows 800]      the same pipeline on random past windows
    trawler backfill --start T0 --end T1 --windows 0  all windows of a fixed past period
    trawler status                                    the store: sites, labels, decisions, cost
    trawler export [--format csv|json] [--out FILE]   the found sites (Trawler never reports them itself)
    trawler web [--port 8765]                         the local web app: dashboard, review, settings
    trawler pack list|new|check                       the country packs (docs/packs.md)
    trawler review pack|serve|import ...              the human review on another computer (a package)
    trawler train [--name NAME]                       train a new model from the labels (a candidate)
    trawler model list|pull|use|promote|compare|info  the model store and the local models
    trawler classifier evaluate|funnel|kits           measure the classifier

All commands read trawler.yaml (--config to choose). The API keys come from the environment
variables that the config names (URLSCAN_API_KEY, ANTHROPIC_API_KEY by default).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__, config, paths

log = logging.getLogger("trawler")


def setup_logging() -> None:
    paths.DATA.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.FileHandler(paths.data("trawler.log"), encoding="utf-8"), logging.StreamHandler(sys.stderr)]
    for h in handlers:
        h.setFormatter(fmt)
    log.handlers[:] = handlers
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


def cmd_init(args) -> None:
    path = Path(args.config)
    if path.exists():
        sys.exit(f"{path} exists; it is not overwritten")
    from .pack import pack_dir
    pack_dir(args.pack)   # stops if the pack does not exist
    path.write_text(config.template(pack=args.pack, profile=args.profile), encoding="utf-8")
    print(f"written {path} (pack {args.pack}, profile {args.profile})")
    print("Set the API keys in the environment, for example:")
    print("  export URLSCAN_API_KEY=...        (urlscan.io, the free plan is sufficient)")
    print("  export ANTHROPIC_API_KEY=...      (or the key of your LLM provider)")
    print("Then: trawler run --once")


def cmd_run(args) -> None:
    cfg = load_config(args)
    setup_logging()
    from .pipeline import run
    run(cfg, once=args.once, config_path=args.config)


def cmd_backfill(args) -> None:
    cfg = load_config(args)
    setup_logging()
    from .pipeline import run
    run(cfg, once=args.once, backfill_args={"days": args.days, "minutes": args.minutes, "count": args.windows,
                                             "seed": args.seed, "target": args.target,
                                             "start": args.start, "end": args.end})


def _store(args):
    from . import store
    from .pipeline import STORE_FILE
    path = paths.data(STORE_FILE)
    if not path.exists():
        sys.exit(f"no store: {path} (run trawler run first)")
    return store.connect(path)


def cmd_status(args) -> None:
    load_config(args)
    db = _store(args)

    def table(title, sql):
        rows = db.execute(sql).fetchall()
        print(title)
        for r in rows:
            print("  " + "  ".join(f"{v if v is not None else '':<12}" for v in r))

    table("sites (state):", "SELECT state, COUNT(*) FROM sites GROUP BY 1 ORDER BY 2 DESC")
    table("labels (category, source):", "SELECT category, source, COUNT(*) FROM labels GROUP BY 1, 2 ORDER BY 3 DESC")
    table("free decisions (stage, mode, decision, audit):",
          "SELECT stage, mode, decision, audit, COUNT(*) FROM decisions GROUP BY 1, 2, 3, 4 ORDER BY 5 DESC")
    jobs = db.execute("SELECT SUM(level = 1), SUM(level = 2) FROM jobs WHERE done IS NULL").fetchone()
    print(f"open batch jobs: first model {jobs[0] or 0}, second model {jobs[1] or 0}")
    r = db.execute("SELECT COUNT(*), COALESCE(SUM(cost_usd), 0), COALESCE(SUM(searches), 0), MAX(finished) FROM runs").fetchone()
    print(f"cycles {r[0]}, LLM cost {r[1]:.2f} USD, searches {r[2]}, last finished {r[3]}")
    w = db.execute("SELECT COUNT(*), SUM(done IS NOT NULL AND COALESCE(note, '') = ''), SUM(note = 'expired') "
                   "FROM windows").fetchone()
    if w[0]:
        print(f"backfill windows {w[0]}: searched {w[1] or 0}, expired {w[2] or 0}, left {w[0] - (w[1] or 0) - (w[2] or 0)}")
    rows = db.execute("SELECT COUNT(*) FROM rows").fetchone()[0]
    print(f"training rows {rows}")


def cmd_export(args) -> None:
    load_config(args)
    from .export import HARMFUL, export
    cats = tuple(args.category) if args.category else HARMFUL
    text = export(_store(args), args.format, cats)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written {args.out}")
    else:
        sys.stdout.write(text)


def _review_stores(args) -> list[Path]:
    from .pipeline import STORE_FILE
    if args.db:
        return [Path(p) for p in args.db]
    return [p for p in (paths.data(STORE_FILE), paths.data("backfill.db"), paths.data("labels.db")) if p.exists()]


def cmd_review(args) -> None:
    cfg = load_config(args)
    from . import review
    from .pack import load as load_pack
    if args.action == "pack":
        dbs = _review_stores(args)
        if not dbs:
            sys.exit("no store found")
        out = review.build_package(dbs, load_pack(cfg.pack), Path(args.out), args.unsure, args.benign, args.seed)
        print(f"{out['items']} pages ({out['screenshots']} with a screenshot) written to {out['file']}")
        for g, n in out["groups"].items():
            print(f"  {g:13} {n}")
    elif args.action == "serve":
        if not args.file:
            sys.exit("give the package: trawler review serve review.zip")
        server = review.make_server(Path(args.file), args.port)
        print(f"Review page: http://127.0.0.1:{server.server_address[1]}/  (stop with Ctrl+C)")
        print(f"Verdicts file: {review.verdicts_path(Path(args.file))}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    else:
        if not args.file:
            sys.exit("give the verdicts file: trawler review import review-verdicts.json")
        out = review.import_verdicts(Path(args.file), _review_stores(args))
        print(f"{out['written']} verdicts written ({out['verdicts']} in the file); "
              f"{out['agree']} agree with the label")
        for host, label, human in out["disagree"]:
            print(f"  {host}: label {label}, human {human}")


def cmd_train(args) -> None:
    cfg = load_config(args)
    setup_logging()
    from . import models
    from .training import train
    card = train(cfg, name=args.name, prior=args.prior)
    if not args.no_candidate:
        models.set_state(candidate=card["name"], candidate_since=models.now(), last_training=models.now())
    f = card["cross_validation"]["funnel_random"] or card["cross_validation"]["funnel_all"]
    print(f"model {card['name']} written: {models.local_path(card['name'])}")
    print(f"  sha256 {card['sha256']}")
    print(f"  cross-validation: {f.get('llm_share', 0):.1%} of the pages to the LLM, "
          f"{f.get('scams_lost', 0)} of {f.get('scams', 0)} scams lost")
    if not args.no_candidate:
        print("  it runs in shadow mode now; compare it: trawler model compare; use it: trawler model promote")


def cmd_model(args) -> None:
    cfg = load_config(args)
    from . import models
    from .classifier.modelfile import ModelFileError, read_card
    s = models.get_state()
    if args.action in ("pull", "use") and not args.name:
        sys.exit(f"give the model name: trawler model {args.action} NAME")
    try:
        if args.action == "list":
            print("model store:")
            for m in models.index().get("models", []):
                print(f"  {m['name']:<22} pack {m.get('pack', '?'):<4} {m.get('summary', '')}")
            print("local models:")
            for name in models.local_models():
                mark = " (active)" if name == s.get("active") else " (candidate)" if name == s.get("candidate") else ""
                print(f"  {name}{mark}")
            if not s.get("active"):
                print(f"active: {cfg.classifier.model or 'none'} (from the config)")
        elif args.action == "pull":
            print(f"downloaded and checked: {models.pull(args.name)}")
        elif args.action == "use":
            models.use(args.name)
            if models.store_entry(args.name.removeprefix("store:")):
                models.set_state(prior=args.name.removeprefix("store:"))   # the next trainings build on it
            print(f"active model: {args.name}")
        elif args.action == "promote":
            print(f"active model: {models.promote()}")
        elif args.action == "compare":
            if not s.get("candidate"):
                sys.exit("no candidate model")
            from .training import better, compare
            result = compare(_store(args), s["candidate"], s["candidate_since"])
            for who, r in result.items():
                print(f"  {who:<10} {r}")
            ok, why = better(result, cfg.classifier.max_scam_loss)
            print(("better: " if ok else "not yet: ") + why)
        else:
            name = args.name or s.get("active") or cfg.classifier.model
            if not name:
                sys.exit("no model")
            path, _ = models.resolve(name)
            import json
            print(json.dumps(read_card(path), indent=1, ensure_ascii=False))
    except (models.ModelError, ModelFileError) as e:
        sys.exit(str(e))


def cmd_web(args) -> None:
    load_config(args)
    from .pipeline import STORE_FILE
    from .web import make_server
    if not paths.data(STORE_FILE).exists():
        from . import store
        store.connect(paths.data(STORE_FILE)).close()
    path = args.config if Path(args.config).exists() else None
    server, token = make_server(load_config(args), path, args.port)
    port = server.server_address[1]
    print(f"Trawler web app: http://127.0.0.1:{port}/#token={token}", flush=True)
    print("Open this address in a browser on this computer. Do not share it: the token gives access.")
    print("On a Raspberry Pi, use an SSH tunnel: ssh -L 8765:127.0.0.1:8765 user@pi  (stop with Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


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
        print(f"Use it with 'pack: {folder.as_posix()}' in trawler.yaml.")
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
    if argv[:1] == ["classifier"]:   # its own arguments
        from .classifier.__main__ import main as classifier_main
        rest = argv[1:]
        cfg_path = "trawler.yaml"
        if "--config" in rest:
            i = rest.index("--config")
            cfg_path = rest[i + 1]
            rest = rest[:i] + rest[i + 2:]
        load_config(argparse.Namespace(config=cfg_path))
        return classifier_main(rest)

    ap = argparse.ArgumentParser(prog="trawler", description="A localized phishing and scam radar.")
    ap.add_argument("--version", action="version", version=f"trawler {__version__}")
    ap.add_argument("--config", default="trawler.yaml", help="the config file (default trawler.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="write a config file")
    i.add_argument("--pack", default="hu")
    i.add_argument("--profile", default="learning", choices=config.PROFILES)
    r = sub.add_parser("run", help="the service")
    r.add_argument("--once", action="store_true", help="one cycle, then stop")
    b = sub.add_parser("backfill", help="the pipeline on random past windows")
    b.add_argument("--days", type=int, default=85)
    b.add_argument("--minutes", type=int, default=60)
    b.add_argument("--windows", type=int, default=800, help="windows to search (0: all windows of --start/--end)")
    b.add_argument("--start", help="a fixed period in place of --days: first time, UTC (2026-11-23T02:00:00Z)")
    b.add_argument("--end", help="a fixed period: end time, UTC, not included")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--target", type=int, default=3000, help="stop at this many labels")
    b.add_argument("--once", action="store_true")
    sub.add_parser("status", help="the store")
    pk = sub.add_parser("pack", help="the country packs")
    pk.add_argument("action", choices=("list", "new", "check"))
    pk.add_argument("name_or_code", nargs="?", help="new: the country code; check: a pack name or folder")
    pk.add_argument("--name", help="new: the country name")
    pk.add_argument("--language", help="new: the ISO 639-1 code of the main language")
    pk.add_argument("--out", default="packs", help="new: the parent folder (default packs)")
    wb = sub.add_parser("web", help="the local web app: dashboard, review, settings")
    wb.add_argument("--port", type=int, default=8765)
    e = sub.add_parser("export", help="the found sites")
    e.add_argument("--format", choices=("csv", "json"), default="csv")
    e.add_argument("--out", help="a file (default: standard output)")
    e.add_argument("--category", action="append", help="only this category (more than once is possible)")
    rv = sub.add_parser("review", help="the human review")
    rv.add_argument("action", choices=("pack", "serve", "import"))
    rv.add_argument("file", nargs="?", help="serve: the package; import: the verdicts file")
    rv.add_argument("--db", action="append", help="a store (default: the store of the data folder)")
    rv.add_argument("--out", default=str(paths.data("review.zip")))
    rv.add_argument("--unsure", type=int, default=30)
    rv.add_argument("--benign", type=int, default=20)
    rv.add_argument("--seed", type=int, default=1)
    rv.add_argument("--port", type=int, default=8765)
    t = sub.add_parser("train", help="train a new model from the labels")
    t.add_argument("--name", help="the model name (default: pack and time)")
    t.add_argument("--prior", help="a store model whose scores are inputs (default: the prior of the state)")
    t.add_argument("--no-candidate", action="store_true", help="do not start the shadow test")
    m = sub.add_parser("model", help="the model store and the local models")
    m.add_argument("action", choices=("list", "pull", "use", "promote", "compare", "info"))
    m.add_argument("name", nargs="?")
    sub.add_parser("classifier", help="measure the classifier (trawler classifier --help)")
    args = ap.parse_args(argv)
    {"init": cmd_init, "run": cmd_run, "backfill": cmd_backfill, "status": cmd_status, "export": cmd_export,
     "review": cmd_review, "train": cmd_train, "model": cmd_model, "web": cmd_web, "pack": cmd_pack}[args.cmd](args)


if __name__ == "__main__":
    main()
