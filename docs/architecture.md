# Trawler prototype: architecture (December 2026)

This document records the architecture of the first complete Trawler prototype and the main
decisions. The research log is in `research/bert/README.md`. The design reasons of the older
stages are in `docs/design.md`.

## 1. Goal

One self-hosted application on a Raspberry Pi 4 (8 GB). It finds new Hungarian web pages,
classifies them as scam, illegal gambling or legitimate, and shows the results in a web app.
The commercial LLM reads only the pages that the local models cannot decide.

## 2. Review of the existing application

| Part | Decision | Reason |
| --- | --- | --- |
| `sources/urlscan.py` (search, page fetch, snapshot) | **Keep** | It works, and it has the history limits and the retry logic. |
| `match/` (hostname matcher, watchlist) | **Keep** | Fast, tested, country-neutral. |
| `pack.py`, `packs/hu` | **Keep** | The country pack is the extension point for new countries. |
| `evidence.py` (page parse in a child process, LLM evidence) | **Keep** | The parse time limit protects the service. |
| S1 filter (`stages/filter.py`) | **Keep** | Removes about 45% of the pages at no cost. |
| S2 kit memory (`classifier/kits.py`) | **Keep** | Free campaign recognition, 0 errors in the time test. |
| S3 funnel model (`classifier/model.py`, thresholds, route) | **Replace** | The hybrid classifier of run 14 replaces it. The feature code stays: the hybrid uses it. |
| Model store, candidate, shadow mode, training (`models.py`, `training.py`, `candidate_decisions`) | **Remove** | Not needed now (no shadow mode, no training in the prototype). The research code keeps the training recipes. |
| Profiles (bootstrap, production, learning) | **Remove** | One operating mode. |
| LLM layers (`llm/`, `stages/llm.py`) | **Keep, extend** | Layers, batch mode and jobs are good. Add a monthly limit, a credit-error stop, a replay provider for tests. |
| Store (`store.py`) | **Refactor** | Keep the tables, add versioned migrations, classifications, reviews, events, campaigns, health. |
| `web.py` / `web.html` | **Replace** | A new web app: dashboard, explorer, details, campaigns, review, system. LAN access with a login. |
| `review.py` (offline review pack) | **Remove from the app** | The web app has the review. |
| `backfill.py` | **Keep** | Useful after a down time, also for the research holdout. |
| `deploy/install.sh` | **Replace** | A release bundle, a venv, systemd, backups, rollback. |
| `research/` | **Keep, separate** | The running application imports nothing from `research/`. |

## 3. Architecture: one process, two threads

```
                    trawler serve  (one systemd service, one Python process)
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ Worker thread (one cycle every 15 minutes, or "run now" from the web app)      │
 │   discover ─► S1 filter ─► S2 kit memory ─► hybrid ─► LLM (referred only) ─►    │
 │   final verdict ─► campaigns ─► retention                                      │
 │                                                                                │
 │ Web thread (HTTP, port 8765 on the LAN, login with a password)                 │
 │   JSON API + one static single-page app (no build step, no external files)     │
 └───────────────────────────────┬──────────────────────────────────────────────┘
                                 │ SQLite (WAL), one file: data/trawler.db
                                 │ screenshots: data/shots/   models: models/<name>/
```

- **Why one process:** one service to install, start and watch. The BERT model is loaded one
  time and stays in memory. The web thread only reads the store, so a slow model never blocks
  the web app. If the worker thread fails, it records the error, and the web app shows it.
- **Why SQLite:** one writer (the worker), few readers, about 500 pages a day. No server.
- **Why no web framework:** the standard library server is sufficient for one user. The app
  has no dependency that can break on ARM64.

## 4. The classification

| Step | What it does |
| --- | --- |
| S1 filter | Removes pack brand domains, licensed casinos, and old domains without a risk sign. |
| S2 kit memory | A copy of a confirmed page gets its class (strict 2-of-5 fingerprint rule). |
| Hybrid | S3-B4k (seed 1) and mmBERT-base C (seed 3) each give p(legit), p(casino), p(scam). The mean of the two is the hybrid probability. |
| Routing (run 14, frozen) | If the top hybrid probability is at or below **0.99408**, the page goes to the LLM. Else the local class (argmax) is final. |
| LLM layers | Haiku reads the page; Sonnet reads harmful and unsure verdicts (as before). |

The models, the tokenizer, the thresholds and the class order are in one artifact folder with a
manifest and SHA-256 hashes. The application checks the hashes at start. A new model is a new
folder and one config line: no code change.

The BERT model runs with ONNX Runtime (no PyTorch on the Pi). The ONNX export is accepted only if
it gives the same routing as the PyTorch checkpoint on the development data.

**Verification of the artifact** (`research/bert/package_hybrid.py verify`, 4,324 pages: the
1,120 BERT C validation pages and the 3,204 development pages):

| Variant | Size | Max abs. diff. to PyTorch | Route changes (3,204 pages) | LLM share | Wrong local scam verdicts | Dev Box s/page |
| --- | --- | --- | --- | --- | --- | --- |
| fp32 ONNX (**default**) | 1,231 MB | 0.0000039 | **0** | 7.74% (frozen: 7.74%) | 5 (frozen: 5) | 0.40 |
| INT8 dynamic | 309 MB | 0.74 | 76 | 9.86% | 5 | 0.28 |

INT8 is 30% faster and 75% smaller, but it changes 76 routes and sends 27% more pages to the LLM.
It is in the artifact for evaluation only (`hybrid.variant: int8`). The fp32 model is fast enough
for the expected volume (see the benchmark in `deploy/README.md`).

The S3 model was fitted again from the frozen recipe; its scores on the development pages equal
the frozen scores exactly (max abs. diff. 0.0).

## 5. Page states

```
new ─► filtered (final: legit)
    └► pending ─► classified (final: local hybrid or kit)
              └► llm_wait ─► llm_running ─► classified (final: LLM)
pending + a broken component ─► stays pending, with the error (shown in the web app)
```

Missing or unreadable archived evidence leaves a page at the current stage for retry. After three
failed attempts it receives an `unsure` verdict. A newer scan with a different title or URL path
can replace a scan awaiting filtering or reopen a machine verdict of `legit` or `unsure`. A newer
scan can also give a page with missing evidence another chance. Human verdicts are preserved.
Incomplete discovery windows leave the live checkpoint unchanged and remain open for backfill retry.

When loading the classifier, the worker checks any country declared in the model manifest against
the configured pack and runs the model self-test. `/readyz` requires a live, unpaused worker with
a successfully loaded and tested classifier. `/healthz` reports web liveness.

## 6. Cost control

Direct and batch requests must fit the daily and monthly USD limits based on conservative cost
estimates. Outstanding batch estimates count against both limits until results are collected.
Missing results from an ended batch keep their reservations and mark LLM health as degraded.
Anthropic and public OpenAI-compatible endpoints require model prices before dispatch.
Recorded costs use the reported token counts and configured model prices. An API credit error
pauses the LLM step for one hour and shows a warning. Retries resume at the failed layer and
reuse earlier results.

## 7. Research separation and the holdout

- The application has its own store (`data/trawler.db`). It never reads or writes the research
  stores or `data/research/`.
- The import of old data takes only pages with `first_scan` before 2026-12-08 (the holdout
  start), so no holdout page enters the application.
- The web app shows no accuracy against reference labels. It shows only operational counts.
- A human correction of a page with `first_scan` at or after the holdout start is marked, and
  the training export leaves it out by default.

## 8. Migration of the old data

The prototype has its own store. `trawler import pages <old store>` copies the pages of an older
Trawler store (read-only) with `first_scan` before the holdout start. Filtered pages stay final
(legit, filter). All other pages start again as `new`: the new pipeline decides them. Their old
LLM verdicts can be written to a replay file (`--replay`), so a development instance gets the
same LLM step without cost. `trawler import kit-refs` takes only the fingerprints and classes of
confirmed pages for the kit memory. The store migrations are numbered and run at start; a new
column never needs a manual step.

The research collector (`research/bert/collect.py`) and the labeling of the holdout use the API of
the old application. They run from the baseline commit `541977d` (for example in a `git worktree`),
not from the prototype.

## 9. Deployment

A release bundle (source, pinned requirements, model artifacts) goes to the Pi. The install script
makes a virtual environment, checks the artifact hashes, runs the store migrations and installs
one systemd service. A new release goes into its own folder, so a rollback is one link change.
The API keys stay in `~/.config/trawler/env` (mode 600) on the Pi only.

## 10. Known limitations of the prototype

- **Not tested on a Pi yet.** The install script, the systemd units and the benchmark ran only in
  parts on the Dev Box (Windows). The first Pi install is the real test of `deploy/install.sh`.
- **Speed.** The fp32 BERT needs about 0.4 s for each page on the Dev Box (4 threads). A Pi 4 is
  slower (estimate: 2 to 4 s for each page with 2 threads). The expected volume (about 500 pages a
  day, about 300 after the filter) needs well under one hour of CPU each day. A large backfill
  takes longer.
- **INT8 is not equivalent.** It changes 76 of 3,204 routes. Use it only after a new routing
  check, for example if the Pi is too slow.
- **No accuracy in the application.** The web app shows operational counts only. The error rates
  of the hybrid on new data come from the research holdout, not from the application.
- **One user, LAN only.** One password, no TLS, no user accounts. Do not expose the web app to
  the internet.
- **Screenshots** come from the source (urlscan.io). The application never renders a page itself.
- **Campaigns** are simple groups (same registered domain, same title, kit copy). They can join
  two unrelated sites with a generic title, and they do not follow a campaign across hosting
  services.
- **Resources view on Windows.** Without `/proc` (or the optional `psutil`), the process memory
  and CPU values are empty. On the Pi they come from `/proc`.
- **The research collector** needs the old application (`541977d`); the prototype does not run it.
