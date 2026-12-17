# Trawler

**A self-hosted scam, phishing and illegal gambling radar.** Trawler finds new web pages that
target the people of one country (Hungary first): phishing copies of local banks, parcel and tax
"fees", fake shops, and illegal casinos. It runs unattended on a Raspberry Pi 4. Local checks and
a local classifier decide most pages; a commercial LLM reads only the pages that the classifier
cannot decide. A web app on the local network shows the results.

```
 discover ─► S1 filter ─► S2 kit memory ─► hybrid classifier ─► LLM (referred pages only) ─► final verdict
 urlscan.io   free rules   copies of         S3-B4k + BERT C,      Haiku, then Sonnet for     campaigns,
              (about 45%)  confirmed kits    frozen cutoff         harmful or unsure          web app
```

- **Localized.** A *country pack* holds all local knowledge: languages, brands and their real
  domains, lure words, the gambling authority. The Hungarian pack is included.
- **Local first.** The hybrid classifier of research run 14 (a feature model and a fine-tuned
  mmBERT model, mean of their probabilities, one frozen cutoff) decides the confident pages on
  the Pi. On the development data (3,204 pages from 23 November to 7 December 2026) it sent
  **7.7%** of the pages to the LLM, and 5 of 47 scam pages got a wrong local verdict.
- **Low, capped cost.** Daily and monthly LLM limits, a stop after a credit error, no second
  request for a page, and token and cost tracking for each request.
- **Safe to run.** It never opens a scanned page, submits nothing to any service, and reports
  nothing by itself. Collected content is shown only as text. See [SECURITY.md](SECURITY.md).

## The parts

| Part | What it does |
| --- | --- |
| **Worker** | One cycle every 15 minutes: discover, filter, kit memory, hybrid, LLM, screenshots, campaigns, retention. Each page moves through stored states (`new`, `pending`, `llm_wait`, `llm_running`, `done`, `filtered`), so a restart continues where it stopped. |
| **Hybrid classifier** | `trawler/hybrid/`: S3-B4k (scikit-learn, skops file) and BERT C (ONNX Runtime). One instance, loaded once. The artifact folder has a manifest with the SHA-256 hashes, the class order, the input versions and the cutoff. |
| **LLM layers** | `trawler/stages/llm.py`: Claude Haiku reads each referred page, Claude Sonnet reads the harmful and unsure verdicts. Any provider with an adapter (Anthropic, OpenAI-compatible, replay for tests). |
| **Web app** | `trawler/web/`: dashboard, website explorer, website details, campaigns, review, system and settings. Standard library HTTP server, one static page, no build step, no external resources. |
| **Store** | One SQLite file (WAL). The tables keep every machine verdict, the LLM requests with tokens and cost, the human reviews, the events of each page and the health of each component. |

Architecture and decisions: [docs/architecture.md](docs/architecture.md).

## Quick start (development computer, no live collection, no API cost)

Python 3.12 or later.

```
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
trawler init --source offline              # writes trawler.yaml
trawler model check                        # needs the artifact folder data/models/hybrid-hu-2026-12/
trawler import pages <older store>.db --replay data/replay.jsonl    # pages before the holdout start
trawler serve                              # the worker and the web app: http://127.0.0.1:8765/
```

With the `replay` LLM provider, the LLM step uses recorded verdicts: no network, no cost. The
artifact folder comes from `research/bert/package_hybrid.py all` (research environment).

For the Raspberry Pi, see [deploy/README.md](deploy/README.md): a release bundle, an install
script, a systemd service, backups, update and rollback.

## Commands

| Command | |
| --- | --- |
| `trawler init` | write `trawler.yaml` |
| `trawler serve` | the service: the worker and the web app in one process |
| `trawler run` | one cycle without the web app |
| `trawler backfill` | the same pipeline on random past time windows |
| `trawler status` | the store, the routes and the health in short |
| `trawler import pages\|kit-refs\|kit-refs-file` | data of older Trawler stores (read-only, never the holdout window) |
| `trawler export sites\|reviews\|kit-refs` | the harmful sites (CSV or JSON), the human reviews (JSON lines), the kit references |
| `trawler model check\|self-test\|benchmark` | the hashes, the golden pages, the speed and memory on this computer |
| `trawler backup` / `trawler restore` | a consistent copy of the store, and a restore with an integrity check |
| `trawler pack list\|new\|check` | the country packs |

## The web app

- **Dashboard:** totals (discovered, processed, scam, phishing and lookalike, gambling, legit,
  pending, failed), the local and the LLM share, the LLM cost against the limits, trends per
  day, the health of the collector, the classifier and the LLM step. Today, 7 days, 30 days or
  a custom range.
- **Websites:** search, sort and filter by date, class, category, brand, status, decider,
  route and source.
- **Website details:** URL and domain, screenshot, title and text, forms, certificate,
  redirects, brand and campaign, features; the S3, BERT and combined probabilities; the route
  and its reason; the LLM verdicts and reasons; the final verdict and who decided it; history.
- **Campaigns:** groups of harmful sites with the same registered domain, title or kit.
- **Review:** optional corrections. The earlier and the machine verdicts stay stored, with the
  time. Export as JSON lines for future data sets.
- **System:** worker controls (pause, run now, retry), queue, model versions and hashes, API
  usage and limits, safe settings, errors, log, throughput and latency, memory and CPU.

## Data and privacy

Everything stays in the data folder: the store, the saved pages and screenshots, the models,
the logs. Saved pages of legitimate sites are deleted after `store.keep_raw_days` (180); the
evidence of harmful sites and of reviewed sites stays. The export has hostnames only, never
paths or queries. API keys and the web password come only from the environment.

The application never reads the research stores. The research holdout (pages first scanned on
or after 2026-12-08) is never imported, the pages of that window are marked, and the web app
shows no accuracy against reference labels.

## Extend Trawler

- **A country:** a pack, no code. Guide: [docs/packs.md](docs/packs.md).
- **A source or an LLM provider:** one Python class. Guide: [docs/extending.md](docs/extending.md).
- **A new classifier version:** a new artifact folder with its manifest, and `hybrid.model` in
  the config. No code change while the input versions stay the same.

## Limits

- Trawler sees only what the source scanned. urlscan.io sees many pages, but not all.
- The hybrid classifier is trained on Hungarian pages. Its error rates on later data are not
  measured in the application (the research holdout measures them).
- The LLM makes errors. Review a sample each month.
- The Hungarian pack: the lists of legitimate brand domains and licensed casino domains are not
  yet checked against official sources: [docs/hu-pack-checklist.md](docs/hu-pack-checklist.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions:
[CONTRIBUTING.md](CONTRIBUTING.md). Security problems: [SECURITY.md](SECURITY.md).
