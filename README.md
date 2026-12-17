# Trawler

Trawler is a self-hosted radar for scam, phishing and illegal gambling websites.
It looks for new web pages that target people in one country. Hungary is the first country.

## Purpose

Criminals copy the websites of local banks, parcel services, tax offices and shops.
They also run casinos without a license. Most of these sites live only a few days.
Trawler finds them early, classifies them, and shows the results in a web app.

Trawler must run unattended on a small computer (a Raspberry Pi 4) at a low cost.
It must not depend on a paid AI service for each page.

## How it works

```
discover ─► filter ─► kit memory ─► hybrid classifier ─► LLM (only when needed) ─► web app
```

1. **Discover:** get new scans from urlscan.io for the country.
2. **Filter:** free rules remove pages that are clearly legitimate (about 45%).
3. **Kit memory:** pages that copy a known scam kit get the same verdict.
4. **Hybrid classifier:** two local models decide most pages on the Pi.
   A feature model and a fine-tuned BERT model give probabilities, and Trawler averages them.
5. **LLM:** only the pages that the local models cannot decide go to Claude (about 8%).
6. **Web app:** a dashboard, a website explorer, campaigns, review and system status.

A *country pack* holds all local knowledge: languages, brands, real brand domains and lure words.
To add a country, you write a new pack. You do not change the code.

## Where we are (December 2026)

- **Research is complete.** The hybrid classifier comes from research run 14 (`research/bert/`).
  On the development data, it sent 7.7% of the pages to the LLM.
- **The first prototype is complete.** The full pipeline, the web app and the Pi deployment
  tools are done. 147 tests pass.
- **Verified:** the application gives the same routes as the frozen research model
  (0 changes on 3,146 development pages).
- **Not done yet:** the first install on the Raspberry Pi, and a speed test on the Pi.
- **Next:** run on the Pi, measure the accuracy on new data (a sealed holdout set), and tune.

There is no production deployment.

## Repository layout

| Folder | Content |
| --- | --- |
| `trawler/` | the application: pipeline, classifier, LLM step, store, web app, country packs |
| `tests/` | the tests (no network, no API keys) |
| `deploy/` | the Raspberry Pi install, update, rollback and backup |
| `research/` | the research code and the result summaries of the classifier |
| `docs/` | architecture, country packs, extension guides |

The model files and all data are not in the repository.

## Quick start (development computer)

Python 3.12 or later.

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
python -m pytest -q
trawler init --source offline
trawler serve            # http://127.0.0.1:8765/
```

The classifier needs the model folder `data/models/hybrid-hu-2026-12/`.

## More information

- Architecture and decisions: [docs/architecture.md](docs/architecture.md)
- Raspberry Pi deployment: [deploy/README.md](deploy/README.md)
- Country packs: [docs/packs.md](docs/packs.md)
- Security rules: [SECURITY.md](SECURITY.md)

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
