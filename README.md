# Trawler

**A localized phishing and scam radar.** Trawler finds new scam sites that target the people of
one country: phishing copies of local banks, parcel and tax "fees", fake shops, and illegal
casinos. It watches the pages that a scan service already scanned, decides most of them with
cheap local checks, and asks an LLM only about the rest.

- **Localized.** A *country pack* holds all local knowledge: languages, brands and their real
  domains, lure words, the gambling authority. The engine has no country-specific text. The
  Hungarian pack is included.
- **Cheap first, LLM last.** A funnel of free stages (filter, kit memory, classifier) decides the
  pages that it is sure about. In the Hungarian data, about **20% to 35%** of the pages that pass
  the filter still go to the LLM.
- **Any LLM, any number of layers.** Claude (with the half-price batch API), OpenAI, or a local
  model through llama.cpp, Ollama, vLLM or LM Studio. A page goes to the next LLM layer only
  while the verdicts send it on.
- **It learns.** Every LLM verdict is a label. Trawler trains a new classifier each month, tests
  it next to the active one, and replaces the model only when it is better.
- **It is safe to run.** It never opens a scam page, submits nothing to any service, and
  reports nothing by itself. See [SECURITY.md](SECURITY.md).

```
 source (urlscan.io)  ->  S1 filter  ->  S2 kit memory  ->  S3 classifier  ->  LLM layer 1  ->  LLM layer 2 ...
 pages of the country      free           free               free              only what the stages before
                                                                                could not decide
```

## How it works

| Stage | What it does |
| --- | --- |
| **Discover** | The source finds the new scans of the country: all pages in the pack languages, and pages with a brand name of the pack in their title. The urlscan.io adapter needs only the free plan. |
| **S1 filter** | Free rules. A real brand domain or a licensed casino is removed. An old domain with no risk sign is removed (a hacked old site with a login form or a lure title stays). |
| **S2 kit memory** | Criminals copy one kit to many domains. A page that copies a confirmed page (structure, text, files, favicon, form) gets its class without the LLM. |
| **S3 classifier** | A small model (hashed text and gradient-boosted trees, scikit-learn) gives p(legit), p(casino), p(scam). Sure legit pages are dropped, sure casino pages are listed. Brand and form pages have a stricter limit. |
| **LLM layers** | Layer 1 reads each page that the free stages sent. A page goes deeper only when the verdict is in `pass_on` (default: harmful or unsure). The final label is the verdict of the deepest layer. |
| **Audit** | In the `learning` profile, the LLM also reads a random sample of the free decisions. That measures their errors and teaches the next model. |

Each verdict is stored with the evidence of the page. You export the found sites as CSV or
JSON; what you do with them is your decision.

## Results with the Hungarian pack

Measured on 8,093 labelled Hungarian pages (August to November 2026), with a human review of 143
pages. Details: [docs/design.md](docs/design.md).

| | |
| --- | --- |
| LLM labels vs. a person, brand scams | the person agreed with 92 of 93 |
| Classifier, cross-validation on random pages | 20% of the pages to the LLM, 3 of 87 scams lost, no brand scam lost |
| Classifier, test on later weeks and new domains | 36% to the LLM, 1 of 39 scams lost |
| Kit memory | decides 2.8% of the pages, 0 errors |
| LLM cost (Claude Haiku + Sonnet, batch) | about 0.0013 USD per labelled page |

The scale: urlscan.io sees about 500 Hungarian pages a day. Brand phishing is rare in that
stream (about 1 in 160 random pages); casinos and fake shops are more common.

## Quick start

Python 3.12 or later.

```
pip install -e ".[ml]"                   # in a clone of this repository
trawler init --pack hu                   # writes trawler.yaml
export URLSCAN_API_KEY=...               # urlscan.io (the free plan is sufficient)
export ANTHROPIC_API_KEY=...             # or the key of the LLM provider in trawler.yaml
trawler model pull hu-2026-11            # optional: the trained Hungarian model
trawler model use hu-2026-11
trawler run --once                       # one cycle; without --once: the service
trawler web                              # the dashboard (it prints its address)
```

For a service on a Linux computer or a Raspberry Pi, see [deploy/](deploy/).

## Profiles

`profile` in `trawler.yaml` sets good defaults; each setting can be changed.

| Profile | For | Free stages | LLM reads | Training |
| --- | --- | --- | --- | --- |
| `bootstrap` | a new country, no model yet | only watch (shadow) | every page after the filter | a candidate when there are enough labels |
| `learning` | a model that improves | decide | the rest + an audit sample (5%) | a candidate each month, you approve it |
| `production` | the list only | decide | only the rest | manual |

`production` is the cheapest, but nothing measures the quality. The dashboard warns about it.

## The LLM layers

```yaml
llm:
  daily_budget_usd: 1.0
  pass_on: [harmful, unsure]
  layers:
    - name: local                      # a local 4-bit model on a GPU computer in your network
      provider: openai-compatible
      model: qwen-27b-q4
      api_key_env: ""                  # no key: plain http is permitted
      batch: false
      workers: 2
      options: {base_url: "http://192.168.1.20:8080/v1", timeout_s: 600}
    - name: sonnet
      provider: anthropic
      model: claude-sonnet-5-5
      batch: true                      # half price, answers in a later cycle
      sample: 0.10                     # also reads 10% of the pages that layer 1 stopped
```

The prompts are tested with Claude Haiku and Sonnet. **With another model, measure the label
quality with the human review before you trust it**: the classifier learns from these labels.

## Commands

| Command | |
| --- | --- |
| `trawler init` | write `trawler.yaml` |
| `trawler run [--once]` | the service: one cycle every 15 minutes |
| `trawler backfill` | the same pipeline on random past time windows (fast first labels) |
| `trawler web` | the local web app: dashboard, review, settings |
| `trawler status` | the store in short |
| `trawler export --format csv\|json` | the found sites |
| `trawler train` | train a new model from the labels (it starts in shadow mode) |
| `trawler model list\|pull\|use\|promote\|compare\|info` | the model store and the local models |
| `trawler pack list\|new\|check` | the country packs |
| `trawler review pack\|serve\|import` | the human review on another computer |
| `trawler classifier evaluate\|funnel\|kits` | measure the classifier and the kit memory |

## The web app

`trawler web` serves a local page with three tabs:

- **Dashboard:** the service status, the funnel of each day, the LLM cost against the budget,
  the collected data, the active and the candidate model, and warnings (for example "no human
  review in 30 days").
- **Review:** give your verdict on the pages that matter most (brand scams, unsure pages, a
  sample of benign pages with a brand sign). The LLM verdict is hidden until you decide.
- **Settings:** the safe settings only: profile, stage modes, training mode, audit rates,
  budget, pause. A change takes effect at the next cycle and goes into a change log.

It listens only on `127.0.0.1` and needs the token that it prints. On a Raspberry Pi, open it
through an SSH tunnel. Do not make it available on a network.

## Models

A model file is a zip with the model in the [skops](https://skops.readthedocs.io/) format and a
model card. It loads only scikit-learn types, never a pickle. A model from the model store loads
only when its SHA-256 hash is the hash in [trawler/model_index.json](trawler/model_index.json).

A training makes a new model from **all** the labels (old and new); it does not continue an old
model. With a model from the store, the scores of the store model are inputs of the new model,
so the store knowledge stays while your own labels are few. Training modes: `manual`,
`candidate` (it runs in shadow mode; you promote it in the dashboard) and `automatic` (it is
promoted after 7 days if it loses no more scams and does not cost more LLM pages).

## Extend Trawler

- **A country:** a pack, no code. Guide: [docs/packs.md](docs/packs.md).
- **A source or an LLM provider:** one Python class. Guide: [docs/extending.md](docs/extending.md).

## Data and privacy

Everything stays in the data folder (`data_dir`): the store (SQLite), the saved pages and
screenshots, the models. Saved pages are deleted after `store.keep_raw_days` (365); the small
training rows stay. The export has hostnames only, never paths or queries, because a link from
an SMS can contain personal data. API keys come only from environment variables.

## Limits

- Trawler sees only what the source scanned. urlscan.io sees many pages, but not all, and its
  searchable history is about 90 days.
- The language detection of the scan service misses some pages; the title search finds part of them.
- The LLM makes errors (1 of 93 brand scam verdicts in the Hungarian review). Review a sample
  each month.
- **The Hungarian pack:** the lists of legitimate brand domains and of licensed casino domains
  are not yet checked against official sources: [docs/hu-pack-checklist.md](docs/hu-pack-checklist.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions:
[CONTRIBUTING.md](CONTRIBUTING.md). Security problems: [SECURITY.md](SECURITY.md).
