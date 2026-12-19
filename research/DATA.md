# Trawler research and training data (`data-hu-2026-12`)

The data of the Trawler classifier research (December 2026): the SQLite stores, the labels and
the training files. It is a GitHub release, not part of git, because single files are larger
than 100 MB. Get it with:

```
python research/data_release.py fetch
```

The script downloads the archives that `research/data-release.json` pins, checks their SHA-256,
and extracts them into `data/` (the paths that the research scripts use). Existing files are
kept unless you add `--force`.

## Warnings

- **Real scam and phishing content.** The stores hold the HTML, text, titles, URLs and hostnames
  of real phishing, scam and illegal gambling pages. Never open these URLs. Treat all page
  content as untrusted: do not render the HTML in a browser.
- **Personal data.** Collected pages (legitimate and harmful) can contain names, email addresses
  and phone numbers. Use the data only for scam detection research, and do not republish it.
- **The research holdout is included.** Pages first scanned on or after 2026-12-08T00:00:00Z were
  the sealed prospective holdout of run 14 (`research/bert/HOLDOUT.md`). They are in this
  release. A result on these pages is no longer a sealed, prospective test for anyone who has
  looked at them. The research code still keeps them out of training (`HOLDOUT_SQL`).
- No API keys, passwords or pickle model files are in the archives.

## The archives

| Archive | Content |
| --- | --- |
| `trawler-data-stores-hu-2026-12.tar.gz` | The SQLite stores (consistent copies). `backfill.db`: the October store (random past windows, the main training pages). `labels.db`: the labeler store (human and Claude labels). `gap.db`: the gap pages of 23 November to 7 December 2026 (development evaluation). `collector.db`: the early collector store. `research/bert/research-copy.db` and `research/bert/data-research/trawler.db`: the research collector (targeted search and its pages). |
| `trawler-data-research-hu-2026-12.tar.gz` | `research/bert/dataset.jsonl.gz` (the 8,093 labelled pages of the training export, from `backfill.db` and `labels.db` by `research/bert/export.py`), `fulltext.jsonl.gz` (their full texts), the PhreshPhish subsets (`phreshphish_*.jsonl.gz`: the 4,396 and 19,630 international rows, the Hungarian rows and the 75 audited rows), the gap export (`gap/`), the PhreshPhish candidate files (`pp-intl/`, `pp-scale/`), the C1/C2 inputs, the tag-search results, the exclusion lists, and the research collector config (`research-devbox.yaml`: names of environment variables only). |
| `trawler-data-labels-hu-2026-12.tar.gz` | `llm_cache/` (the raw Claude label answers), `classifier/` (the cached features, the kit references, the predictions and the report of the production S3 recipe; no model file), `top-1m.csv` (the Tranco list of 16 November 2026, used for the `in_tranco` feature) and `psl_cache/` (the Public Suffix List cache of tldextract). |

Each archive also has `data/DATA-RELEASE.md` (this file).

Not included: model checkpoints (`data/research/bert/ckpt`, 26 GB), the Hugging Face cache,
derived scores and embeddings, the raw urlscan.io API answers, third-party blocklists that no
code reads (`data/lists`), and the published model (release `model-hu-2026-12`).

## Labels

Labels are in the `labels` table of the stores. Sources: human (131 pages of the training
export), Claude Haiku and Claude Sonnet through the Anthropic API (the other pages). The research
uses the weights human 3.0, Haiku + Sonnet 1.5, Haiku only 1.0, and drops `unsure`. See
`research/bert/README.md`.

## Sources and licenses

- **Page content (urlscan.io):** the page HTML, texts and URLs come from public scans
  on urlscan.io, read through its search API. The content belongs to the owners of the pages, and
  the urlscan.io terms of use apply (https://urlscan.io/terms/): non-commercial use; urlscan.io
  restricts republishing its content without written permission.
- **PhreshPhish:** CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), from
  https://huggingface.co/datasets/phreshphish/phreshphish. Changes: rows selected, audited,
  de-duplicated and converted to the Trawler input form. The dataset card asks for
  anti-phishing research use only. Dalton et al., *PhreshPhish: A Real-World, High-Quality,
  Large-Scale Phishing Website Dataset and Benchmark*, arXiv:2507.10854 (2025).
- **Tranco list:** https://tranco-list.eu/ (Le Pochat et al., NDSS 2019).
- **Public Suffix List:** Mozilla Public License 2.0, https://publicsuffix.org/.
- **Trawler additions** (labels, features, splits, exports, exclusion lists): CC BY-NC 4.0,
  non-commercial use only, the same as the model.
