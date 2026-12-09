# Prospective holdout (fixed on 7 December 2026)

This file defines the final test set for the BERT research. It is recorded **before** the Phase 1
experiments. Do not change it after the first holdout page is collected.

## Start time

**`HOLDOUT_START = 2026-12-08T00:00:00Z`** (in `research/bert/common.py`).

## Eligible pages

A page is in the holdout when all of these are true:

1. Its `first_scan` is at or after `HOLDOUT_START`.
2. It comes from the random language search (`random = True`). Brand-query pages are not a
   random sample of the traffic.
3. It has a final label from the normal label pipeline (`first`, `deep` or `human`, with the
   usual weights). No special labels are made for the holdout.
4. Its group has no page with `first_scan` before `HOLDOUT_START`. The group is the same as in
   the S3 time test: the union of the registered domain and, for scam and casino pages, the kit
   title (`trawler.classifier.dataset.assign_groups`, over all pages).

These are the same rules as the time test ("later random pages of new groups"), with a fixed
start time in place of the 70% quantile.

## Grouping for the statistics

The bootstrap intervals resample whole groups (the same groups as in rule 4), never single pages.

## What the holdout is kept out of

Training, hyperparameter tuning, calibration, threshold choice, model choice and error analysis.
Nobody reads the holdout pages or their scores before the final test.

How this is made sure:

- `common.load()` drops every page with `first_scan >= HOLDOUT_START`.
- `export.py` drops these pages before it computes the time split, so the time split does not move.
- A new S3 training for a comparison must also use only pages before `HOLDOUT_START`. Production
  S3 is not changed by this research.

## When the holdout is opened

Only when both are true:

1. The candidate, its scoring (input form, ensemble rule, calibration) and its thresholds are
   locked. Record them in `research/bert/LOCK.md` with the file hashes of the models and the
   threshold values, before the first holdout score is computed.
2. The holdout has at least 40 eligible scam pages. The time test had 39 scams in one month of
   pages, so this is expected in about the middle of January 2027.

Open it one time. Compare the locked candidate and production S3 (at its live thresholds) on the
same pages, with the same metrics as in the Phase 1 report.

## Development data

- **The time test (1,896 pages, 39 scams)** is now a development benchmark. It has informed
  research decisions, so it is no longer a clean test.
- **The 532 later pages** (`time = none`: later, but not random or in a seen group) are also
  development data.
- **The gap pages**: pages first scanned after the last exported page (2026-11-23T02:14Z) and
  before `HOLDOUT_START`. They are not exported yet. They are a reserve of development pages that
  no model has seen. Use them to fit and check calibration and thresholds of an ensemble (pages
  held out from every ensemble member).

## Known limits

- The labels come from the LLM pipeline (Sonnet as reference). If the choice of the pages that get
  a Sonnet label depends on the S3 route, the labels can favour S3. Report the label source of
  every holdout scam.
- The collector runs on the Pi, not on the Dev Box. The Dev Box needs a new database copy to read
  the holdout.
- Status on 7 December 2026: nothing collects. The Pi service has been off since 27 November 2026,
  and the Anthropic API credit is empty. The holdout fills only after a backfill or a live run. A
  backfill finds the pages by their urlscan.io scan time, up to about 89 days back.
