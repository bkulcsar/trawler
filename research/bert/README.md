# BERT research

Question: which architecture gives the best end-to-end scam detection, generalization to new
campaigns and operating cost for a country deployment of Trawler? Can a local encoder model
(BERT family) replace S3, work together with S3, or remove LLM calls?

The research is not part of the Trawler package. It runs in its own environment
(`research/.venv`: PyTorch CPU, Transformers 5, scikit-learn, Trawler in editable mode). All data
and results are in `data/research/bert/` (not in git). The stores, labels and training files are
the GitHub release `data-hu-2026-12`: `python research/data_release.py fetch` (see
[research/DATA.md](../DATA.md); it includes the holdout window). Checkpoints and derived scores
are not published. Background:
[docs/proposals/hu-encoder.md](../../docs/proposals/hu-encoder.md).

**Since the prototype (December 2026):** the application no longer has the old funnel, LLM stage
API and model store. `collect.py` and `test_collect.py` (the holdout collection and its labeling)
need the old API: run them from the baseline commit `541977d`, for example
`git worktree add ../trawler-baseline 541977d`. The offline scripts (S1 filter, features) work
with both. `package_hybrid.py` makes the application artifact; `verify_app.py` checks that the
application reproduces the frozen run 14 predictions and routes.

## Decisions

- **Labels.** All 8,093 labelled pages are training data: human (131), Haiku + Sonnet (2,355),
  Haiku only (5,607). Weights as in S3: human 3.0, Haiku + Sonnet 1.5, Haiku only 1.0. Sonnet is
  the reference; there is no separate human test set (decision of 1 December 2026). The results
  therefore measure the agreement with the LLM layers. Unsure labels (678) are not used.
- **Hardware.** The Dev Box CPU (8 threads, 32 GB, no GPU).
- **No optimization yet**: no distillation, quantization or continued pretraining before the
  fine-tuning results. The two trimmed "hun" models are a check only.

## The models

| Name | Repository | Layers × width | Speed, frozen, 512 tokens [M] |
| --- | --- | --- | --- |
| mmbert-small | jhu-clsp/mmBERT-small | 22 × 384 | 0.20 to 0.28 s/page |
| mmbert-small-hun | alphaedge-ai/mmBERT-small-hun-32768 | 22 × 384 (same body) | 0.26 s/page |
| hubert | SZTAKI-HLT/hubert-base-cc | 12 × 768 | 0.37 s/page |
| xlmr-base | FacebookAI/xlm-roberta-base | 12 × 768 | 0.42 s/page |
| mmbert-base | jhu-clsp/mmBERT-base | 22 × 768 | 0.56 s/page |
| mmbert-base-hun | alphaedge-ai/mmBERT-base-hun-16384 | 22 × 768 (same body) | 0.56 s/page |
| modernbert-hu | magyar-nlp-szine-java/ModernBERT-HU-4k | 22 × 768 | 0.69 s/page |

## Data

- `export.py`: the 8,093 pages of the S3 evaluation, in the same order, with the same labels,
  weights, groups, folds and time split. Two input forms: `plain` (URL, title, description, brand
  line from the pack, form fields, visible text) and `facts` (the same, with the S3 facts as words).
- `phreshphish.py`: the 319 Hungarian PhreshPhish rows (251 phishing, 68 benign; 110 left after `clean_pp.py`), in the same
  input form. Training only, never test.
- Splits:
  - **S3 folds**: 5 group folds by registered domain and kit title (as S3, for comparison).
  - **Strict folds** (to add): groups that also join pages with a strong kit-memory match
    (S2 fingerprints). Scam groups: 192 → 172.
  - **Time test**: train on the pages before 19 October 2026 (5,665), test on the later random
    pages of new groups (1,896, 39 scams). Thresholds from inner folds of the training part.
    The cross-validation numbers choose the thresholds on the same probabilities and are
    optimistic. Since Phase 1, the time test is development data.
  - **Prospective holdout**: the pages from 8 December 2026, kept out of all research until a
    candidate is locked (`HOLDOUT.md`).
  - External rows are never in a test part, and near-duplicates of our pages are removed.

## The experiments

| Step | What | Status |
| --- | --- | --- |
| R2 | **Frozen encoder**: mean of the last hidden states, then a logistic regression. 7 models, `plain`, 512 tokens. Learning curves (25, 50, 75, 100% of the training data). | Done (learning curves to do) |
| R3a | **Fine-tuned encoder, light**: 5 different backbones (the trimmed copies left out), the same budget: 2 epochs, 512 tokens, AdamW, learning rate 3e-5 (5e-5 for the ModernBERT models), batch 16, 10% warm-up, the S3 weights. Time split. | Done (5 backbones; 3 seeds of mmbert-small and mmbert-base) |
| R3b | The best 2 backbones: S3 folds and strict folds; `facts` input; 1,024 tokens for the ModernBERT models. | `facts` done; the rest to do |
| R4 | **External data**, best backbone: Trawler only; + Hungarian PhreshPhish; + a small international set (about 5,000 rows, PhreshPhish); international first, then Hungarian. The same Trawler test data. | Hungarian A/B done (Phase 1, one seed); international to do |
| R5 | **Fusion**: S3 with the BERT out-of-fold probabilities as features (stacking); S3 with the BERT embedding as features; an average of the calibrated S3 and BERT probabilities. | Average and embedding features done (Phase 1); stacking to do |
| R6 | **Cascade**: on the pages that S3 sends to the LLM, how many can BERT drop with 0 brand-rule scams lost? | Done for mmbert-base (5 folds) |

## Metrics for each model

- Scam, brand-scam, other-scam and casino separately: PR-AUC, ROC-AUC, recall at 1% and 0.1%
  false-positive rate.
- The funnel numbers of S3 (`trawler.classifier.model`): LLM share at the thresholds that lose no
  brand-rule scam, scams lost, casino decisions and errors; all pages and the random pages.
- Calibration (Brier score, reliability), precision at the scam rate of the random pages (1.7%).
- Per brand; on kits that are not in the training data.
- The cascade offload: LLM calls removed on the pages that S3 sends to the LLM.
- CPU latency (s/page), peak memory, model size.

## Phase 1 report (7 December 2026)

Scripts: `phase1.py` (`diagnose`, `ab`, `final`), `clean_pp.py`, `fulltext.py`, `s3_ablation.py`,
`silver.py`. Results: `data/research/bert/results/phase1-*.json`, `pp-audit.json`,
`silver-summary.json` (not published). Production S3 did not change.

### Paired comparison with production S3

The time test: 1,896 pages, 39 scams (other_scam 34, phishing 3, lookalike 2). The thresholds
come from the out-of-fold probabilities of the 5,665 time-train pages, as in live S3
(`choose_thresholds`). A false block is a casino auto-label on a page that is not casino.
"Newly missed" is a scam that the candidate drops and S3 sends to the LLM.

| Candidate | LLM share | Scams lost | False blocks | Newly missed | Scams lost at 25% LLM share |
| --- | --- | --- | --- | --- | --- |
| **S3 v2 (production)** | 35.9% | 1 (0 brand) | 3 | — | 5 |
| mmBERT-base, 5 fold models | 36.7% | 0 | 1 | 0 | 1 |
| average of S3 and mmBERT-base | 35.3% | 0 | 2 | 0 | 1 |
| cascade: S3, then mmBERT-base | 31.4% | 1 | 3 | 0 | |
| **text head alone, full text** | **23.2%** | 1 (0 brand) | 4 | 1 (other_scam, Sonnet label) | **0** |
| S3, full text + embedding head | 28.7% | 1 (0 brand) | 2 | 1 (other_scam, Sonnet label) | 3 |
| mmBERT-small, Trawler only (A, seed 1) | 34.0% | 0 | 3 | 0 | 3 |
| mmBERT-small + HU PhreshPhish (B, seed 1) | 57.2% | 1 (1 brand) | 2 | 1 (other_scam, brand sign) | 2 |

A and B use thresholds from 15% validation groups (no out-of-fold probabilities). Their live
numbers are therefore not comparable with the other rows. Use their coverage-risk numbers below.

Paired differences, 95% intervals (2,000 bootstrap samples of whole groups, the thresholds fixed):

| Difference | LLM share (points) | Scams lost | False blocks | Lost at 25% |
| --- | --- | --- | --- | --- |
| mmBERT-base − S3 | −1.5 to +2.9 | −3 to 0 | −5 to 0 | **−9 to −1** |
| average − S3 | −2.7 to +1.5 | −3 to 0 | −3 to 0 | **−9 to −1** |
| text head alone − S3 | **−15.4 to −10.1** | −3 to +3 | −2 to +5 | **−10 to −1** |
| text head alone − mmBERT-base | **−15.6 to −11.3** | 0 to +3 | 0 to +7 | −3 to +2 |
| S3 full + embedding − S3 | **−9.2 to −5.1** | −3 to +3 | −3 to 0 | −5 to 0 |
| B − A | +20.8 to +25.7 | 0 to +3 | −3 to 0 | −3 to +1 |

**Result.** No candidate is ready to replace S3. Two results are worth a confirmation run:

1. **The character n-gram text model on the full page text** (no trees, no BERT) routes 10 to 15
   points less to the LLM than S3 at the live thresholds. Its scam loss is not significantly
   different. It has 1 more false block (4 against 3; interval −2 to +5). It also misses 1 scam
   that S3 keeps. It costs milliseconds per page.
2. **mmBERT-base (5 folds)** loses fewer scams than S3 at the same LLM share (25%: 1 against 5,
   significant). But at the live thresholds it gives no lower LLM share.

The time test was used to choose between about 15 variants. The best numbers are therefore
optimistic. They must be confirmed on new pages (see Phase 2).

### Prospective holdout

`HOLDOUT.md`, recorded before the experiments. Start `2026-12-08T00:00:00Z`. Eligible: random
pages with a normal label, in groups with no earlier page. `common.load()` and `export.py` drop
these pages, so no model, threshold or decision can use them. The holdout opens one time, when a
candidate is locked in `LOCK.md` and the holdout has 40 or more scams (expected mid-January 2027).
The time test and the 532 later pages are now development data. The gap pages (2026-11-23 to
2026-12-08) are a reserve for ensemble calibration and thresholds; they need a new database copy
from the Pi.

### Hungarian PhreshPhish A/B (pilot, one seed)

Audit of the 319 rows (`clean_pp.py`, `pp-audit.json`). The labels are PhreshPhish labels
(phish / benign); Trawler did not check them.

| Step | Rows removed | Rows left |
| --- | --- | --- |
| all rows (251 phishing, 68 benign) | | 319 |
| empty page (less than 100 characters of text) | 60 | 259 |
| our own pages (registered domain in the Trawler data) | 10 | 249 |
| exact duplicates | 91 | 158 |
| more than 2 near-copies (cosine ≥ 0.9) of one kit | 44 | 114 |
| near-copy of a time-test page (cosine ≥ 0.8; 4 real leaks) | 4 | **110** |

Kept: 58 phishing pages in 48 campaigns (53 registered domains, 45 kit titles) and 52 benign
pages, from July 2024 to November 2025. Targets: mostly "other" (29), MBH bank 5, Facebook 4.

- A = mmBERT-small, Trawler only (the R3a run). B = the same model, seed 1, settings and
  validation part, plus the 110 rows in training only. B trained in 106 minutes (618 steps).
- A seeds 2 and 3 give the seed spread. They have the same settings and other seeds.

| Run | Scam AP | LLM share, 0 lost | LLM share, 1 lost | Lost at 20 / 25 / 30% |
| --- | --- | --- | --- | --- |
| A, seed 1 | 0.585 | 32.2% | 29.6% | 3 / 3 / 2 |
| A, seed 2 | 0.506 | 38.1% | 35.1% | 6 / 5 / 4 |
| A, seed 3 | 0.667 | 32.3% | 28.3% | 4 / 2 / 1 |
| **B, seed 1** | 0.634 | 35.2% | **24.8%** | 3 / 2 / 1 |

**Result.** B is not better than A beyond the seed spread. At 1 scam lost, B needs 24.8% LLM share;
the 3 A seeds need 28.3% to 35.1%. At 0 lost, B (35.2%) is inside the A spread (32.2% to 38.1%).
The paired interval of the loss at 25% LLM share (B − A seed 1: −3 to +1) includes 0. With its
validation thresholds, B sends 57.2% to the LLM and loses 1 brand-sign scam that S3 keeps. The
time test has only 5 phishing or lookalike scams, where Hungarian phishing data can help most.
**To replicate before any decision:** B with seeds 2 and 3, and an evaluation with more
phishing scams (the holdout).

### Threshold diagnosis (no new training)

Every factor was checked on its own with the existing predictions (`phase1.py diagnose`).

- **Class weights × label weights.** The class share is legit / casino / scam = 0.812 / 0.153 /
  0.035 in the training pages. In the loss (balanced classes × label weights), it is 0.267 / 0.285
  / 0.448. On the time test it is 0.904 / 0.076 / 0.021. The probabilities are therefore far from
  the traffic rates.
- **Training prevalence against traffic.** A prior correction to the traffic rates changes the
  LLM share only from 36.7% to 37.2%. The reason: the thresholds are quantiles of the training
  scores, so a monotone correction moves the scores and the thresholds together. This is not the
  cause.
- **Thresholds of single models on the 5-model geometric mean.** Single fold models with the
  out-of-fold thresholds: 28.7% to 49.3% LLM, 0 to 3 lost. With their own fold thresholds: 15.9% to
  54.1%, 0 to 6 lost. The geometric mean: 36.7%, 0 lost (the plain mean: 44.7%). The geometric
  mean keeps the score range, so the out-of-fold thresholds fit it (share of legit pages above the
  drop limit: 0.772 out-of-fold, 0.749 on the test).
- **Seed variation and few positives.** Thresholds from validation groups with 16 to 35 scams are
  not stable (seed 3: 11 of 39 lost). Bootstrap of the out-of-fold thresholds (5th / 50th / 95th
  percentile): mmBERT-base 25.6 / 34.4 / 47.5% LLM, 0 / 0 / 2 lost; S3 14.8 / 33.0 / 56.0%,
  0 / 2 / 5 lost. Thresholds fitted on one half of the test and applied to the other half (50
  times): mmBERT-base 22.7% LLM, 3.0 lost on average; S3 38.1%, 2.6 lost.

**Result.** The main cause is the small number of scams near the drop limit, not calibration or
prevalence. A threshold that must keep every scam depends on 1 or 2 pages. More scams, or a rule
that allows a fixed small loss, gives more stable thresholds. The ensemble must get its thresholds
from pages that no member saw in training (out-of-fold, or the gap pages).

LLM share at k scams lost (coverage-risk, one drop limit, live casino limit):

| k lost | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| S3 v2 | 47.2% | 46.7% | 36.2% | 31.1% | 27.3% | 20.6% |
| mmBERT-base, 5 folds | 55.5% | 21.3% | 21.3% | 12.8% | 11.6% | 10.2% |
| average of S3 and mmBERT-base | 57.0% | 23.0% | 14.9% | 13.5% | 8.0% | 6.8% |
| text head alone, full text | 24.6% | 20.0% | 19.4% | 16.8% | 16.5% | 14.3% |
| S3, full text + embedding head | 62.0% | 35.3% | 31.1% | 17.6% | 13.7% | 11.7% |

### Cheaper experiments: text length and frozen embeddings in S3

`fulltext.py` reads the full visible text of every page again, with the same reader (2 minutes).
Its first 4,000 characters are equal to the export for all 8,093 pages. The full texts: median
2,135, 90th percentile 16,567 characters.

What each model sees:

| Model | Input |
| --- | --- |
| S3 v2 | title + description + the first 1,500 characters of the text; the S3 features |
| S3 text 3000 / 6000 / full | the same with 3,000 / 6,000 / 20,000 characters |
| mmBERT, `plain`, 512 tokens | URL, title, description, brand line, form fields, text. 56% of the pages are cut: the model sees a median of 956 text characters (90th percentile 1,345), less than S3 |
| embedding head | the frozen mmBERT-base mean embedding of the same 512 tokens |

Every learned part (TF-IDF, scaling, PCA, the C of the embedding model, heads, trees) was fitted
in the training part of each fold. The S3 run with 1,500 characters gives the S3 reference
exactly. "LLM share, 1 lost" (here and in the A/B table) uses the best drop and casino limits on
the test itself, as in R3a. The coverage-risk table above keeps the live casino limit, so its
numbers are a little higher.

| S3 variant | Scam AP | LLM share | Lost | False blocks | LLM share, 1 lost |
| --- | --- | --- | --- | --- | --- |
| S3 v2, 1,500 characters | 0.640 | 35.9% | 1 | 3 | 34.2% |
| 3,000 characters | 0.628 | 26.7% | 2 | 2 | 43.0% |
| 6,000 characters | 0.650 | 24.4% | 3 | 1 | 36.1% |
| 20,000 characters | 0.654 | 35.7% | 2 | 1 | 47.3% |
| no text | 0.410 | 52.3% | 0 | 3 | 47.1% |
| 1,500 + embedding head | 0.696 | 30.8% | 2 | 2 | 31.0% |
| 20,000 + embedding head | 0.706 | 28.7% | 1 | 2 | 25.7% |
| 1,500 + 32 PCA components | 0.691 | 25.2% | 3 (1 brand) | 2 | 29.0% |
| 1,500 + embedding head, no S3 features | 0.520 | 43.6% | 1 | 2 | 37.1% |
| text head alone, 1,500 | 0.549 | 29.2% | 2 (1 brand) | 2 | 21.8% |
| **text head alone, 20,000** | 0.558 | **23.2%** | 1 | 4 | **15.4%** |
| embedding head alone | 0.421 | 36.1% | 1 | 3 | 33.7% |

**Result.** More text inside S3 gives no consistent gain. The embedding head adds about 0.06 AP
and 5 to 9 points less LLM share. The text head alone on the full text has the best coverage-risk
curve of all Phase 1 models, also better than mmBERT-base at 0 to 2 lost. Its AP is low: it ranks
the casino and parked pages worse, but it separates the scams from the legit pages well. In S3,
the trees seem to dilute this signal.

### Categories (time test, pages to the LLM / dropped / casino auto)

| Category | Pages | S3 v2 | mmBERT-base | Text head alone, full |
| --- | --- | --- | --- | --- |
| benign | 1,320 | 610 / 708 / 2 | | 387 to the LLM |
| parked | 393 | 28 / 364 / 1 | 3 to the LLM | |
| gambling | 144 | 5 / 1 / 138 | | |
| other_scam (recall) | 34 | 0.971 | 1.0 | 0.971 |
| phishing, lookalike | 3, 2 | all to the LLM | all to the LLM | all to the LLM |

The human-labelled test pages are only 14 (7 scams). No model loses one of them.

### Labels: Sonnet reads the disagreements again (silver labels)

`silver.py`: the pages where S3 and mmBERT-base both disagree with the label (67 pages). Sonnet
got the same evidence and prompt as the labeler. 58 answers for $0.35; 9 pages stopped when the
API credit ran out. The silver labels are in `silver-labels.jsonl`, apart from the original
labels, and changed nothing.

| Disagreement | Answered | Sonnet keeps the label | Sonnet agrees with the models | Unsure / other |
| --- | --- | --- | --- | --- |
| scam label, models say legit | 45 (27 human, 18 Sonnet) | 32 | 2 | 11 |
| legit label, models say scam | 6 | 5 | 0 | 1 |
| casino label, models say legit | 6 | 2 | 0 | 4 (3 unsure, 1 scam) |
| legit label, models say casino | 1 | 0 | 1 | 0 |

**Result.** Sonnet keeps the label in 39 of 58 and agrees with the models in 3. The disagreements
are mostly hard scams that the models miss, not label noise.

### Runtime on the Dev Box

| Step | Time |
| --- | --- |
| PhreshPhish audit, holdout setup, diagnosis, comparisons | minutes |
| full text again (`fulltext.py`) | 2 min |
| heads (`s3_ablation.py heads --jobs 3`): embedding 106 s, text 1,500 / 3,000 / 6,000 / full 325 / 378 / 405 / 613 s | 30 min |
| S3 tree variants | about 10 min |
| run B (mmBERT-small + PhreshPhish) | 106 min |
| silver labels | $0.35 API cost |

Seeds: S3 and the heads random_state 1 (outer folds 2), mmBERT-small seeds 1 to 3, B seed 1.

### Uncertainties

- 39 test scams. One page changes a "0 lost" number by up to 30 points.
- The time test chose between many variants. Its best numbers are optimistic.
- The labels are mostly LLM labels. The silver check shows few label errors in the
  disagreements.
- B is one seed, and the test has only 5 phishing or lookalike scams.

### Recommendation: the first Phase 2 run

**Confirm the full-text character n-gram model before more BERT training.** It is the cheapest
candidate (no GPU, milliseconds per page) and it had the largest gain on the time test. The run:

1. Repeat the comparison on 3 earlier time cuts (rolling origin), with the same rules. About 1 hour
   of Dev Box CPU.
2. Two variants next to S3: the text head alone, and a hybrid (the casino decision of S3, the
   drop decision of the text head), against the extra false blocks.
3. Then the gap pages (a new database copy from the Pi) as a fresh check of the thresholds.

If it holds, lock it in `LOCK.md` and wait for the holdout. If it does not hold, the next run is
the 5-fold mmBERT-small (about 10 hours) for out-of-fold thresholds. The international
PhreshPhish transfer (C, D) comes after that, because the Hungarian rows gave no gain beyond
the seed spread.

## Phase 2, run 1: the full-text model and the hybrid on earlier time cuts (7 December 2026)

Script: `cuts.py`. Results: `data/research/bert/results/phase2-cuts.json` (thresholds, all
route changes, bootstrap intervals; not published). Production S3 did not change.

### Summary

**The savings do not hold.** The full-text model has a better ranking than S3 on all 4 cuts.
But at fixed thresholds it sends **more** pages to the LLM than S3 on the 3 earlier cuts
(+6 to +22 points). There it misses fewer scams (0 or 1 against 4 or 5). The 10 to 15 point saving
of Phase 1 occurs only on the 70% cut. **The hybrid removes every extra false block**: on all
4 cuts it has exactly the false blocks of S3. It does not change the LLM share or the missed
scams of the full-text model. No candidate is locked for the holdout.

### Status of the labeler and the data

| Item | Status |
| --- | --- |
| Pi labeler | Stopped. The service was switched off on 27 November 2026, when the random backfill was complete. It did not stop because of the credit. Nothing collects now. |
| Last label | 2026-11-27T04:18:47Z (`backfill.db`). The local copies are the latest data (the user confirmed). |
| Latest page | first_scan 2026-11-23T02:17:11Z. No page is stored after this time. |
| Backlog | All urlscan.io scans since 2026-11-23 are not discovered, not only unlabelled. There is no queue of pending labels. |
| Anthropic API | **Blocked.** A test request on 7 December 2026 returned HTTP 400: "Your credit balance is too low to access the Anthropic API". The Pi received its key from this Dev Box, so it very probably uses the same account. |
| Holdout pages | They can be found by the original scan time. The backfill stores the urlscan.io scan time as `first_scan`, so the collection date does not matter. |
| Backfill limit | urlscan.io keeps about 90 days of search history (`trawler/backfill.py`: 89 days, the last 2 days left out). Pages from 23 November can be collected until about 20 February 2027. Pages from 8 December can be collected until about 7 March 2027. |

**The gap check (23 November to 8 December) is blocked.** The stores have 0 pages in this
window, so a new database copy gives nothing. To get the gap pages:

1. Add API credit.
2. Start a backfill on the Pi (not on the Dev Box) over 23 November to now, in a new store.
   The labels cost about $2 at the sampling rate of the random run. Pages from 8 December
   are holdout pages and stay sealed (`common.load()`, `export.py`).
3. Copy the store to the Dev Box. Then run `cuts.py` on the window with the fixed thresholds of
   the 70% cut (in `phase2-cuts.json`), before anyone looks at the results.

The holdout also fills only when a backfill or a live run collects pages. The date "mid-January
2027" in `HOLDOUT.md` assumed continuous collection.

### Method

- **Cuts.** The 40%, 50% and 60% quantiles of first_scan: 27 September, 4 October and
  13 October 2026. The 70% cut (19 October, the Phase 1 development test) is a check. It gives the
  Phase 1 numbers exactly.
- **Training part.** The pages with first_scan before the cut. All models are fitted again on
  this part only.
- **Evaluation window.** The random pages after the cut, in groups with no page before the cut,
  up to the end of the export. This is the rule of the time test. Windows that end at the next
  cut have only 2 to 9 scams, so the windows run to the end of the data. **The windows overlap
  with each other and with the development test.** Only the pages before 19 October are new;
  the report shows them separately.
- **Thresholds.** `choose_thresholds` (scam loss 2%, brand-sign loss 0, casino error 0.5%) on the
  out-of-fold scores of the training part (the 5 S3 inner folds). The thresholds are then fixed and
  applied to the window.
- **Candidates.**
  - S3: the production recipe, fitted again (feature version 2, text 1,500 characters). On the
    70% cut its test scores equal the production-recipe predictions, and its routes are equal.
  - Full text: the character n-gram model alone (char_wb 3 to 5, hashed 2^20, TF-IDF, logistic
    regression C=4, balanced). Its input is title + description + the first 20,000 characters.
  - Hybrid: the drop and drop_brand limits of the full-text model, then the S3 casino limit
    on the pages that are not dropped.
- **False block**: a casino auto-label on a page that is not casino. **Missed scam**: a scam that
  is dropped. A scam with a casino auto-label is also a false block.
- **Intervals**: 2,000 bootstrap samples of whole groups in the window, the thresholds fixed.

### Results at fixed thresholds (thresholds from the training part only)

| Cut | Training pages (scams) | Window pages (scams, brand sign) | S3: LLM / missed / false blocks | Full text: LLM / missed / false blocks | Hybrid: LLM / missed / false blocks |
| --- | --- | --- | --- | --- | --- |
| 40%, 27 Sep | 3,237 (119) | 3,056 (57, 17) | 17.0% / 4 (1 brand) / 2 | 39.4% / 0 / **9** (7 are scams) | 39.6% / 0 / 2 |
| 50%, 4 Oct | 4,046 (132) | 2,757 (55, 16) | 24.1% / 5 / 1 | 33.6% / 0 / 3 (1 scam) | 33.7% / 0 / 1 |
| 60%, 13 Oct | 4,855 (162) | 2,302 (51, 16) | 25.7% / 4 (1 brand) / 2 | 31.5% / 1 / 3 (1 scam) | 31.4% / 1 / 2 |
| 70%, 19 Oct (development test) | 5,665 (196) | 1,896 (39, 8) | 35.9% / 1 / 3 | 23.2% / 1 / 4 (1 scam) | 23.2% / 1 / 3 |

Only the window pages before 19 October (not in the development test):

| Cut | Pages (scams) | S3: LLM / missed / false blocks | Full text | Hybrid |
| --- | --- | --- | --- | --- |
| 40% | 1,120 (15) | 14.6% / 1 / 0 | 31.1% / 0 / 1 | 31.3% / 0 / 0 |
| 50% | 825 (13) | 22.6% / 1 / 0 | 26.2% / 0 / 0 | 26.2% / 0 / 0 |
| 60% | 393 (9) | 24.9% / 0 / 0 | 27.7% / 0 / 0 | 27.5% / 0 / 0 |

Paired differences against S3, 95% intervals:

| Cut | Full text − S3: LLM points / missed / false blocks | Hybrid − S3: LLM points / missed / false blocks |
| --- | --- | --- |
| 40% | +20.7 to +24.3 / −8 to −1 / +1 to +13 | +20.9 to +24.5 / −8 to −1 / 0 to 0 |
| 50% | +7.9 to +11.1 / −10 to −1 / 0 to +5 | +7.9 to +11.1 / −10 to −1 / 0 to 0 |
| 60% | +4.0 to +7.6 / −8 to +1 / −2 to +4 | +4.0 to +7.5 / −8 to +1 / 0 to 0 |
| 70% | −15.4 to −10.1 / −3 to +3 / −2 to +5 | −15.4 to −10.2 / −3 to +3 / 0 to 0 |

### Threshold-selected trade-offs (thresholds chosen on the window: not possible in live use)

These numbers show the ranking only. Each one uses a drop limit chosen on the evaluation
window itself.

LLM share at k scams missed (one drop limit; fixed casino decisions):

| Cut | Model | k = 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40% | S3 | 71.6% | 65.5% | 48.8% | 36.9% | 22.0% | 14.5% |
| 40% | hybrid | 51.2% | 43.5% | 36.2% | 32.1% | 30.4% | 24.2% |
| 50% | S3 | 58.9% | 40.2% | 31.7% | 29.7% | 24.1% | 14.7% |
| 50% | hybrid | 57.1% | 40.0% | 32.0% | 31.5% | 27.4% | 19.4% |
| 60% | S3 | 89.9% | 56.8% | 35.9% | 34.3% | 19.3% | 18.4% |
| 60% | hybrid | 61.6% | 38.8% | 36.1% | 32.0% | 27.5% | 21.2% |
| 70% | S3 | 47.2% | 46.7% | 36.2% | 31.1% | 27.3% | 20.6% |
| 70% | hybrid | 24.6% | 20.0% | 19.4% | 16.8% | 16.5% | 14.3% |

Best LLM share with at most 1 scam missed (drop and casino limits both chosen on the window):
S3 42.7%, 31.6%, 31.5%, 34.2%; full text 24.4%, 27.2%, 25.9%, 15.4% (cuts 40% to 70%).

### Where the result breaks

1. **At fixed thresholds, the two models choose different operating points.** The full-text drop
   limit is stable: 0.927, 0.916, 0.917, 0.914. The S3 drop limit rises with the training data:
   0.99851, 0.99920, 0.99979, 0.99997. On the earlier cuts, the S3 limit is too loose. S3 then
   drops more pages, but misses 4 or 5 scams (7% to 9% of the scams; the design target is 2%).
   The full-text model keeps the target (0 or 1 missed) and pays with more LLM calls.
2. **The ranking holds; the saving does not.** With thresholds chosen on the window, the full-text
   model needs less or the same LLM share as S3 at 0 to 1 scams missed on all 4 cuts (the same
   on the 50% cut). At 4 or 5 missed,
   S3 is cheaper on the 3 earlier cuts. So the full-text model is better only in the low-loss
   region, and its fixed thresholds do not turn that into a saving.
3. **The 70% cut is the best case.** There, the full-text drop limit drops 395 legit pages that
   S3 sends to the LLM. On the earlier cuts, the change goes the other way (S3 drop → full text
   LLM: 758, 380 and 266 legit pages).

### The hybrid

- **False blocks.** The full-text model alone auto-labels as casino 9, 3, 3 and 4 pages that are
  not casino; 7, 1, 1 and 1 of them are scams. Its casino limit is at the 0.5 floor on 3 cuts. The
  hybrid has exactly the false blocks of S3 on every cut (2, 1, 2, 3; interval 0 to 0). It sends
  no scam to the casino label. So the hybrid removes the extra false block of Phase 1.
- **The scam that the full-text model missed in Phase 1** (an `other_scam` page with a Sonnet
  label, first scanned on 20 October). The hybrid drops it too on the 60% and 70% cuts, because
  the drop decision comes from the full-text model (P(legit) 0.921 and 0.924, limit 0.917 and
  0.914). On the 40% and 50% cuts, the hybrid sends it to the LLM and S3 drops it.
- **Route changes against S3, scams only** (all cuts): most are `other_scam` pages with a Sonnet
  label that S3 drops and the hybrid sends to the LLM (4, 5, 4 and 1; on the 60% cut, one of
  them is a human-verified lookalike). The hybrid drops scams
  that S3 keeps: 0, 0, 1 and 1. On the 60% cut, S3 drops a human-verified lookalike scam; the
  hybrid sends it to the LLM.

### Recommendation

- **Lock no candidate.** Production S3 stays. The full-text model and the hybrid do not give
  a saving at fixed thresholds on comparable errors.
- **The five-fold mmBERT-small run is not justified now.** The problem is the threshold transfer
  between time periods, not the ranking: the cheap full-text model already ranks better than S3 on
  all cuts. A five-fold run (about 10 hours) on one cut cannot test the transfer. A test on 4 cuts
  needs about 40 hours of Dev Box CPU.
- **A risk for production S3.** On the earlier cuts, the S3 thresholds miss 3.5 to 4.5 times more
  scams than the design target. The production thresholds come from more data, and the 70% cut was
  within the target. Check this on the gap pages and the holdout.
- **Next, when the credit is back:** the gap backfill on the Pi, then the fixed-threshold check
  on the gap pages. A cheap next research run (minutes of CPU) can test threshold rules that
  transfer between time periods, on the same 4 cuts.

## Phase 2, run 2: the frozen five-model gap evaluation (9 December 2026)

Scripts: `gap.py` (freeze, replay, export, score, eval), `gap_standalone.py`, `audit_input.py`,
`route_diag.py`, `b_counts.py`. Results in `data/research/bert/results/`: `gap-replay.json`,
`gap-eval.json`, `gap-standalone.json`, `audit-input.json`, `route-diag.json`, `b-counts.json`
(not published). Production S3 did not change. The prospective holdout stays sealed.

### Summary

| Configuration | LLM calls (share) | LLM calls saved per 1,000 pages vs S3 | Scams decided without the LLM (missed) | Newly missed vs S3 | Recovered vs S3 | False casino decisions |
| --- | --- | --- | --- | --- | --- | --- |
| S3 (frozen October model) | 1,117 (34.9%) | 0 | 5 of 47 (2 brand rule) | – | – | 3 |
| Cascade (S3, then BERT on the S3 LLM pages) | 933 (29.1%) | **+57.4** | 7 of 47 (3 brand rule) | 2 | 0 | 3 |
| Average ((S3 + BERT) / 2) | 1,241 (38.7%) | **−38.7** | 3 of 47 (0 brand rule) | 1 | 3 | 3 |

3,204 eligible gap pages, 47 scams in 47 campaigns (7 phishing campaigns), 361 casino pages.
BERT = the geometric mean of the 5 rebuilt mmBERT-base fold models. Thresholds: October, frozen.

Paired differences, 95% intervals (2,000 bootstrap samples of whole groups, thresholds fixed):

| Difference | LLM share (points) | Scams missed | False casino |
| --- | --- | --- | --- |
| cascade − S3 | −8.5 to −3.9 | 0 to +5 | 0 to 0 |
| average − S3 | +0.3 to +6.8 | −6 to +2 | −3 to +3 |

**Neither ensemble configuration is a candidate.**

- The cascade saves 57 LLM calls per 1,000 pages. It drops 2 scams that S3 sends to the LLM:
  one brand-rule phishing page and one lookalike page. A lost brand-rule scam breaks the design
  rule (0 brand-rule scams lost).
- The average recovers 3 scams that S3 drops, but it costs 39 more LLM calls per 1,000 pages.
- 47 scams in 47 campaigns cannot separate the options. The scam intervals include 0 for
  both configurations. Only the LLM share differences are clear.
- **Do not spend the holdout on the ensemble.** Keep it for the locked single-model candidate.
  There is no five-model Pi benchmark: the ensemble is a research benchmark only.

**A risk for S3.** The frozen S3 drops 5 of 47 scams (10.6%; 4 of the 7 lookalike pages).
The design target is 2%. Phase 2, run 1 found the same pattern on the earlier cuts. The frozen
S3 is the research model fitted on the October time-train pages, not the production model. The
production thresholds come from more data, so this check does not measure production directly.

### The frozen configuration and the October replay

- `FROZEN-gap.json` was written before any gap page was read. It holds the thresholds, the
  routing rule and the SHA-256 of the inputs and scripts.
- The October fold models were not saved. They were trained again (`finetune.py --tag rebuild
  --save`). They were accepted only if the rebuilt October probabilities give the same routes.
- **The replay is an exact match.** Maximum probability difference 0.0 (out-of-fold and time
  test). The thresholds are equal. Route changes: 0 for S3, 0 for the cascade, 0 for the average.

| Configuration (October time test) | LLM pages (share) | Scams dropped | Casino auto (wrong) |
| --- | --- | --- | --- |
| S3 | 681 (35.9%) | 1 | 141 (3) |
| Cascade | 596 (31.4%) | 1 | 142 (3) |
| Average | 669 (35.3%) | 0 | 141 (2) |

- Rebuilt fold models, time-test scam AP: 0.495, 0.553, 0.683, 0.524, 0.651 (folds 0 to 4).
  Each checkpoint is 1.2 GB.
- Before the gap scoring, each saved model was checked on 32 time-test pages against its own
  rebuild probabilities: maximum difference 1.2e-7. S3 gave the October time-test scores again
  (maximum difference 0.0).
- Gap scoring: 0.286 s/page for each fold model on the Dev Box (8 threads), so about 1.4 s/page
  for the five-model mean.

### Coverage and eligibility

| Item | Value |
| --- | --- |
| Store | Pi backfill store, copied with `sqlite3.backup` (integrity check ok) |
| Window | 2026-11-23 02:00 to 2026-12-08 00:00 (UTC), 358 one-hour search windows |
| Windows searched | 358 of 358; open jobs 0; verdict errors 0 |
| Sites | benign 3,781; filtered 3,359; scam 732; unsure 191 |
| Labels | benign 2,889; parked 1,058; gambling 669; other_scam 38; phishing 16; lookalike 9; unsure 193 |
| first_scan | 2026-11-23 02:07 to 2026-12-07 23:55 (no holdout page) |
| New pages in the window | 3,781 (3,776 from the random language search) |
| In a group seen before the window | 572 (removed) |
| **Eligible** | **3,204** |

Eligible pages by label and labeler: legit/benign Haiku 1,528, Sonnet 679; legit/parked Haiku
504, Sonnet 85; casino Haiku 235, Sonnet 126; scams (all Sonnet) phishing 7, lookalike 7,
other_scam 33. 650 legitimate pages have the brand rule.

Deviations and limits:

- **All 358 windows.** The Phase 2, run 1 plan estimated the label cost (about $2) at the
  sampling rate of the random run. The gap backfill searched all 358 one-hour windows. So the
  gap has about 250 new pages a day. The October data has about 40 to 170 a day.
- **A hole before the gap.** The October stores have only 12 pages with first_scan from 20 to
  23 November (43 to 167 a day in the two weeks before). The gap starts at 23 November 02:00. So 20 to 22
  November is almost empty in both data sets.
- **The labels are LLM labels.** All 47 scams have a Sonnet label. Most legitimate pages have a
  Haiku label only. So the gap measures agreement with the Trawler labeler, not accuracy.
- The Pi backfill paused once on empty API credit (312 of 358 windows). It continued
  automatically after the credit was added. No window was lost.

### Standalone single models on the gap pages (development diagnostic)

Each fold model alone, argmax of the 3 probabilities, no thresholds and no LLM
(`gap_standalone.py`). Fold 4 has the best validation scam AP (development data only), so it
is the "strongest existing single checkpoint".

| Model | Scams caught (of 47) | Phishing (of 7) | Lookalike (of 7) | Other scam (of 33) | False scam on legit (login/payment, of 591) | False casino | Casino missed (of 361) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fold 0 | 9 | 1 | 0 | 8 | 2 (0) | 1 | 5 |
| fold 1 | 18 | 2 | 0 | 16 | 7 (1) | 35 | 2 |
| fold 2 | 23 | 1 | 0 | 22 | 9 (0) | 25 | 3 |
| fold 3 | 11 | 1 | 0 | 10 | 4 (1) | 2 | 8 |
| **fold 4** | **25** | **3** | **0** | **22** | **15 (3)** | **31** | **4** |
| five-model mean | 17 | 2 | 0 | 15 | 3 (0) | 26 | 2 |
| S3 (for reference) | 27 | 2 | 0 | 25 | 6 (1) | 7 | 2 |

- **The best single checkpoint is far from Sonnet.** It agrees with Sonnet on 25 of 47 scams.
  It finds 3 of 7 phishing pages and 0 of 7 lookalike pages.
- **The training variance is large.** The same recipe on 80% of the same data gives 9 to 25
  caught scams. A single-model comparison therefore needs several seeds per arm.
- **Casino against parked.** Most false casino decisions are pages that Sonnet labelled
  `parked` (29 of 31 for fold 4). This is a label boundary to check, not only a model error.

### Truncation audit: pooled single-model development predictions

The audit uses the October development pages (7,561). The time-train pages get their
out-of-fold scores. The time-test pages get fold 4. Decision = argmax. These are pooled
predictions of several fold models, not one deployable checkpoint.

| | Missed scams | Correct scams | False scam on legit | Correct legit |
| --- | --- | --- | --- | --- |
| Pages | 113 | 122 | 38 | 6,260 |
| Median tokens of the `plain` input | 878 | 491 | 360 | 546 |
| Cut at 512 tokens | 70 | 59 | 15 | 3,165 |
| Median part of the body seen | 0.51 | 1.0 | 1.0 | 0.93 |
| Brand line in the head | 34 | 7 | 18 | 164 |
| Form line in the head | 74 | 60 | 14 | 2,691 |
| Call-to-act text seen / present | 56 / 72 | 53 / 59 | 16 / 17 | 4,057 / 4,846 |
| Sensitive words seen / present | 14 / 16 | 3 / 3 | 4 / 5 | 796 / 951 |

Missed scams by type:

| Missed | Pages | Median tokens | Cut at 512 | Brand line | Form | Body shorter than 200 characters |
| --- | --- | --- | --- | --- | --- | --- |
| Phishing | 33 of 43 | 228 | 9 | 21 | 23 | 14 |
| Lookalike | 26 of 53 | 718 | 16 | 12 | 14 | 6 |
| Other scam | 54 of 139 | 1,400 | 45 | 1 | 37 | 3 |

- **Phishing misses are not a truncation problem.** The pages are short. The brand line and the
  form are in the input. The model sees them and still says legit (median P(scam) 0.013).
  The likely causes: few phishing examples (43 pages) and no grounding of brand against domain.
- **Other-scam misses are long pages.** 45 of 54 are cut, and the model sees about half of the
  body. Here a better body selection can help.
- Removing repeated and short lines moves only 5 more scams into 512 tokens (106 to 111).

Anonymized examples (names, hosts, numbers and products removed):

1. *Missed phishing, P(scam) 0.02.* A bank login copy in another EU language. Title "My [BRAND]
   Banking", brand line "name in hostname", one username field, 126 tokens. Nothing is cut.
2. *Missed phishing, P(scam) 0.23.* A Hungarian utility bill payment page. The brand, an invoice
   number, an amount due and "pay online by card" are all in the input (301 tokens).
3. *Missed other scam, P(scam) 0.13.* A health product order page with a countdown timer and a
   name + phone form. The timer digits fill much of the 512 tokens; the claims are cut.
4. *Missed other scam, P(scam) 0.01.* An "AI trading assistant" page. A phone country-code list
   (about 200 lines) fills the end of the input. The sign-up promise is mostly cut.
5. *False scam, P(scam) 0.97.* A parked brand-named host with the text "Cannot GET /" only.
6. *False scam, P(scam) 0.995.* A small Hungarian cosmetics shop with a newsletter form.

### Fields available on the Pi at inference time but not in `plain`

- Form target hosts (not only "same site / other site").
- Outside link hosts with counts.
- Site facts: domain age, certificate issuer and age, shared hosting, server country, ASN,
  redirect chain, Google Translate origin.
- Trust signs: policy links, own e-mail domain, cookie notice or consent script, captcha,
  og:image, meta keywords and author, video, header and footer links.
- Better input labels: the parser keeps one label per input and prefers `name` over placeholder,
  autocomplete or aria-label.
- Image alt text (not parsed now). Heading, button and list structure (as Markdown).
- The screenshot. **Sonnet gets it** (`ev.screenshot` in `trawler/llm/verifier.py`). BERT does not.

The paper (Le, Hoang, Nguyen-Vinh, *Discover Computing* 29:684, 2026,
doi:10.1007/s10791-026-10641-9) uses Markdown from HTML, meta title, description, keywords and
author first, image alt text, no link targets, `{url} [SEP] {content}`, 512 tokens. Its
ablations: 512 against 2,048 tokens 97.40 against 97.35; Markdown against plain text 97.40
against 96.95; URL only 94.48, content only 94.45, both 97.40. Its false negatives are copied
brand pages, fake shops and sparse redirect pages. The authors say that a brand-to-domain
mapping needs outside knowledge. Phase 1 found that the S3 facts as words did not help
(`facts` OOF AP 0.616 against 0.688 for `plain`).

### Referral diagnostic (development data, no LLM call)

The same pooled predictions. "Least sure" sends the pages with the lowest top-class
probability to the LLM.

| Referral rate | Pages referred | Local misses: scams (phishing) | Errors sent for review: missed scams + false scams | Errors corrected by the reviewer |
| --- | --- | --- | --- | --- |
| 1% | 76 | 99 (30) | 14 + 18 | not measured |
| 5% | 378 | 58 (19) | 55 + 34 | not measured |
| 10% | 756 | 36 (12) | 77 + 35 | not measured |

- The missed phishing pages are confident. Median top-class probability 0.987 (0.537 to 1.0).
  The worst one ranks at the 61st percentile of uncertainty.
- A scam-risk rule (highest P(scam) among the pages not decided as scam) refers 6, 19 and 21
  missed phishing pages at 1%, 5% and 10%. It sends no local false scam for review.
- "Corrected by the reviewer" cannot be measured here. Most scam labels are Sonnet labels, so
  Sonnet agrees with them by construction. Measure it on human-labelled pages only.

### Training data for B: what the new pages add

`b_counts.py`. The evaluation groups are reserved first (random pages from the cut, groups not
seen before the cut). B adds the gap pages before the cut in other groups.

Old data (A): 8,093 pages, 342 scams. Phishing 78 pages in 45 campaigns; lookalike 78 in 47;
other 186. 1,131 legitimate login or payment pages; 24 have a pack brand; 12 have the brand of
a phishing page. Scam labels: human 98, Sonnet 244. Phishing language: hu 41, en 12, sl 7, others.

| Cut | Evaluation pages (scams, phishing campaigns) | B adds: pages | B adds: scams | B adds: phishing pages (campaigns) | B adds: same-brand legit login/payment |
| --- | --- | --- | --- | --- | --- |
| 2026-11-28 | 1,931 (27, 4) | 1,304 | 27 | 9 (4) | 0 |
| 2026-12-01 | 1,455 (20, 3) | 1,933 | 36 | 12 (6) | 0 |
| 2026-12-03 | 1,039 (14, 2) | 2,426 | 42 | 13 (7) | 0 |

All B scams have a Sonnet label. Nearly all are Hungarian. At the 1 December cut, B adds 4
phishing brands.

**B is too small to test.** It adds at most 6 or 7 new phishing campaigns, against 45 in A,
and no legitimate login/payment page of the same brands. The evaluation set left after the cut
has only 2 to 4 phishing campaigns. An A/B difference on phishing recall cannot be seen with
these numbers.

### Proposed next experiment: one BERT checkpoint (for review, not started)

Goal: one local checkpoint, one inference pass per page on the Pi (8 GB). Standalone
classification at the level of Sonnet (`claude-sonnet-5-5`), at low cost per 1,000 pages.
The place of BERT relative to S3 is decided later.

**Arms.** The 512-token budget, the backbone (mmBERT-base), the recipe and the weights stay fixed.

| Arm | Training data | Input | Compared with |
| --- | --- | --- | --- |
| A | Old data | `plain` | – |
| B | A + eligible new Hungarian campaigns | `plain` | A |
| **C1** (priority) | as B | `plain` + a compact evidence line: claimed brand, registered domain, form destination; each as *official domain of the brand*, *known authorized third party* or *unknown*. A domain not in the country pack stays *unknown*. | B |
| C2 | as B | B's head lines unchanged; a new body selection only: keep headings, calls to act and the text around forms; collapse repeated blocks (for example phone country-code lists) | B |

**Recommended order, because B is small:** run **C1 against A on the existing data now**, while
the collection continues. Run B, then C1 and C2 against B, when the new data has enough
phishing campaigns (about 20 new campaigns, and same-brand legitimate login/payment pages).

**Common evaluation set (C1 against A).**

- Training: the time-train pages (first_scan before 19 October 2026, 5,665 pages).
- Evaluation: the October time test (1,896 pages, 39 scams, 3 phishing campaigns) and the
  eligible gap pages (3,204 pages, 47 scams, 7 phishing campaigns). All are random pages in
  groups with no training page. Together: 5,100 pages, 86 scams, 10 phishing campaigns.
- A second phishing set, for recall only: the brand-search pages after 19 October in groups
  without a training page (22 phishing pages in 16 groups, 18 lookalike pages). They are not
  random pages, so they give no false-alarm rate. Their overlap with the time-test groups must
  be checked first.
- The checkpoint is chosen on validation groups from the training part only. The holdout stays
  sealed.

**Metrics, standalone first.**

1. Phishing recall (pages and campaigns), and brand-rule scam recall.
2. False scam decisions on legitimate login/payment pages (591 in the gap, plus the time test).
3. All scams missed, by type; false scam and false casino by category.
4. Then the referral view at 1%, 5% and 10%, as three separate counts: local misses, errors
   sent for review, and errors corrected by the reviewer (human-labelled pages only).
5. LLM calls saved per 1,000 pages: a separate pipeline metric.

**Seeds.** 3 seeds for each arm, because one recipe already gives 9 to 25 caught scams on the
gap. Report each seed and the mean. Paired group bootstrap for the differences.

**The later standalone comparison with Sonnet.**

- One fixed checkpoint, locked before the comparison. Record its file hash.
- Record the evidence of each model: BERT gets the text input only (512 tokens). Sonnet gets the
  page evidence **and the screenshot**.
- Record the decision of each model on each page.
- Show two claims apart: (a) agreement with Sonnet, on Sonnet-labelled pages; (b) accuracy on
  independent labels, starting with the held-out human-verified pages.
- **Proposed practical-equivalence margin** (to agree before the final evaluation): the single
  model is equivalent if the upper 95% bound of (BERT − Sonnet) is at most +2 points of missed
  scams, at most +1 missed brand-phishing campaign in 20, and at most +0.5 points of false scam
  on legitimate login/payment pages. With about 10 phishing campaigns, the intervals will be
  much wider than these margins. In that case the report will say "not decided".

**Runtime estimates (Dev Box CPU, one run at a time).**

| Item | Estimate |
| --- | --- |
| One mmBERT-base training on the time-train pages (2 epochs, 512 tokens) | about 3 to 4.5 hours (one fold run alone, on about 80% of these pages: 2.8 hours) |
| C1 against A, 3 seeds each | about 18 to 27 hours |
| B, C1 and C2 on the larger data, 3 seeds each | about 30 to 40 hours |
| Scoring the 5,100 evaluation pages, one model | about 25 minutes (0.29 s/page) |
| C1 evidence line (pack lookup, no network) | under 1 ms per page |
| Pi latency and memory, one model | to measure: the checkpoint is 1.2 GB (fp32). Expect about 2 GB of memory and roughly 1 to 2 s/page on the Pi CPU (estimate, not measured). |

### Recommendation

- **Lock no ensemble candidate.** The cascade loses a brand-rule phishing page. The average costs
  more LLM calls. 47 scams cannot separate them from S3.
- **Keep the holdout sealed** for the locked single-model candidate.
- **No five-model Pi benchmark.** Keep the five rebuilt checkpoints until this report is
  reviewed, then delete them with the other research data.
- **Next (after review):** C1 against A on the existing data, 3 seeds each. B, C1 and C2 against
  B when the collection gives about 20 new phishing campaigns.
- **Check the S3 scam loss** on the production model: the frozen S3 missed 10.6% of the gap scams
  against a 2% target.

## Phase 2, run 3: single model, C1 against A (pre-check, 9 December 2026)

The five-model ensemble experiment is closed. It stays a research benchmark. The checkpoint and
score hashes are in `FROZEN-gap-ckpts.json`. There is no five-model Pi benchmark. Production S3 did
not change. The holdout stays sealed. Scripts: `c1.py`, `prod_s3.py`, `pair.py` (ready, not run).
Results: `c1-coverage.json`, `prod-s3-gap.json`.

### Status: the six training runs did not start

The historical snapshots do not exercise the main part of C1. The coverage is reported first, as
agreed.

### The C1 evidence and the brand pack

- **Built at scoring time only.** Hostname, the registered domain of the site record, the saved
  page (title, description, text, form action hosts) and the pack. No label, labeler verdict or
  later scan. Every page has a registered domain. 4 of 11,297 pages have no saved page; their form
  value is "unknown".
- **Pack version (fixed).** `trawler/packs/hu/pack.yaml` SHA-256 `78f3245f…f11f`,
  `brands.yaml` SHA-256 `0aebac9c…a54e`, last changed 30 November 2026. The files are not in git
  (the repository has no commit). 30 brands, 83 brand domains, 47 title phrases, 15 international
  brand names (no domains). The file says: "the domain lists come from memory and are NOT
  verified". The pack has **no list of authorized third parties**. In `c1.py`, "third party" means
  a domain of another pack brand (for example a payment provider).
- **Provenance risk.** The pack title phrases were tuned on backfill brand scams on 23 November
  (pack comment). The last change (30 November) is inside the gap period. Some gap campaigns may
  have influenced the pack.

### Coverage (all 11,297 pages: October data and eligible gap pages)

| Pages | n | Brand claim found | Domain: official | Domain: third party | Form sends to: official / third party / unknown (other host or no saved page) |
| --- | --- | --- | --- | --- | --- |
| Phishing | 85 | 77 | 0 | 0 | 1 / 0 / 4 |
| Lookalike | 85 | 60 | 0 | 0 | 1 / 0 / 2 |
| Other scam | 219 | 88 (87 international names in the title) | 0 | 0 | 0 / 0 / 1 |
| Legit login/payment | 1,722 | 97 | 0 | 0 | 0 / 0 / 39 |
| Legit other | 7,753 | 622 | 0 | 0 | 0 / 0 / 253 |
| Casino | 1,433 | 69 | 0 | 0 | 0 / 0 / 4 |

- **The domain relation has one value.** No labelled page is on an official or third-party
  domain. The collector never lists the brand domains (they are on the allowlist), so the
  legitimate brand pages are not in the data. "Unknown" is the only value when a brand is claimed.
- **The form destination is almost always "same site or not stated".** Most forms send by script
  or to a relative address. 2 scam forms post to an official brand domain.
- **So C1 reduces to a brand-claim line.** Against the brand line of A, it adds a brand claim from
  the text or an international name, and it names the brand of a title claim.

Where the C1 line differs from what A already shows (scam pages of the evaluation sets):

| Set | Phishing: pages with new information | Lookalike | Other scam |
| --- | --- | --- | --- |
| October time test | 2 of 3 | 2 of 2 | 0 of 34 |
| Gap | 2 of 7 | 1 of 7 | 1 of 33 |
| Brand search (separate, not random) | 24 of 35 | 8 of 25 | 38 of 47 |

Legitimate login/payment pages that claim a brand that phishing pages also claim: time test 10,
gap 32, brand search 5. Most of them name the brand in the text only (for example a shop that
names its card payment provider). They are not the brand's own login pages. With 42 pages in the
random sets, the false-alarm result on this group would be weak but not empty.

Independent human labels outside training: time test 14 pages (7 scams), brand search 43 pages
(38 scams), gap 0. A Sonnet comparison on independent labels is possible only on these pages.

### Expected value of the six runs

- On the random evaluation pages, the C1 line can change the input of at most 4 phishing and
  3 lookalike pages against A. A paired difference of a few pages is inside the seed noise.
- The six runs cost about 13 to 17 hours of Dev Box CPU (two runs at a time, 4 threads each).
- `pair.py` is ready. It keeps the pairs tight: the same training pages, validation groups,
  initial weights and batches (built from the `plain` token lengths). Only the evidence line
  differs. Run A of seed s must give the stored `finetune.py` run of seed s again.

### Production S3 on the gap pages

The comparison is valid. `hu-2026-11.zip` has the SHA-256 of `model_index.json`. Its card
describes the 8,093 October pages (last first_scan 23 November 02:14). The October stores were last
written at 10:38 UTC on 27 November, before the model was created (14:45 UTC). No gap page,
hostname or group is in the October stores.

| Model (classifier stage only, no kit memory) | LLM share | Scams dropped (of 47) | Lookalike dropped (of 7) | Brand-rule scams dropped | False casino |
| --- | --- | --- | --- | --- | --- |
| Production S3 (hu-2026-11, its own thresholds) | 20.5% | 5 | 4 | 0 | 1 |
| Frozen October research copy | 34.9% | 5 | 4 | 2 | 3 |

- Production S3 also misses 10.6% of the gap scams (target 2%). The two models drop 3 of the
  same scams (2 of them lookalike pages).
- It drops no brand-rule scam. The lost lookalike pages have no brand sign.
- Standalone (argmax), production S3 agrees with Sonnet on 36 of 47 gap scams. It has 8 false
  scam decisions on legitimate pages.

## Phase 2, run 4: C2 input check, collection plan, ensemble close-out (9 December 2026)

C1 is closed on the current snapshots (run 3). The brand-claim-only C1 run is skipped. The
operational baseline is production S3 (`hu-2026-11`). The holdout stays sealed. Scripts: `c2.py`,
`pair.py` (arms A, C1, C2), `pair_eval.py` (ready, not run), `summarize.py`. Results:
`summary/c2-input-check.json`.

### Summary

**C2 stops after the input check.** On long other-scam pages, C2 brings more relevant lines
into view (median 7 → 13). It does not bring more of the page into view (median share of the
distinct text: 26.3% → 26.0%). It shows relevant lines in place of other lines. It does the same
on long legitimate pages. C2 passed the two relevant-line rules (R1, R2) and failed the
text-coverage rule (R3), so the six training runs did not start. **Its effect on classification is
not measured.** C2 is deferred, not rejected.

### Method

- **C2 input.** The head lines of A unchanged. The body comes from the whole saved page, parsed
  again with a role for each line: heading, button or submit value, form field line or label,
  call to act, sensitive data. Repeated lines are removed. Runs of 8 or more short lines keep
  3 lines and a marker. If the result is too long: role lines and their neighbours first (up to
  60% of the budget), then the other lines from the top. The same tokenizer and 512 tokens as A.
  All of it comes from the saved page at scoring time.
- **"Long"** = A's tokenized `plain` input is longer than 512 tokens. This was fixed before any
  check.
- **The decision rule, fixed before the check** (`c2.py`), on the long other-scam pages of the
  October data:
  - R1: C2 shows a relevant line that A does not show, on at least 50% of the pages;
  - R2: there are more newly shown relevant lines than hidden ones, on at least 60% of the pages;
  - R3: the median share of the distinct body text in view rises by at least 10 points.
- A line counts as "in view" only if all of it is inside the 512 tokens.

### Results

| Pages (long) | n | A tokens (median) | Distinct text in view: A → C2 | Relevant lines in view: A → C2 (median) | Pages with a new relevant line | Net gain / net loss |
| --- | --- | --- | --- | --- | --- | --- |
| October other scam | 96 | 1,432 | 26.3% → 26.0% | 7 → 13 | 91 | 80 / 12 |
| October phishing | 28 | 1,037 | 25.8% → 25.9% | 9 → 9 | 17 | 14 / 4 |
| October lookalike | 35 | 1,151 | 26.5% → 25.9% | 8 → 9 | 21 | 16 / 9 |
| October legit login/payment | 400 | 1,541 | 16.3% → 16.8% | 8 → 12 | 370 | 294 / 77 |
| October legit other | 2,928 | 1,454 | 20.2% → 20.3% | 6 → 11 | 2,722 | 2,375 / 343 |
| October casino | 1,054 | 1,441 | 7.2% → 6.7% | 5 → 8 | 975 | 814 / 163 |
| Gap other scam | 27 | 1,499 | 17.0% → 17.5% | 8 → 12 | 24 | 23 / 1 |
| Gap legit, login/payment and other | 1,532 | about 1,500 | about 15% → 14% | 6 to 8 → 11 to 13 | 1,419 | 1,214 / 197 |

Decision rule: R1 94.8% (pass), R2 83.3% (pass), **R3 −0.8 points (fail)**. Result: stop.

What C2 brings into view (long other-scam pages, October; pages with the item: present / in view
for A / in view for C2):

| Item | Present | A | C2 |
| --- | --- | --- | --- |
| Call to act | 81 | 60 | 71 |
| Sensitive data words | 22 | 1 | 9 |
| Form field line or label | 52 | 29 | 37 |
| Button text | 76 | 47 | 62 |
| Heading | 95 | 92 | 93 |
| Pack brand name | 13 | 4 | 3 |

- **The gain is not specific to scams.** Long legitimate pages get the same exchange (relevant
  lines 6 → 11, a net gain on 81% of the pages). The model would see more form and button text on
  both sides.
- **What C2 hides.** 74% of the lines that C2 hides on long other-scam pages are collapsed
  repeats (menus, digit runs, country-code lists). The rest are description lines that no longer
  fit.
- **Phishing and lookalike pages change little.** Most of them are short, so A already sees all
  of the text.

Anonymized examples (product names, hosts and numbers removed):

1. *An "AI trading education" page.* A sees the menu, the claims and the topic list, then stops.
   C2 replaces the topic descriptions with "…" and brings in "apply now", the consent text and the
   first name field. A real recovery of the form.
2. *A shoe shop sale page (labelled other scam).* C2 collapses a repeated product grid and brings
   in the newsletter form and the footer policy links. More lines, but not more scam evidence.
3. *A product order page with fake reviews.* A and C2 see almost the same text. C2 drops two
   rating lines and the feature descriptions after the headings. A rearrangement.

### Production S3 as the operational baseline

From run 3: on the gap pages, production S3 sends 20.5% of the pages to the LLM. It drops 5 of 47
scams (4 of 7 lookalike pages) and no brand-rule scam. It has 1 false casino decision. The October
time test is training data for production S3, so an October comparison must use the frozen
research copy. `pair_eval.py` holds the comparison at matched misses and false blocks for later
runs.

### Independent human labels (no new review)

| Set | Human-labelled pages (scams) | Screenshot saved | Sonnet verdict stored | Sonnet = human | A (stored seeds 1, 2, 3) = human | A scams caught |
| --- | --- | --- | --- | --- | --- | --- |
| October time test | 14 (7) | 13 | 7 | 7 of 7 | 6, 5, 6 of 14 | 1, 0, 1 of 7 |
| Brand search | 43 (38) | 39 | 42 | 42 of 42 | no stored scores | – |

- These pages do not support a claim of Sonnet parity. They are few. The human review checked
  pages after the LLM pipeline had labelled them. If the reviewer saw the LLM verdict, these labels
  are not fully independent of Sonnet.
- Sonnet sees the screenshot (`ev.screenshot` in `trawler/llm/verifier.py`). BERT sees only the
  text input.

### Targeted collection (proposal, nothing enabled)

`COLLECTION-PLAN.md`: three streams kept apart (brand campaigns, official-domain controls,
third-party flows), a record for each authorized third-party relationship (source, verification
date, scope), only pages before the holdout start, a separate research store on the Pi. Estimated
API cost about $5 to $10, at most $15. Expected yield: perhaps 5 to 15 new phishing campaigns,
probably fewer than 20. The normal Pi collection continues unchanged.

### Ensemble close-out

- `FROZEN-gap-ckpts.json`: SHA-256 of the five checkpoints and the gap scores, the code hashes,
  the library versions, the training configuration and the replay result (exact match).
- The hashes verify a checkpoint. They cannot restore it. The weights exist only on the Dev Box;
  they are not archived. Deletion waits for the user's decision on the archive.
- The gap data stays under the existing retention plan while the single-model work needs it.

### Recommendation

- **Defer C2.** It passed R1 and R2 and failed R3: it shows more relevant lines but not more
  of the page, and the gain in relevant lines is the same on legitimate pages. No classification
  result exists for C2.
- **The limit is labelled data, not the input form.** The next useful step is the targeted
  collection (after approval of the Pi change and the cost), then A against B on more campaigns.
- **While collection runs:** a diagnostic of the lookalike pages that production S3 drops (4 of 7
  gap lookalike pages, no brand sign), on the existing pages: input or label boundary?

## Phase 2, run 5: lookalike diagnostic and the research collector (9 December 2026)

No training, no paid label, no network call in this run. The holdout stays sealed. The five
ensemble checkpoints stay. Scripts: `lookalike_diag.py` (results stay local: they contain the
labeler's reasons), `collect.py`, `test_collect.py`. Plan and activation: `COLLECTION-PLAN.md`.

### The gap lookalike pages and production S3

There are 7 eligible gap pages with the label lookalike. Production S3 drops 4 of them and sends 3 to the LLM.
**Four cases can guide collection. They are too few to show a general cause.**

| Page | S3 route | Brand-or-form rule | P(legit) | Distance from the drop threshold (log-odds) | Domain age (days) | Form fields | What the page is (labeler) | Label: Haiku / Sonnet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | drop | no | 0.99972 | +1.5 above | 2 | none | a "download portal" of a non-pack service; it tells the visitor to open a private link | lookalike medium / lookalike **low** |
| 4 | drop | no | 0.99995 | +3.2 above | 240 | one e-mail field (newsletter) | a copy of a Hungarian cultural institution's site, with links to the real site | lookalike medium / lookalike **low** |
| 6 | drop | no | 0.99999 | +4.8 above | 0 | none | a copy of a theatre's site, with links to the real site | lookalike medium / lookalike **low** |
| 7 | drop | no | 0.99981 | +1.9 above | 0 | one search box | a copy of an international news site, random subdomains | lookalike medium / lookalike medium |
| 2 | LLM | yes (password field) | 0.99998 | −0.9 below (strict brand threshold) | 3,944 | e-mail and password | a misspelt copy of an international e-mail login | phishing high / lookalike medium |
| 3 | LLM | yes (password field) | 0.99999 | −0.3 below (strict brand threshold) | 0 | e-mail and password | a copy of a small Hungarian company's web shop, with a login form | phishing high / lookalike medium |
| 5 | LLM | yes (pack brand in title) | 0.99332 | −6.8 below | 385 | none | a "receipt" page with a pack bank name in the title | lookalike medium / lookalike medium |

Findings:

- **What S3 had at scoring time.** The four dropped pages have no brand sign, no password or card
  field and no form that sends data to another host. The copied organization is not in the pack. Three domains are 0 to 2
  days old, and their certificates are 0 to 2 days old. S3 is not near its decision: the pages are 1.5 to
  4.8 log-odds above the drop threshold. A small threshold change would not keep them.
- **The kept pages differ in the rule, not in the score.** All 3 kept pages have the
  brand-or-form rule, so the strict brand threshold applies. Two of them have P(legit) just as high as the
  dropped pages (0.99998 and 0.99999). Without the rule, S3 would drop them too.
- **The label is uncertain.** Sonnet gives "low" confidence to 3 of the 4 dropped pages. All 4 ask
  for nothing (at most a newsletter e-mail or a search box). The labeler's reasons describe copied
  sites that keep the original links, not data theft. There is no human label (gap: 0 human labels).
  These pages are at the border between lookalike and benign copy or mirror. The data does not
  show which side is correct. **Record: ambiguous.**
- **What the label rests on.** The page name or design of a real organization on an unrelated, mostly
  new domain, plus links back to the real site. Only the page content shows this. S3 sees it only
  through the text features.
- **The proposed queries would not find pages like these.** None of the 4 has a pack brand token
  in its hostname, a pack title phrase or a resource from a pack official domain. One of the 3 kept pages
  matches a pack title phrase. More brand queries do not fix this type of miss.

### The research collector (implemented, disabled)

`collect.py` runs the three streams of `COLLECTION-PLAN.md` in a separate store on the Pi. It changes
no file in `trawler/`, so the normal collection and the production routing do not change. The plan
file has the details: holdout cut, dedup before paid labels, group and stream caps, the $15 cap
and how it holds on resume, the exact commands, the queries and the expected numbers.

- 96 queries: r1 66, r3 30, r2 0. r2 and verified r3 relations need records in
  `relationships.yaml`, which is empty now.
- Dedup file (hashes only): 20,546 hostnames, 17,321 registered domains and 3,962 kit titles from
  before the holdout start.
- **A candidate count without paid labels is not available yet.** It needs Step A (search API only,
  no cost) on the Pi. The estimates in the plan come from the earlier brand search and the gap
  pages: 3 to 10 new phishing campaigns, 2 to 7 lookalike campaigns, and 35 to 110 production-eligible
  legitimate login or payment domains with an unknown relation. There are 0 verified third-party flows until
  the relationship file has records. Cost about $0.5 to $3, cap $15.

### C2 status

C2 passed the two relevant-line rules (R1 94.8% of pages, R2 83.3%). It failed the text-coverage
rule (R3: −0.8 points, rule ≥ +10). Its effect on classification is not measured. C2 stays deferred.

### After the collection: rule for the next single-model experiment

`collect.py report` (on the Dev Box, on a copy of the research store) gives, for each stream, the
pages that are new after the dedup and the evaluation exclusions. The gap groups and the October time-test groups
are already in the exclude file. Then:

| Eligible for training (new) | Next experiment |
| --- | --- |
| ≥ 10 phishing campaigns and ≥ 30 legitimate login or payment pages | A against B (A + research pages), 3 paired seeds, `pair_eval.py` on the gap pages. Report r1 and r3 separately from random traffic. |
| Fewer phishing campaigns, ≥ 30 legitimate login or payment pages | A against B for false alarms on legitimate login and payment pages only. Phishing recall is inconclusive. |
| Fewer of both | No new training. Continue the normal Pi collection. Run the targeted collection again after a candidate is locked. |
| ≥ 20 pages with a verified relation (r2 or r3) | C1 becomes testable again (domain evidence with real "official" and "third party" values). |

## Phase 2, run 6: Step A search-only counts and the relationship records (10 December 2026)

Step A ran on the Dev Box with the user's permission. It used the urlscan.io Search API only:
203 searches plus 3 syntax tests. It fetched no page, scan result or screenshot. It had no LLM
layer, so the cost was $0. The research store has 1,001 hosts and 0 jobs, labels, snapshots or verdicts. No training ran. The holdout stays
sealed and the five checkpoints stay. Counts: `summary/step-a-counts.json` (no hostnames).

### The holdout cut

- **Search:** each query uses `date:[start TO 2026-12-08T00:00:00Z}`, where `}` excludes the end.
  urlscan.io accepted this form (HTTP 200).
- **Store:** each result time is converted to a date and time and must be strictly before the
  cutoff. A scan at `00:00:00Z` or `00:00:00.000Z`, or with no readable time, is dropped.
- **Run result:** 0 results were dropped. The latest stored scan is 2026-12-07T20:48Z.
- **Fixed bug:** the older text comparison in `common.in_holdout` and in the store checks of
  `b_counts.py`, `c1.py`, `c2.py` and `gap.py` treated a scan in the first second of 8 December
  with milliseconds as "before" ("." sorts before "Z"). No stored page was affected: the latest
  gap scan is 23:55 on 7 December, and all 8,093 dataset rows stay.

### Hits and candidates (search only, nothing labelled)

| Stream | Queries | Raw hits (host per query) | Hosts | Known (host / domain / kit title) | **New candidates** | New registered domains | Largest brand share of new |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r1 brand campaigns | 66 | 676 | 597 | 560 / 12 / 5 | **20** | 20 | 30% (a classifieds brand; a second one also has 30%) |
| r2 official controls | 10 | 91 | 87 | not applied | **87** | 8 | 51% (one telecom) |
| r3 third-party flows | 30 | 359 | 317 | 216 / 15 / 0 | **86** | 83 | 91% (one payment provider) |

Notes:

- **r1 by query type** (new hosts): hostname token without a language filter 17, hostname token
  with the Hungarian filter 2, title phrase 0, title phrase with the Hungarian filter 1. 96% of the
  r1 hosts were already in the existing data. The same queries ran to 20 November.
- **r1 by brand:** the 20 new candidates spread over 9 brands; the largest brands have 6 each.
  11 are from November and 9 from December.
- **r3:** 78 of the 86 new hosts load a resource from the payment provider's domain. These are mostly
  web shops. Without the page, they cannot be told apart from a payment flow.
- **Query status:** no query failed or expired. One r3 query returned exactly 500 results (the read
  limit). The split rule was changed from "more than 500" to "500 or more", and the query was searched
  again in two date halves: 233 + 267 = 500. So it was complete.
- **Not separate in this table:** a host that two streams find counts once (r2, then r1, then r3).

### What is confirmed and what is an estimate

| Item | Confirmed now | Estimate after Step B |
| --- | --- | --- |
| New phishing campaigns | 0 (nothing is labelled) | 0 to 3 (r1: 20 candidates; the earlier brand search had about 10% phishing or lookalike among new sites) |
| New lookalike campaigns | 0 | 0 to 3 |
| Legitimate login or payment pages that reach the production classifier | 0 | 5 to 30 (r3, relation unknown; many shops are old domains that the filter removes with no label) |
| Official-domain controls (never reach the production classifier) | 0 pages; 87 candidate hosts on 8 verified domains | 10 to 30 with a password or card field (cap: 25 for each brand) |
| Verified relationships | 10 official domains, 5 third-party flows (desk check, not reviewed by a person) | – |

### The relationship records (`relationships.yaml`)

A subagent checked first-party pages only (about 31 fetches, no login, no form). It did not review the
pages with a person. Each entry has its source URL, scope and the date 2026-12-10.

- **Official, 10 domains** (one bank's internet-banking host, one bank, one utility, three telecoms,
  two couriers, the tax authority, the road toll). **9 of 10 are on the pack allowlist**: pages there
  never reach the production classifier. **One bank's internet-banking domain is not in the pack**
  (the pack has a similar domain). Its login pages would reach the production classifier. Step A found 0
  pages on it. The pack does not change in this run.
- **Third party, 5 flows** (a telecom and a courier through a payment provider, a telecom and a
  classifieds site through a second provider, a courier's tracking on a courier partner). The source
  links the domain, or the provider's own imprint names the operator. **All 5 domains are on the pack
  allowlist**, so **0 verified third-party flows can reach the production classifier.**
- **Unsupported, 17 items, which stay unknown:**
  - three flows where the source names a company but not its domain;
  - an ended bill-payment partner;
  - login hosts of five banks and the state login, whose pages refused automated fetches (HTTP 403) or
    did not show the link;
  - payment-page hosts that were not checked.
- **Fetch notice:** on one telecom page, the fetch tool reported a hidden section that asks for quotes
  and URLs. It may be the tool repeating the prompt. Nobody acted on it. Someone should look at the page
  by hand.

### The four ambiguous lookalikes

The labels are not changed. `summary/lookalike-provenance.json` lists for each of the 7 gap lookalike
pages:

- the label and its confidence;
- the Haiku and Sonnet verdicts, the source layer and the protocol;
- that there is no human label;
- the S3 route and its distance from the threshold.

The four dropped pages have the status "ambiguous: label kept, not changed".

### Recommendation on Step B

- **Step B cannot give the phishing data for A against B.** Step A shows only 20 new brand candidates.
  At the earlier rate, they give 0 to 3 phishing or lookalike campaigns. That is far below the
  ≥ 10 campaigns of the rule in run 5.
- **It is cheap, and it completes the legitimate side.** It fetches the 193 candidate pages and labels
  at most 106 pages (r1 20, r3 86). It applies the filter first, so pages that the filter removes get no paid label.
  - **Worst-case cost:** 106 × $0.013 = $1.38.
  - **Expected cost:** about $0.1 to $0.4.
  - **Recommended cap:** `--cap 2` in place of 15.
  - It also gives the first official-domain controls and an exact count of production-eligible
    legitimate login and payment pages.
- **Where:** Step B fetches pages, so it runs on the Pi. The Pi runs Step A again first (about 200
  free searches), because the Dev Box store stays here.
- **Expected outcome under the run 5 rule:** the second row (A against B for false alarms on
  legitimate login and payment pages) only if Step B gives ≥ 30 such pages. Else no new training: continue the
  normal Pi collection and collect phishing campaigns again after a candidate is locked.

## Phase 2, run 14: what stops a 10% LLM budget (diagnostics only, 17 December 2026)

The user accepted BERT C and S3-B4k as the research baselines. Before the holdout opens or another
training starts, the user asked for five things:

1. the error overlap with BERT C;
2. an exact account of the scams that stop a 10% LLM budget;
3. the lookalike diagnostic;
4. a frozen holdout protocol;
5. one recommended next experiment.

This run uses saved predictions and stored data only. There was no training, no collection and no
paid label. The holdout stayed sealed, and production did not change.

- **Code:** `overlap.py` (now with `--bert` and `--budgets`), `residual.py`, `clone_signal.py`,
  `holdout_freeze.py`.
- **Aggregates:** `summary/error-overlap-c.json`, `summary/residual.json`, `summary/clone-signal.json`,
  `summary/holdout-freeze.json`. Page and campaign numbers are local labels (G01, K01). The outputs have no
  hostnames and no page ids.
- **Protocol:** `HOLDOUT-PROTOCOL.md`.

### Summary

- **With one model, the candidates need 13–18% of the pages for production detection.** Production
  S3 misses 5 gap scams at 20.5% LLM use. At exactly 10%, S3-B4k misses 6.7 and BERT C 7.0. The
  routing rule does not change this much.
- **Two models together reach the target almost at 10%.** With the mean of the S3-B4k and BERT C
  probabilities, the pair misses 5.7 gap scams at 10% (mean of 3 seed pairs) and 5.0 at 12.5%.
- **With cutoffs frozen from validation data only, the pair matches production on the gap.** The pair
  is S3-B4k seed 1 and BERT C seed 3. It sends 7.7% of the gap pages to the LLM and misses 5 scams,
  as production does at 20.5%. It recovers 3 pages and newly misses 3, with no false block.
- **Five gap scams remain, in two kinds:**
  - **3 pages:** copies of Hungarian organizations that are not in the brand pack, with a password
    form. Production catches them only because its brand-or-form rule sends every page with a
    password field to the LLM. Both models give them a scam probability of about 0.
  - **2 pages:** weak-evidence copies (tier L3) with no data request. Production misses them too.
- **A forced form rule does not help.** Pages with a password or card field are 14–19% of all pages,
  and most of them are legit login pages.
- **A "copied site" link signal may help, but it is post hoc.** It flags 1–2% of the pages, and 2 of the
  3 password-form copies. With it, the pair misses 3 to 4.3 gap scams at 10%. On October it gives
  nothing. Only the holdout can confirm it.
- **The lookalike label groups three different things.** The tiers separate them. The S3 brand signals
  hardly fire on the gap lookalikes, because those copy organizations that are not in the pack.
- **Recommendation:** run the pre-registered holdout test of the frozen pair. The copy rule is a
  secondary arm. See the end of this section.

### 1. Error overlap: production S3, S3-B4k and BERT C

`overlap.py --s3 S3-B4k-l0.25 --bert C --budgets 5,10,12.5,15,20`. Gap: 47 scams (7 phishing, 7
lookalike, 33 other). A 3-seed model catches a page if 2 or more seeds catch it. Cells are distinct
pages. Every scam page of the gap is its own campaign, so pages = campaigns.

| Gap mode | Caught: S3-B4k / prod S3 / BERT C | All three | Only BERT C | Both S3, not C | None (phish / look / other) | Union | φ S3-B4k–prod / S3-B4k–C / prod–C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standalone | 36 / 36 / 28 | 26 | 2 (other) | 10 (1 phish, 9 other) | 9 (1 / 7 / 1) | 38 | 0.89 / 0.53 / 0.50 |
| Referral 5% | 37 / 37 / 36 | 34 | 2 | 2 | 7 (1 / 6 / 0) | 40 | 0.91 / 0.70 / 0.70 |
| Referral 10% | 40 / 38 / 40 | 37 | 2 | 1 | 5 (1 / 4 / 0) | 42 | 0.88 / 0.67 / 0.71 |
| Referral 12.5% | 40 / 38 / 41 | 37 | 3 | 1 | 4 (1 / 3 / 0) | 43 | 0.88 / 0.57 / 0.63 |
| Referral 15% | 41 / 40 / 42 | 38 | 2 | 1 | 3 (0 / 3 / 0) | 44 | 0.77 / 0.73 / 0.51 |
| Referral 20% | 42 / 41 / 43 | 39 | 1 | 1 | 3 (0 / 3 / 0) | 44 | 0.73 / 0.67 / 0.61 |
| Routed | 42 / 42 / 43 | 39 | 1 | 1 | 2 (0 / 2 / 0) | 45 | 0.60 / 0.67 / 0.45 |

Against production S3 at the same budget (distinct pages):

| Gap mode | S3-B4k recovered / newly missed / shared misses | BERT C recovered / newly missed / shared misses | False scam on legit: only model / only prod / both (S3-B4k; C) |
| --- | --- | --- | --- |
| Standalone | 0 / 0 / 11 | 2 / 10 / 9 | 1 / 3 / 5; 4 / 6 / 2 |
| 5% | 1 / 1 / 9 | 2 / 3 / 8 | 0 / 0 / 1; 1 / 1 / 0 |
| 10% | 2 / 0 / 7 | 3 / 1 / 6 | 0 / 0 / 0; 1 / 0 / 0 |
| 12.5% | 2 / 0 / 7 | 4 / 1 / 5 | 0; 1 / 0 / 0 |
| 15% | 2 / 1 / 5 | 4 / 2 / 3 | 0; 0 |
| 20% | 2 / 1 / 4 | 3 / 1 / 3 | 0; 0 |

October (39 scams; reference: the time-split S3): standalone 18 / 18 / 19, union 23, and BERT C
alone catches 4 pages (1 phishing, 3 other). At 10%: 33 / 32 / 35, union 37. BERT C recovers 5 pages and newly misses 2.
φ S3-B4k–C is 0.41 at 10%.

- **BERT C is complementary to S3. S3-B4k is not.** S3-B4k changes production by 0 to 2 pages. BERT
  C has the lowest error correlation with both S3 models, and on October it is the best single model.
- **The pages that every model misses are lookalikes.** At 10%: 4 lookalikes and 1 phishing page.

**Routing combinations (gap, mean of 3 seeds, the exact budget unless a share is given):**

| Policy | Missed at 5 / 10 / 12.5 / 15 / 20% | Budget to reach 5 missed, per seed (%) | Notes |
| --- | --- | --- | --- |
| Production S3, uncertainty referral | 10 / 9 / 9 / 7 / 6 | 27.5 | its routed mode: 5 at 20.5% |
| S3-B4k, uncertainty | 9.3 / 6.7 / 6.7 / 6.0 / 5.0 | 18, 17.5, 15 | |
| BERT C, uncertainty | 10.7 / 7.0 / 6.0 / 5.3 / 4.7 | 15, 13, 15.5 | 1 local false scam at 10% |
| BERT C, scam-rank referral | 10.7 / 6.7 / 5.7 / 5.3 / 4.7 | 14, 11.5, 16 | |
| **S3-B4k + BERT C, mean, uncertainty** | **8.0 / 5.7 / 5.0 / 4.7 / 3.7** | **12.5, 12, 7** | no false scam at 10% |
| Production S3 + BERT C, mean | 8.3 / 6.0 / 5.3 / 5.3 / 4.0 | 17.5, 12, 7.5 | |
| S3-B4k + BERT C, disagreement first | the same as the mean | | the disagreements are below the budget |
| S3-B4k + BERT C, either flags, half budget each | 8.0 / 6.3 / 6.0 / 5.3 / 4.7 (real share 4.4 / 8.2 / 10.1 / 12.0 / 15.9%) | 16, 14, 10 | more local false scams |
| Form rule first (password or card field, and young domain or other-host form; 9.6% of pages) + mean | 10.7 / 8.3 / 5.7 / 4.7 / 2.7 | 15.5, 12.5, 13 | worse at 10% |
| Copy rule first (1.0% of pages) + mean | 6.0 / **4.3** / 3.7 / 2.7 / 2.0 | 9, 10, 5 | post hoc; on October it costs budget |
| Upper bound: S3-B4k or BERT C, each at the budget | – / 4.7 / 4.0 / 3.7 / 2.7 | – | up to twice the LLM share |

On October, the target is much harder: the time-split S3 misses 1 scam at 35.9% LLM use. At 10%,
BERT C alone misses 4.0, the pair 3.7, and the time-split S3 + BERT C pair 2.3. Only the pair reaches 1
missed scam, at 20%.

### 2. What stops the 10% budget: the gap residual pages

`residual.py`. These are all the gap scams that a candidate misses at 10% (any seed), or that
production drops. "From x%" is the smallest uncertainty budget that sends the page to the LLM. The
three numbers are seeds 1, 2 and 3. Status at 10%: L = LLM, S = local scam, M = missed.

| Page | Category, tier | Label chain (all text-only) | Production routed (p_scam) | S3-B4k at 10% (from %) | BERT C at 10% (from %) | Kind |
| --- | --- | --- | --- | --- | --- | --- |
| G01 | lookalike L2 | first layer lookalike (medium), second lookalike (low) | drop (0.000) | L L L (5–7) | M M L (5–48) | recovered |
| G02 | other scam | other (low), other (medium) | drop (0.000) | M L M (7–21) | L S L (1–11) | recovered by C |
| G03 | other scam | other (low), other (low) | LLM (1.000) | L S S | M M M (13–21) | blocks C alone |
| G04 | lookalike L1 | phishing (high), lookalike (medium) | LLM by form rule (0.000) | M M M (59–77) | M L M (9–13) | **blocks** |
| G05 | lookalike L1 | phishing (high), lookalike (medium) | LLM by form rule (0.000) | M M M (50–74) | M M M (44–57) | **blocks** |
| G06 | lookalike L3 | lookalike (medium), lookalike (low) | drop (0.000) | M M M (55–59) | M M M (29–41) | shared miss |
| G07 | phishing | phishing (medium), phishing (medium) | LLM by form rule (0.000) | M M M (14–17) | M M M (66–78) | **blocks** |
| G08 | lookalike L3 | lookalike (medium), lookalike (medium) | LLM (0.007) | L L L | M L L | unstable |
| G09 | lookalike L3 | lookalike (medium), lookalike (low) | drop (0.000) | M M M (44–72) | M M M (15–44) | shared miss |
| G10 | other scam | other (low), other (low) | LLM (0.995) | L L S | L L M | unstable |
| G11 | lookalike L2 | lookalike (medium), lookalike (medium) | drop (0.000) | M M M (18–38) | L L L (4–8) | recovered by C |

All 11 labels come from the two-layer LLM labeler with no human verdict. No final label has high
confidence.

**Evidence on these pages:**

| Page | Visible text (characters) | BERT input truncated | Password or card field | Form or POST to another host | Domain age (days) | Brand pack signal | Copy signal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G01 | 154 | no | no | no | 2 | none | no |
| G02 | 2,678 | yes | no | no | 144 | none | no |
| G03 | 315 | no | no | yes | 0 | none | no |
| G04 | 2,932 | yes | yes | yes | 3,944 | none | no |
| G05 | 4,000 | yes | yes | yes | 0 | none | **yes** |
| G06 | 1,927 | yes | no | yes | 240 | none | no |
| G07 | 580 | no | yes | no | 4 | none | **yes** |
| G08 | 141 | no | no | no | 385 | brand in title | no |
| G09 | 806 | no | no | no | 0 | none | no |
| G10 | 2,024 | yes | no | no | 1 | none | no |
| G11 | 4,000 | yes | no | yes | 0 | none | no |

**What the label shows about the blocking pages** (anonymized; the store has the details):

- **G04:** a login page on a one-letter misspelling of an international mail service. It asks for a
  password. Its links go to unrelated Hungarian shops.
- **G05:** a full copy of a real Hungarian company site, on a domain registered on the scan day. The
  page has a shop login with a password. Almost all links go to the real company domain.
- **G07:** a copy of the login page of a Hungarian hosting provider, on a 4-day-old domain. All links
  go to the real provider.
- **G06, G09:** copies of Hungarian cultural institutions. One asks for a newsletter e-mail, the
  other for nothing. Their links go to the real sites. The second labeler layer has low confidence.

**What each model reads and what it does not read:**

- **S3:** hostname, domain and certificate data, brand matcher, form flags, link and request counts,
  and the first 1,500 characters of text. It reads no URL path, no trust signs, no link hostnames
  and no screenshot.
- **BERT C:** URL with path, title, description, brand line, form line and visible text, up to 512
  tokens. It reads no domain age, no certificate, no network data and no link hostnames. The input
  is truncated on 6 of the 11 pages.
- **The labeler** read all of these, plus the link hostnames and up to 4,000 characters of text.
  The batch requests have no image. **So no gap label needed the screenshot.** The screenshot is
  stored for all 11 pages, but no model or label used it.
- **Collected but used by no model:**
  - The link hostnames. The labeler names the real site from them on G05, G06, G07 and G09.
  - The URL path, for S3.
  - The trust signs.
  - The text beyond 1,500 characters (S3) or 512 tokens (BERT).
  - The screenshot.
- **Not available:**
  - Kit memory had no match for these pages.
  - The delayed reputation checks table (`checks`) is empty in all stores.

**Practical results at 12.5% and 15% (mean of 3 seeds, the exact budget):**

| Policy | 10% | 12.5% | 15% |
| --- | --- | --- | --- |
| S3-B4k | 6.7 | 6.7 | 6.0 |
| BERT C | 7.0 | 6.0 | 5.3 |
| S3-B4k + BERT C, mean | 5.7 | **5.0** | 4.7 |
| Production S3 (routed: 5 at 20.5%) | 9.0 | 9.0 | 7.0 |

**Conclusion for item 2:**

- **For one model, the gap between 10% and production is the 3 password-form copies** (G04, G05,
  G07). S3-B4k misses all 3 in every seed. It recovers G01 and sometimes G02, which gives 6.7.
- **The pair catches G03 (which BERT C misses) and G01, G02 and G11 (which production drops), but
  not the 3 password-form copies.** So it ends equal to production.
- **No stored model input says "this page copies organization X, and this host is not X's"** for an
  organization outside the pack. The labeler gets this from the link list and its own knowledge.

### 3. Lookalike diagnostic

`residual.py` (lookalike part) on all 11,297 pages before the holdout. S3 scores: out of fold for
the October-store pages, production S3 for the gap pages.

**The label groups three cases (run 12 tiers, original labels unchanged):**

| Tier | Pages | Evidence of intent | Evidence of a harmless page |
| --- | --- | --- | --- |
| L1, confirmed malicious impersonation | 28 | 16 a layer said phishing; 22 the campaign has a phishing page; 5 password, card or other-host form | none |
| L2, suspicious copy, intent unclear | 34 | 2 a layer said phishing; 3 the campaign has a phishing page | 3 under 20 words; 2 mirror reasons; 1 near copy of a benign page; 1 benign layer |
| L3, mirror, parked or benign copy | 23 | none | 17 under 20 words; 8 near copies of benign or parked pages; 2 mirror reasons |

**Do the S3 signals fire?** (share of pages)

| Signal | L1 | L2 | L3 | Phishing | Legit |
| --- | --- | --- | --- | --- | --- |
| Brand matcher score > 0 | 0.14 | 0.32 | 0.48 | 0.34 | 0.02 |
| Matcher "lookalike" flag | 0 | 0 | 0 | 0 | 0.001 |
| Brand in title | 0.11 | 0.15 | 0.39 | 0.42 | 0.02 |
| Password or card field | 0.14 | 0 | 0 | 0.33 | 0.18 |
| Form or POST to another host | 0.11 | 0.09 | 0.13 | 0.22 | 0.20 |
| Domain younger than 30 days | 0.50 | 0.38 | 0.30 | 0.38 | 0.19 |

- The matcher "lookalike" flag fires on 13 pages, and all of them are legit. It does not help.
- The brand signals fire most on L3. These are thin pages that name a pack brand.
- The password field is on 18% of the legit pages (1,722 pages). It cannot separate them alone.
- **S3 handles the store lookalikes, not the gap lookalikes.**
  - October-store L1: S3 calls 22 of 28 scam out of fold. These are campaigns with phishing pages.
  - Gap: S3 catches 0 of 7 standalone. The gap lookalikes copy organizations that are not in the
    pack. So the trees have no signal to use, rather than a signal they ignore.

**Performance by evidence quality (gap scam AP; the original labels stay primary):**

| Labels | Scams | Production S3 | S3-B4k | BERT C |
| --- | --- | --- | --- | --- |
| Original | 47 | 0.752 | 0.771 | 0.636 |
| Without L3 | 44 | 0.795 | 0.817 | 0.669 |
| Without L2 and L3 | 42 | 0.829 | 0.849 | 0.693 |

Gap lookalikes caught (majority of seeds):

- **L1 (2 pages):** production routed 2; S3-B4k 0; BERT C 1 routed. Both candidates catch 0 at 10%.
- **L2 (2 pages):** S3-B4k 1 and BERT C 1 at 10%; BERT C 2 routed; production 0.
- **L3 (3 pages):** each model 1 at 10% and routed. No model catches any standalone.

**What would separate the cases reliably:**

1. **The real organization and its domain.** L1 and L2 copies outside the pack need a
   "claimed organization vs host" check. The labeler gets it from world knowledge and from the
   links to the real site.
   - The copy signal (`clone_signal.py`) measures the second part: most links go to one other site
     that the page names, on a young domain.
   - It flags 1.0% of the gap pages and 1.9% of the October-store pages. Only 4–6% of the flagged
     pages are scams, so it can route a page but not block one.
2. **Intent beyond the first page.** Several L2 copies ask for nothing on the saved page. Whether a
   later step asks for data needs an interaction crawl, which Trawler does not do.
3. **For L3, a later observation or a human.** Thin mirrors and parked copies look the same to the
   models and the labeler (low confidence). A second scan or a human verdict could separate them.
   No gap page has a human verdict, and the delayed reputation checks were never filled.
4. **The screenshot does not settle it.** The labels were made without it. A logo would confirm the
   claimed organization, but not the intent.

### 4. The frozen holdout protocol

`HOLDOUT-PROTOCOL.md` and `summary/holdout-freeze.json`. Checkpoints and cutoffs use training and
validation data only:

- **BERT C:** seed 3. It has the best validation scam AP: 0.587 against 0.516 and 0.512.
- **S3-B4k:** seed 1, the production seed, as in the gap protocol.
- **Pair cutoff:** the top-probability level that sends 10% of the 1,120 validation pages to the LLM.

**The frozen cutoffs, applied to the gap (descriptive; the gap chose nothing):**

| Policy (frozen cutoff) | Real LLM share | Missed scams | Recovered / newly missed vs production | False block / false casino on legit |
| --- | --- | --- | --- | --- |
| Production S3, routed | 20.5% | 5 | – | 0 / 1 |
| **Pair, 10% cutoff** | **7.7%** | **5** | 3 / 3 | 0 / 1 |
| Pair, 12.5% cutoff | 10.5% | 5 | 3 / 3 | 0 / 1 |
| Pair, 10% cutoff + copy rule | 8.7% | 3 | 3 / 1 | 0 / 1 |
| S3-B4k, 10% cutoff | 7.9% | 7 | 1 / 3 | 0 / 1 |
| BERT C, 10% cutoff | 10.6% | 7 | 3 / 5 | 1 / 1 |

- **Primary arm:** the pair at the frozen 10% cutoff.
- **Minimum sample:** 220 scam pages, for a non-inferiority margin of 0.06 of the scams. This is
  about 10 weeks at the gap rate, so about mid-February 2027. The deadline is 2027-03-01.
- **Acceptance:** all of these must pass.
  - LLM share at most 12%.
  - Missed scams: the upper bound of the difference is at most 0.06.
  - Phishing and L1: at most 2 more misses than production.
  - False blocks: at most 1 per 1,000 legit pages.
  - False casino decisions: within the limit of section 7 of the protocol.
- **Label review:** the user reviews the disagreement pages blind.

### 5. Recommendation: the single most valuable next experiment

**Run the pre-registered holdout test of the frozen pair** (S3-B4k seed 1 + BERT C seed 3, mean
probabilities, frozen 10% cutoff). The copy rule is a secondary arm.

- **Expected benefit:**
  - On the gap, the frozen pair uses 7.7% LLM calls against 20.5%, with the same 5 missed scams and
    no false block.
  - If the holdout confirms it, the LLM calls fall by about 60% (from about 205 to about 80 per
    1,000 pages).
  - With the copy rule, the gap result is 3 missed scams at 8.7%.
- **Rationale:**
  - It is the only result in runs 10 to 14 that reaches the 5–10% objective at production detection
    with operating points chosen before the test.
  - The remaining errors are 3 password-form copies of organizations outside the pack. Neither more
    training data (run 12) nor S3 variants (run 13) fixed them. A test of the routing decides first
    whether that error class is the only gap left.
  - Every other idea depends on this result.
- **Cost:**
  - No training, no collection and no paid labeling.
  - About 1 hour of Dev Box time: an S3 refit and BERT C scoring at 0.26 s per page.
  - About 1–2 hours of blind review of the disagreement pages by the user.
  - The calendar time: about 220 holdout scams, about mid-February 2027.
  - The LLM cost of the labeler that already runs. At the gap rate this is about $1.20 per 1,000 labelled
    pages, so the money saving at the current volume is small. The objective is the LLM share.
- **Not before the result:**
  - no Pi change (the pair needs BERT on the Pi, and a shadow run is a separate approval);
  - no new training;
  - no change to the labels or the cutoffs.
- **While the holdout fills (optional, pre-holdout data only, no BERT training):** develop a
  "claimed organization vs host" signal for organizations outside the pack, with the copy signal
  as its first part. It targets the only error class that the pair does not fix. It is ready as a
  candidate for the next holdout cycle.

**Checkpoints to keep:** BERT C seeds 1 to 3 (seed 3 is the frozen one; 1 and 2 are for the
sensitivity check), the S3 prep and run files in `s3pp/`, and the gap store. The D checkpoints and
the PhreshPhish downloads are not needed for the holdout.

## Phase 2, run 13: PhreshPhish knowledge in S3, URL-path diagnostic, error overlap (16 December 2026)

The user asked for three ways to give S3 the PhreshPhish knowledge, a URL-path diagnostic for the
BERT arms, wider decision criteria, and a paired error-overlap analysis of the best S3 variant,
production S3 and BERT D. The plan is `S3-PP-PLAN.md` (written and accepted before any result). Code:
`s3_pp.py` (S3 variants, verify, select, eval), `url_path_diag.py` (inference only),
`overlap.py` (no training). Aggregates: `summary/s3-pp-compare.json`, `summary/url-path-diag.json`,
`summary/error-overlap.json` (no hostnames). The prospective holdout stayed sealed. Production S3
and the pack did not change. No model file was published. No collector run or paid label was made.

### Summary

- **No S3 variant passes the pre-registered rule P.** Each fails on one item, most on the October
  routed missed scams.
- **S3-B4k (λ = 0.25) is the most promising variant.** It passes both added criteria (E1: lower LLM
  use, E2: better detection) at the 10%, 15% and 20% referral budgets.
  - Gap scam AP: 0.771 against 0.745 for S3-0. Difference +0.027 (0.007 to 0.047).
  - Gap referral at 10%: 6.7 missed scams against 9.0. It recovers more distinct scam pages than it
    newly misses at all four budgets.
  - Routed (production recipe): 7.6 fewer LLM calls per 1,000 on the gap (−13.3 to −2.1) and 23.4
    fewer on October. False blocks: 1 to 1.7 fewer.
  - The cost: on October, routed mode drops 4 more scam pages (other scams, 1 seed each). That is
    why it fails P.
- **S3-C (a separate PhreshPhish model as a tree feature) gets its signal from the hostname, not from
  the text.** S3-C20k gives the largest routed LLM cut on the gap (−26.8 per 1,000, about 11%), with
  the same gap misses. But it loses gap AP and does not pass E2.
- **The URL path is a shortcut in PhreshPhish, and BERT D learned it.** 91–93% of the benign rows
  have a URL path. Only 34–41% of the phishing rows have one. If the path is removed, D calls many legit pages
  scams. The other arms change very little. This explains a large part of the D false alarms and
  of its seed instability.
- **Errors overlap.** S3-B4k and production S3 make almost the same errors (error correlation φ 0.6
  to 0.93). BERT D is partly complementary (φ 0.4 to 0.66): it catches 2 to 4 scam pages that both S3
  models miss. With referral, the union of all three models catches only 1 to 2 more scams than the
  best single model. **All models miss the same lookalike pages.**
- **Recommendation:** do not change production yet. Freeze S3-B4k and BERT C as the candidates. Test
  them once on the prospective holdout. Put new research effort into the lookalike blind spot. See
  the end of this section.

### Reproduction of production S3 (before any variant)

`s3_pp.py verify` refits production S3 (`hu-2026-11`, seed 1) in the research code.

- **Group ids.** The first check failed. A combined build of the October and gap stores gives 284
  October test pages other group ids (7,120 groups become 7,119), because the clustering crosses the
  stores. The research code now takes the October groups from the October-only build, as production
  does. The time-train groups were already equal.
- **Thread count.** One outer fold of the gap protocol (124 pages) and one October page differ by a
  near-tie in the trees. The production code gives the same difference when it runs with one thread.
  All variants run with one thread, so they compare fairly.
- **Result:** gap scores equal production (max difference 0.0). October test scores equal the
  time-split reference (0.0). The drop and drop_brand thresholds are exact. The casino threshold is
  0.97975 against 0.98018. Verify: `valid: true`.

### The variants

| Variant | What it adds | Selection (October, seed 1, out-of-fold scam AP on 5,665 time-train pages) |
| --- | --- | --- |
| S3-0 | nothing (the production recipe, research refit) | 0.677 |
| S3-A | the 75 Hungarian PhreshPhish rows in the text head (weight 1 each) | 0.684 |
| S3-B4k | 4,396 international rows in the text head, classes weighted with λ | λ 0.25: **0.743**, 1.0: 0.722, 4.0: 0.730 |
| S3-B20k | 19,630 international rows, the same | λ 0.25: **0.726**, 1.0: 0.703, 4.0: 0.673 |
| S3-C4k | one tree feature: the score of a PhreshPhish-only model (4,396 rows) | 0.710 |
| S3-C20k | the same, 19,630 rows | **0.730** |
| S3-AC | S3-A and S3-C20k together | – |
| S3-Ctext (secondary) | as S3-C20k, but the PhreshPhish model reads the page text only | – |

The rule chose λ = 0.25 for both S3-B subsets and the 20k subset for S3-C. Then each variant ran
3 seeds on both protocols (October time split and gap). Runtime with 4 jobs: about 5 minutes per run,
10 minutes for S3-B20k. S3-B and S3-A keep the production model form and size. S3-C adds 1.3 million
weights (5.2 MB as float32) and 1.5 ms per page.

### What the S3-C model reads

The PhreshPhish model is a logistic regression on hashed n-grams. Inputs: page text (title,
description, first 1,500 characters), hostname n-grams and 8 form flags. It reads no URL path (see
the diagnostic below). The input ablation shows where its Trawler signal comes from:

| Inputs | PhreshPhish CV AUC (4k / 20k) | Trawler time-train, scam vs legit AUC (4k / 20k) |
| --- | --- | --- |
| All | 0.983 / 0.987 | 0.678 / 0.779 |
| Text only | 0.972 / 0.973 | 0.569 / 0.605 |
| Hostname only | 0.960 / 0.965 | **0.774 / 0.800** |
| Form flags only | 0.700 / 0.721 | 0.420 / 0.420 |
| Hostname + form flags | 0.961 / 0.961 | 0.744 / 0.784 |

- **The transfer comes from the hostname n-grams.** The text knowledge does not transfer: PhreshPhish
  text is mostly English, and Trawler pages are Hungarian.
- The model does not separate casino pages from legit pages (AUC 0.33 to 0.57). The trees must keep
  that job.
- S3-Ctext (text-only score) has almost the same routed LLM cut as S3-C20k, but more routed misses on
  the gap (+1.0). So the text score adds noise more than signal.

### Results (mean of 3 seeds)

October: time-split protocol, 1,896 test pages, 39 scams. Gap: 3,204 pages, 47 scams. Standalone =
argmax, no LLM. Routed = each variant's own thresholds, from the out-of-fold scores of its training
pages.

| Metric | S3-0 | S3-A | S3-B4k | S3-B20k | S3-C4k | S3-C20k | S3-AC | S3-Ctext |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gap scam AP | 0.745 | 0.752 | **0.771** | 0.760 | 0.747 | 0.734 | 0.751 | 0.751 |
| Gap scam precision / recall | 0.790 / 0.745 | 0.820 / 0.738 | 0.830 / 0.752 | 0.798 / 0.752 | 0.771 / 0.738 | 0.786 / 0.731 | 0.800 / 0.738 | 0.793 / 0.731 |
| Gap phishing / other scams caught | 5.7 / 29.3 | 5.3 / 29.3 | 5.7 / 29.7 | 5.7 / 29.7 | 5.3 / 29.3 | 5.0 / 29.3 | 5.3 / 29.3 | 5.0 / 29.3 |
| Gap lookalike caught (of 7) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gap false scam on legit | 9.0 | 7.0 | **6.3** | 9.0 | 9.7 | 9.0 | 8.0 | 8.0 |
| Gap casino precision / recall | 0.967 / 0.993 | 0.975 / 0.993 | 0.977 / 0.991 | 0.978 / 0.995 | 0.968 / 0.992 | 0.970 / 0.993 | 0.979 / 0.993 | 0.967 / 0.988 |
| Gap coverage-risk area | 0.0031 | 0.0025 | 0.0026 | 0.0027 | 0.0031 | 0.0029 | **0.0024** | 0.0031 |
| Gap referral missed at 5 / 10 / 15 / 20% | 10.0 / 9.0 / 7.7 / 6.3 | 10.3 / 8.3 / 6.7 / 5.0 | 9.3 / 6.7 / 6.0 / 5.0 | 9.7 / 7.3 / 6.7 / 5.3 | 10.3 / 8.3 / 7.3 / 7.3 | 9.0 / 8.3 / 7.3 / 6.0 | **8.7 / 6.0 / 5.0 / 5.0** | 10.3 / 9.0 / 7.7 / 6.7 |
| Gap routed LLM per 1,000 | 240.3 | 236.5 | 232.7 | 231.0 | 238.8 | **213.5** | 225.0 | 213.4 |
| Gap routed missed / false blocks | 5.3 / 3.0 | 4.0 / 3.0 | 5.0 / 2.0 | 5.3 / 2.0 | 5.0 / 2.3 | 5.3 / 1.7 | **3.3** / 3.0 | 6.3 / 2.0 |
| October scam AP | 0.642 | **0.667** | 0.642 | 0.630 | 0.650 | 0.637 | 0.659 | 0.658 |
| October false scam on legit | 8.0 | 6.0 | 6.0 | 7.0 | 6.3 | 7.3 | 7.0 | 7.0 |
| October referral missed at 5 / 10 / 15 / 20% | 8.7 / 6.3 / 5.3 / 5.0 | 9.3 / 6.7 / 4.7 / 3.7 | 9.0 / 6.0 / 5.3 / 4.3 | 10.0 / 5.7 / 5.0 / 3.7 | 8.0 / 6.0 / 5.3 / 5.0 | 8.3 / 6.3 / 5.7 / 5.0 | 8.7 / 6.0 / 5.0 / 4.0 | 8.7 / 6.3 / 5.7 / 5.3 |
| October routed LLM per 1,000 | 267.6 | 283.4 | **244.2** | 248.2 | 254.4 | 256.7 | 324.7 | 254.2 |
| October routed missed / false blocks | 2.3 / 3.0 | **1.3** / 2.7 | 3.7 / 1.3 | 3.0 / 1.3 | 3.3 / 2.7 | 3.0 / 2.7 | 2.3 / 3.0 | 3.7 / 2.3 |

Login or payment pages: 0 false scam decisions on the gap and 1 on October for every variant.
Production S3 itself (seed 1 of S3-0) has gap AP 0.752, 205.4 LLM calls per 1,000, 5 missed and 1
false block. The routed LLM rate of S3 changes much with the seed (205 to 265 per 1,000 for S3-0).

### Differences against S3-0 and the criteria

Group bootstrap, 95% interval, seeds fixed.

| Variant | Gap AP | Gap routed LLM per 1,000 | Gap routed missed | October routed LLM per 1,000 | October routed missed | P | E1 (budgets) | E2 (budgets) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S3-A | +0.007 (−0.008 to 0.024) | −3.8 (−9.9 to 2.3) | −1.3 | +15.8 | −1.0 | no | yes (10, 15, 20%) | yes (15, 20%; routed) |
| S3-B4k | **+0.027 (0.007 to 0.047)** | −7.6 (−13.3 to −2.1) | −0.3 | −23.4 | +1.3 | no | yes (10, 15, 20%) | **yes (10, 15, 20%)** |
| S3-B20k | +0.015 (−0.001 to 0.033) | −9.4 (−15.0 to −3.6) | 0.0 | −19.3 | +0.7 | no | yes (10, 15, 20%) | yes (10, 15, 20%) |
| S3-C4k | +0.002 (−0.006 to 0.010) | −1.6 (−5.7 to 2.6) | −0.3 | −13.2 | +1.0 | no | yes (10, 15%) | no |
| S3-C20k | −0.011 (−0.034 to 0.011) | **−26.8 (−32.5 to −21.3)** | 0.0 | −10.9 | +0.7 | no | yes (10, 15, 20%) | no (5% only) |
| S3-AC | +0.006 (−0.019 to 0.027) | −15.3 (−21.1 to −9.7) | **−2.0** | **+57.1** | 0.0 | no | yes (10, 15, 20%) | yes (all 4) |
| S3-Ctext | +0.006 (−0.003 to 0.018) | −26.9 (−31.8 to −22.1) | +1.0 | −13.4 | +1.3 | no | yes (10, 15%) | no |

Why P fails:

- **S3-B4k, S3-B20k, S3-C20k:** the October routed missed scams are higher by more than 0.5. All
  gap items pass.
- **S3-A, S3-C4k:** the gap LLM interval includes 0.
- **S3-AC:** October routed LLM use is much higher (+57 per 1,000).
- **S3-Ctext:** more routed misses on the gap.

S3-C20k is the closest to P: on the gap it cuts about 11% of the LLM calls with no extra miss, but on
October it drops 2 more scam pages (other scams, 1 seed each). S3-B4k is the best on detection.

### Paired pages: S3-B4k against S3-0 (distinct pages)

| Set, mode | Phishing + lookalike recovered / newly missed | Other scams recovered / newly missed | False scam on legit only S3-B4k / only S3-0 |
| --- | --- | --- | --- |
| Gap, standalone | 1 / 1 | 1 / 0 | 2 / 7 |
| Gap, routed | 1 / 2 | 1 / 0 | – |
| October, standalone | 1 / 2 | 1 / 3 | 6 / 9 |
| October, routed | 0 / 0 | 0 / 4 | – |
| Gap referral 10% (all scams) | 3 recovered / 0 newly missed | | |

The gain is real but small: a few pages per mode. The October routed loss is 4 other-scam pages,
each in 1 of the 3 seeds.

### URL-path diagnostic (BERT A to D, inference only)

`url_path_diag.py` scores the existing 12 checkpoints again. Pages with a URL path get the hostname only.
Root pages get a neutral path (`/index.html`). Nothing else changes.

| Mean change (3 seeds) | A | B | C | D |
| --- | --- | --- | --- | --- |
| PhreshPhish benign rows with a path, called phishing after the path is removed (of 148) | +1.0 | +4.7 | +6.0 | **+38.0** |
| October legit pages with a path: more false scams after the path is removed (of 154) | 0.0 | +0.3 | +1.0 | **+13.0** |
| Gap legit pages with a path: more false scams after the path is removed (of 298) | −0.3 | +0.7 | +2.3 | **+21.0** |
| Gap root legit pages: more false scams with the neutral path (of 362) | 0.0 | +1.7 | +1.3 | +13.3 |
| Gap root scams: more caught with the neutral path (of 40) | −0.3 | +2.0 | +1.7 | +6.0 |

- **The path imbalance in PhreshPhish is a shortcut.** In the D subset, 91% of the benign rows and
  41% of the phishing rows have a path (4k subset: 93% and 34%). D learned "no path = phishing". A,
  B and C hardly use it.
- **It explains the D seed instability.** D2 (26 false scams on the gap) is the seed that uses the
  shortcut most. If the path is removed, 47 legit gap pages change to "scam". For D1, 10 pages change; for D3, 9.
- **It explains where D makes false scam decisions.** D2's gap false scams are 24 on root URLs and 2 on
  path URLs. For C1 it is 4 and 1.
- **It does not explain missed phishing.** All arms miss mostly the same root-URL phishing and
  lookalike pages.
- **The neutral path is not fully neutral.** `/index.html` also raises the scam score in B, C and D.
  Phishing kits often use that path. So the root-page numbers are an upper bound.
- **The 4k against 20k difference:** the 20k subset has slightly more phishing rows with a path
  (41% against 34%). So the larger subset does not make the shortcut stronger by itself. D learns
  it more because it trains on 4.5 times more rows with the same imbalance.
- **For S3-C we removed the path before training** (plan section 4). The S3-C model reads the hostname only.

### Error overlap: S3-B4k, production S3 and BERT D

`overlap.py --s3 S3-B4k-l0.25`. Gap: S3-B4k (3 seeds), production S3 (seed 1), BERT D (3 seeds).
October: S3-B4k, time-split S3 (seed 1, the production recipe on the October time split), BERT D. A 3-seed model
catches a page if 2 or more seeds catch it. The JSON also gives "any seed" and "all seeds". The cells
are distinct scam pages (phishing / lookalike / other). The reference labels are the stored LLM
pipeline decisions.

**Gap (47 scams: 7 phishing, 7 lookalike, 33 other)**

| Mode | Caught: S3-B4k / prod S3 / D | All three | Only S3-B4k | Only prod S3 | Only D | Both S3, not D | No model | Union (best single) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standalone | 36 / 36 / 26 | 24 | 0 | 0 | 2 (0/0/2) | 12 (2/0/10) | 9 (1/7/1) | 38 (36) |
| Referral 10% | 40 / 38 / 38 | 35 | 1 (0/1/0) | 0 | 2 (0/1/1) | 3 (0/1/2) | 5 (1/4/0) | 42 (40) |
| Referral 20% | 42 / 41 / 41 | 38 | 0 | 0 | 0 | 2 (1/1/0) | 4 (0/4/0) | 43 (42) |
| Routed | 42 / 42 / 40 | 37 | 1 (0/1/0) | 1 (0/1/0) | 1 (0/1/0) | 3 (1/0/2) | 2 (0/2/0) | 45 (42) |

**October (39 scams: 3 phishing, 2 lookalike, 34 other)**

| Mode | Caught: S3-B4k / time-split S3 / D | All three | Only S3-B4k | Only S3 | Only D | Both S3, not D | No model | Union (best single) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standalone | 18 / 18 / 19 | 14 | 1 (0/0/1) | 0 | 4 (1/0/3) | 3 (0/0/3) | 16 (1/2/13) | 23 (19) |
| Referral 10% | 33 / 32 / 34 | 30 | 0 | 0 | 3 (0/0/3) | 2 (0/0/2) | 3 (0/1/2) | 36 (34) |
| Referral 20% | 35 / 33 / 35 | 31 | 0 | 0 | 2 (0/0/2) | 2 (0/0/2) | 2 (0/1/1) | 37 (35) |
| Routed | 36 / 38 / 36 | 33 | 0 | 0 | 1 (0/0/1) | 3 (0/0/3) | 0 | 39 (38) |

**Error correlation (φ over the scam pages, 1 = the same errors):**

| Mode | S3-B4k – S3 | S3-B4k – D | S3 – D |
| --- | --- | --- | --- |
| Gap standalone | 0.89 | 0.43 | 0.41 |
| Gap referral 10% | 0.88 | 0.60 | 0.63 |
| Gap referral 20% | 0.73 | 0.73 | 0.67 |
| Gap routed | 0.60 | 0.51 | 0.51 |
| October standalone | 0.93 | 0.62 | 0.66 |
| October referral 10% | 0.93 | 0.55 | 0.51 |

**False scam decisions on legit pages (gap standalone, majority):** only S3-B4k 1, only production S3
3, only D 4, both S3 models 5, D together with an S3 model 0. The S3 false alarms and the D false alarms
are different pages.

What the overlap shows:

- **S3-B4k is a refinement of production S3, not a new view.** The two S3 models share most errors.
  On the gap, S3-B4k catches nothing alone in standalone mode.
- **BERT D is partly complementary.** Standalone, it catches 2 gap and 4 October scam pages that
  both S3 models miss (1 of them phishing). But the S3 models catch 12 gap pages that D misses. So
  D is a weaker model with some different errors, not an equal partner.
- **With referral, the gain from a second model is small.** At 10% the union of all three catches 2
  more scams than the best single model, on each set. At 20% it catches 1 more on the gap and 2 more
  on October. Routed, it catches 3 more on the gap
  (all lookalikes, each caught by one model only) and 1 more on October.
- **All models miss the lookalike pages.** On the gap, no model catches any of the 7 lookalikes
  standalone. 4 of them stay missed at a 20% budget. This is the largest shared blind spot.
- **The false alarms are complementary.** An S3 decision that D must confirm would remove most false
  scam decisions. But it would also lose the 12 gap scams that only the S3 models catch.

### Consolidated comparison (mean of 3 seeds; production S3 is one fit)

October = time split for S3, fold 2 test for BERT (the same 1,896 pages and the same training pages).

| Model | Gap scam AP | Gap false scam on legit | Gap referral missed 5 / 10 / 15 / 20% | Gap routed LLM per 1,000 / missed / false blocks | October scam AP | October referral missed 5 / 10 / 15 / 20% |
| --- | --- | --- | --- | --- | --- | --- |
| Production S3 | 0.752 | 8 | 10 / 9 / 7 / 6 | 205 / 5 / 1 | 0.640 (time split) | 9 / 7 / 6 / 6 |
| S3-0 (3 seeds) | 0.745 | 9.0 | 10.0 / 9.0 / 7.7 / 6.3 | 240 / 5.3 / 3.0 | 0.642 | 8.7 / 6.3 / 5.3 / 5.0 |
| **S3-B4k** | **0.771** | **6.3** | 9.3 / 6.7 / 6.0 / 5.0 | 233 / 5.0 / 2.0 | 0.642 | 9.0 / 6.0 / 5.3 / 4.3 |
| S3-C20k | 0.734 | 9.0 | 9.0 / 8.3 / 7.3 / 6.0 | **214** / 5.3 / 1.7 | 0.637 | 8.3 / 6.3 / 5.7 / 5.0 |
| S3-AC | 0.751 | 8.0 | **8.7 / 6.0 / 5.0** / 5.0 | 225 / **3.3** / 3.0 | 0.659 | 8.7 / 6.0 / 5.0 / 4.0 |
| BERT A | 0.505 | 8.3 | 12.7 / 10.3 / 9.0 / 8.0 | – | 0.654 | 8.7 / 5.7 / 4.3 / 3.0 |
| BERT B | 0.639 | 8.3 | 10.7 / 8.0 / 7.0 / 5.7 | – | 0.642 | 9.3 / 5.7 / 4.3 / 3.0 |
| **BERT C** | 0.635 | 11.0 | 10.7 / 7.0 / 5.3 / **4.7** | 206 / 5.0 / 0.3 | **0.708** | **6.7 / 4.0 / 2.7 / 2.7** |
| BERT D | 0.639 | 13.0 | 10.3 / 8.3 / 6.3 / 5.7 | 191 / 6.3 / 0.3 | 0.631 | 8.0 / 5.7 / 5.0 / 3.7 |

The production S3 October row is its time-split refit (seed 1 of S3-0). BERT routed thresholds come
from validation (run 12). The S3 routed thresholds come from the production recipe. So the routed
columns use different threshold rules.

- **On the gap, S3-B4k is the best local model** (AP, false scams). With referral at 10 to 20%, BERT C
  and S3-B4k are equal within one page.
- **On October, BERT C is clearly the best**, in AP and at every referral budget.
- **None of them reaches production detection at 5–10% LLM use.** Production routed misses 5 gap
  scams at 20.5% LLM use. At 10%, the best models miss 6.0 to 7.0.
- The gap has no human verdicts, and referred pages count as caught. The differences between the
  good models are 1 to 3 pages. They are not proven.

### Recommendation: the next research direction

1. **Keep production unchanged now.** No variant passed the pre-registered rule P. The best gains are
   a few pages, and some do not repeat on October.
2. **Freeze two candidates and test them once on the prospective holdout:** S3-B4k (λ = 0.25) as the
   S3 change, BERT C as the single BERT. Compare them with S3-0 in one pre-registered test with the
   same criteria (P, E1, E2). Do this when the holdout has enough scam pages, before any other
   tuning. This is the cheapest step that can give a real decision.
3. **Work on the shared blind spot: lookalike pages.** Every model misses them, and a second model
   does not help. S3 already has `brand_in_host`, `brand_in_title` and the matcher score, but the
   lookalike pages still pass. Many of them have little page content (run 12 tier L3). So a text
   model cannot see them. Proposed, in this order, with no new collection:
   1. A diagnostic on the existing features: for each gap and October lookalike (tiers L1 and L2),
      which brand and matcher signals fire, and why the trees do not use them.
   2. If the signals fire but the trees ignore them (too few lookalike training pages), test a
      lookalike rule or a mismatch feature: brand in the host or the page, host not in the `domains`
      of that brand, plus the matcher distance.
   3. If the signals do not fire, the gap is in the brand list or the matcher, not in the models.
4. **Do not add BERT D (or a second model) to the funnel for its errors alone.** The union gives 1 to
   2 scams more at 10–20% referral. That does not pay for a second model on the Pi.
5. **If PhreshPhish is used again, remove the shortcut first.** Use hostnames only, or sample benign
   and phishing rows with the same path share. Keep the 4k subset. The 20k subset gave nothing more
   in BERT (run 12) or in S3.
6. **Optional, no training:** a rank average of S3-B4k and BERT C as the referral score, on the existing
   predictions. It shows if a joint score does better than the union counts above. Run it only if the
   holdout test (step 2) needs a tie-breaker.

## Phase 2, run 12: larger international stage 1 (experiment D), three seeds (15 to 16 December 2026)

The user asked for experiment D: the C recipe with a stage 1 on about 20,000 international PhreshPhish
rows in place of 4,396. Code: `pp_scale.py` (subset), `transfer.py` (arm D and its checks),
`pp_compare.py` (evaluation, now with the 15% budget, payment pages, coverage-risk, distinct pages
and the referral trade-off), `lookalike_review.py` (lookalike tiers), `pp_plots.py` (coverage-risk
plot). Aggregates: `summary/pp-intl-d-subset.json`, `summary/pp-compare-run12.json`,
`summary/pp-targeted-abcd.json`, `summary/lookalike-review.json`, `summary/pp-coverage-risk-run12.png`
(no hostnames). The prospective holdout stayed sealed. No collector run, paid label or production
change was made.

### Summary

- **D is not better than C.** More international rows did not help.
  - October scam AP: D 0.631 (0.566 to 0.683), C 0.708. D − C = −0.077, interval −0.124 to −0.027.
  - Gap scam AP: D 0.639 (0.572 to 0.677), C 0.635. D − C = +0.003, interval −0.065 to 0.075.
- **D is less stable across seeds than C.** The AP range is 0.117 on October and 0.105 on the gap. For
  C it is 0.032 and 0.033.
- **Phishing and lookalike:** D catches the same October phishing pages as C (2 of 3 with all seeds).
  On the gap it catches 2 to 5 of 7 phishing pages (C 4 to 5). No arm catches a lookalike page.
- **False alarms:** D has fewer false casino decisions on legit gap pages (15.3 against 22.7) and
  fewer on login or payment pages (0.7 against 2.0). It has more false scam decisions on legit gap
  pages (13.0 against 11.0; D2 alone has 26).
- **Referral:** at equal budgets, D misses about 1 scam more than C on the gap and 1 to 2 more on
  October. To reach the missed-scam count of C at 10%, D needs 11.5 to 20.5% on the gap.
- **Recommendation:** keep C as the single-model recipe. Do not grow the international subset to
  50,000–100,000 rows (see below).

### Subset and stage 1

- **Download:** 51 more parquet files (24.65 GB) of the PhreshPhish train split (27.4 GB in all).
  Together with the run 10 files, this is almost all of the train split. No Hungarian row, no
  test-split row.
- **Checks** (the run 10 and run 11 rules, on the union of the old and new rows):

| Check (in this order) | Rows removed | Of which phish | Of them run 10 rows |
| --- | --- | --- | --- |
| Empty page (less than 100 characters of text) | 1,731 | 1,511 | 0 |
| Exact duplicate | 0 | 0 | 0 |
| Host or registered domain in the Trawler data | 71 | 25 | 0 |
| Kit title in a Trawler evaluation group | 1 | 1 | 0 |
| Near copy of an evaluation page (cosine ≥ 0.8) | 4 | 4 | 0 |
| Near copy of a Trawler training page (cosine ≥ 0.9) | 2 | 2 | 0 |
| Overlap with the 75 Hungarian rows of C | 2 | 1 | 0 |
| More than 2 near copies or rows of one kit title | 13,129 | 13,107 | 27 |
| Class balance (equal classes, run 10 rows first) | 1,396 | 0 | 0 |

- **Frozen:** 19,630 rows (9,815 phish, 9,815 benign), SHA-256 `50616b3e…9387c7d`. 4,369 run 10 rows
  are in it. The phish rows have 9,633 registered domains, 8,434 campaigns (domain or kit title), 615
  named targets and 51 languages (English 48.7%). The dates are 2024-07-03 to 2025-09-08.
- **Stage 1:** 19,130 training rows and 500 held-out rows (the same for all seeds), 1 epoch, batch 16,
  peak lr 5e-5, linear warmup over 10% of the 1,196 steps, then linear decay to 0.
- **Runtime and checks:**

| Seed | Stage 1 (minutes) | Held-out accuracy before → after | Fine-tuning (minutes) | Validation scam AP | All checks |
| --- | --- | --- | --- | --- | --- |
| 1 | 385.7 | 0.518 → 0.978 | 143.9 | 0.615 | passed |
| 2 | 395.1 | 0.462 → 0.978 | 142.3 | 0.528 | passed |
| 3 | 379.1 | 0.476 → 0.974 | 150.0 | 0.615 | passed |

  The checks are those of run 11, plus: stage 1 used the frozen subset and the planned held-out
  rows, it learned, and its loss is finite. D loads the stage-1 encoder of its own seed. The head
  start is the same as for A, B and C of that seed. The 75 Hungarian rows are the frozen rows.
- **Validation AP is not a guide here.** D has the best validation AP of all arms (mean 0.586, C
  0.538), but the worst October AP of the transfer arms. Validation has only 24 root scams.

### Standalone results (no LLM)

October test (1,896 pages, 39 scams) and gap (3,204 pages, 47 scams). Seed 1 to 3 per row; mean over
the seeds in the second table.

| Model | October AP | October phishing / lookalike / other | Gap AP | Gap phishing / lookalike / other | Gap scam P / R / F1 | Gap false scam on legit (login or payment) | Gap false casino on legit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | 0.645 | 2/3, 0/2, 14/34 | 0.677 | 2/7, 0/7, 17/33 | 0.905 / 0.404 / 0.559 | 2 (0) | 13 |
| D2 | 0.566 | 2/3, 0/2, 15/34 | 0.572 | 5/7, 0/7, 22/33 | 0.509 / 0.575 / 0.540 | 26 (1) | 6 |
| D3 | 0.683 | 2/3, 0/2, 20/34 | 0.668 | 5/7, 0/7, 24/33 | 0.725 / 0.617 / 0.667 | 11 (1) | 27 |

| Metric (mean, min–max) | October C | October D | Gap A | Gap B | Gap C | Gap D | Gap S3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scam AP | **0.708** (0.696–0.728) | 0.631 (0.566–0.683) | 0.505 | 0.639 | 0.635 (0.624–0.657) | 0.639 (0.572–0.677) | 0.752 |
| Scam F1 | 0.622 | 0.571 | 0.493 | 0.622 | 0.624 | 0.589 | 0.783 |
| Scam precision / recall | 0.791 / 0.513 | 0.751 / 0.470 | 0.684 / 0.390 | 0.739 / 0.539 | 0.699 / 0.567 | 0.713 / 0.532 | 0.800 / 0.766 |
| Phishing caught | 2.0 of 3 | 2.0 | 0.7 of 7 | 3.3 | 4.3 | 4.0 | 6 |
| Lookalike caught | 0 of 2 | 0 | 0 of 7 | 0 | 0 | 0 | 0 |
| Other scams caught | 18.0 of 34 | 16.3 | 17.7 of 33 | 22.0 | 22.3 | 21.0 | 30 |
| Casino precision / recall | 0.970 / 0.972 | 0.972 / 0.972 | 0.923 / 0.992 | 0.926 / 0.986 | 0.942 / 0.995 | 0.960 / 0.999 | 0.960 / 0.989 |
| False scam on legit | 5.3 | 6.3 | 8.3 | 8.3 | 11.0 | 13.0 | 8 |
| … on login or payment pages | 0.3 | 0.3 | 0 | 1.0 | 2.0 | 0.7 | 0 |
| False casino on legit | 4.3 | 3.7 | 30.0 | 28.3 | 22.7 | 15.3 | 15 |
| Coverage-risk area (50–100% coverage) | 0.0034 | 0.0045 | 0.0091 | 0.0062 | 0.0032 | 0.0033 | 0.0028 |

Payment pages had no false scam decision on October for any arm. The coverage-risk area is the mean
error rate of the kept pages when the most confident 50% to 100% of the pages keep the local
decision. Lower is better. The plot is `summary/pp-coverage-risk-run12.png`.

### Referral at fixed budgets (gap, mean of the seeds)

| Arm | Missed scams at 5 / 10 / 15 / 20% | Missed phishing + lookalike at 20% | Local false scam at 10% | Local false casino at 20% |
| --- | --- | --- | --- | --- |
| A | 12.7 / 10.3 / 9.0 / 8.0 | 6.7 | 0.3 | 15.3 |
| B | 10.7 / 8.0 / 7.0 / 5.7 | 4.7 | 0.3 | 10.7 |
| C | 10.7 / 7.0 / 5.3 / 4.7 | 4.0 | 1.0 | 1.3 |
| D | 10.3 / 8.3 / 6.3 / 5.7 | 5.3 | 0.7 | 1.3 |
| S3 | 10 / 9 / 7 / 6 | 4 | 0 | 0 |

The full cells (referred pages, referred errors with a Sonnet decision, remaining errors by type, 1%
to 20%) are in `summary/pp-compare-run12.json`.

### Referral trade-off: lower LLM use or better detection

"Budget x needs" = the smallest referral budget (0.5% steps, up to 40%) where x has no more missed
scams than y at the given budget. Distinct pages are counted over the three seed pairs.

| x vs y | Budget | Missed scams x / y | Local false scam x / y | Budget x needs, per seed (%) | Scams recovered / newly missed (distinct pages) | Phishing + lookalike recovered / newly missed |
| --- | --- | --- | --- | --- | --- | --- |
| D vs C, October | 5% | 8.0 / 6.7 | 0.3 / 0.0 | 7.0, 11.0, 3.5 | 5 / 8 | 0 / 1 |
| D vs C, October | 10% | 5.7 / 4.0 | 0.3 / 0.0 | 29.0, 16.0, 8.0 | 2 / 5 | 0 / 1 |
| D vs C, October | 20% | 3.7 / 2.7 | 0.0 / 0.0 | 38.0, >40, 8.0 | 1 / 2 | 0 / 1 |
| D vs C, gap | 5% | 10.3 / 10.7 | 1.7 / 1.0 | 3.5, 4.5, 4.5 | 6 / 6 | 3 / 2 |
| D vs C, gap | 10% | 8.3 / 7.0 | 0.7 / 1.0 | 11.5, 20.5, 12.0 | 1 / 4 | 0 / 3 |
| D vs C, gap | 15% | 6.3 / 5.3 | 0.7 / 0.7 | 14.5, 26.5, 12.0 | 2 / 4 | 0 / 2 |
| D vs C, gap | 20% | 5.7 / 4.7 | 0.3 / 0.3 | 14.5, 26.5, 21.0 | 2 / 4 | 0 / 3 |
| C vs S3, gap | 5% | 10.7 / 10 | 1.0 / 1 | 5.5, 6.0, 4.5 | 5 / 7 | 2 / 3 |
| C vs S3, gap | 10% | 7.0 / 9 | 1.0 / 0 | 8.0, 7.0, 5.0 | 5 / 3 | 3 / 1 |
| C vs S3, gap | 15% | 5.3 / 7 | 0.7 / 0 | 10.5, 9.5, 7.5 | 4 / 4 | 2 / 2 |
| C vs S3, gap | 20% | 4.7 / 6 | 0.3 / 0 | 12.5, 10.0, 12.5 | 4 / 4 | 2 / 2 |
| D vs S3, gap | 10% | 8.3 / 9 | 0.7 / 0 | 7.0, 9.0, 4.5 | 3 / 3 | 1 / 1 |
| D vs S3, gap | 20% | 5.7 / 6 | 0.3 / 0 | 13.0, 20.5, 12.0 | 3 / 3 | 1 / 2 |

- **C uses less LLM than S3 for the same referral detection on the gap.** C reaches the missed-scam
  count of S3 at 10% with 5 to 8%, and that of S3 at 20% with 10 to 12.5%. D needs more (4.5 to 9%
  and 12 to 20.5%).
- **The pages differ, not only the counts.** At 10%, C recovers 5 distinct scam pages that S3
  misses and newly misses 3 that S3 catches.

### Routed operating point (validation thresholds)

| Model | October LLM per 1,000 | October missed (of 39) | October false blocks | Gap LLM per 1,000 | Gap missed (of 47) | Gap missed phishing + lookalike (of 14) | Gap false blocks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | 89.7 | 5 | 0 | 92.7 | 9 | 5 | 0 |
| D2 | 194.1 | 4 | 0 | 196.3 | 6 | 4 | 1 |
| D3 | 290.6 | 3 | 2 | 284.6 | 4 | 4 | 0 |
| C (mean) | 181 | 2.7 | 1.0 | 206 | 5.0 | 4.0 | 0.3 |
| S3 (production thresholds) | – | – | – | 205.4 | 5 | 4 | 1 |

D − C routed LLM calls per 1,000: +10.5 on October (0.3 to 19.7), −14.5 on the gap (−25.5 to −1.2).
So the routed LLM share does not move in one direction.

### Paired recoveries and new errors (distinct pages next to page-seed observations)

Standalone. The cell is page-seed observations / distinct pages / distinct campaigns.

| Pair | Set | Phishing + lookalike recovered | Phishing + lookalike newly missed | Other scams recovered | Other scams newly missed | False scam on legit only x | Only y |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | Gap | 11 / 5 / 5 | 0 | 19 / 13 / 13 | 5 / 5 / 5 | 26 / 22 / 22 | 18 / 16 / 16 |
| D vs A | Gap | 10 / 6 / 6 | 0 | 24 / 15 / 15 | 14 / 12 / 12 | 33 / 30 / 30 | 19 / 16 / 16 |
| D vs C | October | 1 / 1 / 1 | 1 / 1 / 1 | 7 / 6 / 6 | 12 / 11 / 11 | 14 / 12 / 12 | 11 / 9 / 9 |
| D vs C | Gap | 2 / 2 / 2 | 3 / 3 / 3 | 12 / 7 / 7 | 16 / 11 / 11 | 27 / 27 / 27 | 21 / 19 / 19 |
| C vs S3 | Gap | 0 | 5 / 3 / 3 | 5 / 2 / 2 | 28 / 13 / 13 | 26 / 20 / 20 | 17 / 7 / 7 |
| D vs S3 | Gap | 0 | 6 / 4 / 4 | 6 / 2 / 2 | 33 / 17 / 17 | 38 / 32 / 32 | 23 / 8 / 8 |

The run 11 claim "11 unseen phishing or lookalike pages recovered against A" is 11 page-seed
observations of **5 distinct pages in 5 campaigns**. D vs C has more new misses than recoveries in
every column.

### Mean difference over the seeds (group bootstrap, 95% interval)

| Difference | Set | Scam AP | Standalone missed scams | Standalone false scam on legit | Routed LLM per 1,000 |
| --- | --- | --- | --- | --- | --- |
| D − C | October | **−0.077 (−0.124 to −0.027)** | +1.7 (−1.0 to 4.3) | +1.0 (−1.7 to 4.0) | +10.5 (0.3 to 19.7) |
| D − C | Gap | +0.003 (−0.065 to 0.075) | +1.7 (−3.3 to 6.3) | +2.0 (−2.7 to 6.7) | −14.5 (−25.5 to −1.2) |
| D − B | October | −0.011 (−0.074 to 0.058) | −0.7 (−3.3 to 1.7) | +1.7 (−2.0 to 5.7) | −2.1 (−13.1 to 7.6) |
| D − B | Gap | 0.000 (−0.060 to 0.065) | +0.3 (−4.0 to 4.3) | +4.7 (0.0 to 9.7) | −15.2 (−23.1 to −6.6) |
| D − A | Gap | +0.134 (0.044 to 0.225) | −6.7 (−12.7 to −1.7) | +4.7 (−0.3 to 10.0) | +22.1 (9.4 to 34.1) |

The interval keeps the seeds fixed, so it does not include the seed variation.

### Brand-search diagnostic (Step B pages)

| Model | 38 legit pages: false scam / false casino | Login or payment pages (19) | Official controls (7) | Brand-search scams (1 phishing, 2 lookalike): standalone / routed |
| --- | --- | --- | --- | --- |
| C1, C2, C3 (run 11) | 2/1, 2/1, 2/1 | 0, 0, 0 | 1, 1, 0 | 2/3, 3/3 (each) |
| D1, D2, D3 | 1/1, 2/1, 0/1 | 0, 0, 0 | 0, 0, 0 | 2/3, 3/3 (each) |
| S3 | 2/0 | 0 | 0 | 3/3, 3/3 |

D has slightly fewer false scam decisions here (0 to 2), and no false alarm on the official
controls. The sample is small (38 pages), so this is not a clear D effect.

### Lookalike definition review and sensitivity

`lookalike_review.py` puts the 85 lookalike pages in three tiers. The rules use stored fields only:

- **L1 (strong, 28 pages):** a layer or a human said phishing, or the page has a password, card or
  other-host form, or its campaign has a phishing page, or the confidence is high.
- **L2 (medium, 34 pages):** none of the L1 signs and none of the L3 signs. 5 of them have a conflict.
- **L3 (weak, 23 pages):** a layer or a human said benign or parked, or under 20 words of text, or a
  near copy of a benign or parked page, or low confidence with mirror reasons.

The gap has 2 L1, 2 L2 and 3 L3 lookalikes. October has 1 L1 and 1 L3. The labels stay as they are.
The four ambiguous pages keep their original labels. The tiers are a sensitivity grouping only.

| Gap scam AP (mean of the seeds) | Scams | A | B | C | D | S3 |
| --- | --- | --- | --- | --- | --- | --- |
| Original labels (primary) | 47 | 0.505 | 0.639 | 0.635 | 0.639 | 0.752 |
| Without L3 | 44 | 0.530 | 0.675 | 0.669 | 0.677 | 0.795 |
| Without L2 and L3 | 42 | 0.553 | 0.701 | 0.693 | 0.696 | 0.829 |
| L3 as legit | 44 | 0.530 | 0.675 | 0.669 | 0.677 | 0.795 |

On October, the AP of each arm changes by 0.002 to 0.015. **No conclusion changes.** All models gain
about the same. The lookalike pages are hard for every model, S3 included. The weak tier makes the
numbers lower, but it does not change the order.

### Should the international subset grow to 50,000–100,000 rows?

**No.** There are two reasons.

1. **It is not available under the current rules.** D read almost all of the PhreshPhish train
   split. After the checks, the split gives about 9,800 distinct phish pages. The near-copy and kit
   cap removed 13,107 phish rows, and these are copies of pages already in the subset. 50,000 phish
   rows would need copies (no new information), the test split (which must stay a test set), or
   another source.
2. **The curve is flat.** 4,396 → 19,630 rows gave no gap gain and an October loss, with less seed
   stability. Nothing suggests that 5 times more would help.

Better uses of the effort: Hungarian phishing campaigns (they gave the run 11 gain), lookalike
examples, and the S3 experiments of run 13.

### The 5–10% LLM objective

- **No single BERT model reaches production S3 detection at 5–10% LLM use.** Production S3 misses 5
  gap scams at 205 LLM calls per 1,000. At a 10% budget, C misses 7.0 and D 8.3. At 5%, both miss
  about 10.5.
- **At equal budgets, C is better than S3 with referral.** C at 5 to 8% equals S3 at 10%, and C at
  10 to 12.5% equals S3 at 20%. So C would cut the LLM share by about one half against S3 referral,
  not against the production funnel.
- These counts take the LLM decision as correct on every referred page, because the reference
  labels are LLM decisions. The gap has no human verdicts.

### Interpretation and recommendation

- **The international stage helps once.** The run 10 stage (4,396 rows) gave the gap gain over A.
  A 4.5 times larger stage gave nothing more. The Hungarian rows gave the October gain. So the
  missing knowledge is Hungarian and local, not more of the same international phishing.
- **D gets more confident.** It has fewer false casino decisions and fewer referred errors at low
  budgets, but it is less stable and loses October scams. Its validation AP looks best, so the
  validation fold is a weak guide for this choice.
- **Recommendation:**
  1. Keep C as the single-model candidate. Keep the D checkpoints for the error-overlap analysis
     of run 13, then they can go.
  2. Do not grow the international subset.
  3. Continue with S3 knowledge transfer (run 13).

## Phase 2, run 11: Hungarian PhreshPhish rows on top of B (experiment C), standalone and referral evaluation (14 to 15 December 2026)

The user asked for three things:

1. A standalone evaluation (no LLM) of the existing A and B checkpoints, with referral budgets.
2. A recheck of the audited Hungarian PhreshPhish rows.
3. Experiment C, with three seeds.

Code: `pp_hu.py` (recheck and freeze), `transfer.py` (arm C), `pp_compare.py` (standalone, referral,
routed and pairs), `pp_targeted.py` (brand-search diagnostic, run 11 mode). Aggregates:
`summary/pp-hu-subset.json`, `summary/pp-compare.json`, `summary/pp-targeted-abc.json` (no
hostnames). The prospective holdout stayed sealed. No collector run, paid label or production
change was made. Production S3 and the pack are unchanged.

### Summary

- **C is the best single-model recipe so far, but it does not reach production S3 standalone.**
  - Gap scam AP: C 0.635 (0.624 to 0.657). B is 0.639, A 0.505, S3 0.752.
  - October scam AP: C 0.708 (0.696 to 0.728). B is 0.642, A 0.654.
- **The Hungarian rows give the October gain that B did not give.** All three C seeds are better
  than their B pair (+0.080, +0.095, +0.024) and their A pair (+0.045, +0.047, +0.070). C − B on
  October is +0.066, with a bootstrap interval of 0.009 to 0.121. On the gap, C and B are equal
  (−0.003, interval −0.052 to 0.048).
- **C is much more stable across seeds.** The gap AP range is 0.033 for C, 0.094 for B and 0.140
  for A. On October it is 0.032, 0.076 and 0.052.
- **Unseen phishing campaigns:** standalone, C catches 4 to 5 of the 14 gap phishing and lookalike
  pages (B 3 to 4, A 0 to 1, S3 6). It catches 2 of the 5 October pages with all seeds. All these
  pages are from campaigns that are not in the training pages. No model catches a gap lookalike
  page standalone, S3 included.
- **Legit login pages:** C does not improve them. Standalone false scam decisions on the 579 gap
  login pages are 0, 4 and 1 for C (A 0, B 0 to 2, S3 0). With a referral budget of 5% or more, no
  C seed leaves a false scam on a login page.
- **Cost:** C has a few more standalone false scam decisions on legit pages: gap 11.0 (A 8.3, B
  8.3, S3 8), October 5.3 (A 2.7, B 4.7).
- **With referral, C is equal to or better than S3 at the same budget on the gap.** At a 10%
  budget, C leaves 6 to 8 missed scams and 9 to 12 local errors. S3 at the same budget leaves 9
  and 10. At 20%: C 4 to 5 and 5 to 8, S3 6 and 6. A2 and B3 keep 30 and 26 confident wrong casino
  decisions at 20%, which referral does not remove. The C seeds keep 0 to 3.
- **Routed (validation thresholds), gap:** C misses 4, 4 and 7 scams at 92 to 291 LLM calls per
  1,000 pages. S3 misses 5 at 205 per 1,000. Over the seeds, C has 0.3 false blocks and S3 has 1.

### Hungarian subset: recheck and freeze

The input was the 110 audited rows from the Phase 1 pilot (58 phish in 48 campaigns, 52 benign). The checks ran
in this order. They used the run 10 rules and also the gap pages and the international subset.

| Check (in this order) | Rows removed | Of which scam |
| --- | --- | --- |
| Empty page (less than 100 characters of text) | 0 | 0 |
| Exact duplicate inside the subset | 0 | 0 |
| Host or registered domain in the Trawler data (5 of them in evaluation data) | 29 | 5 |
| Scam kit title in a Trawler evaluation group | 0 | 0 |
| Near copy of an evaluation page (cosine ≥ 0.8: October test and later, gap, Step B) | 4 | 4 |
| Near copy of a Trawler training page (cosine ≥ 0.9) | 0 | 0 |
| Overlap with the international subset (host, domain, same text, cosine ≥ 0.9) | 2 | 2 |
| More than 2 rows of one domain, kit title or near-copy cluster | 0 | 0 |

- **Frozen:** 75 rows (47 scam, 28 legit), SHA-256 `31200581…448a115`.
  - The scam rows have 43 registered domains, 37 kit titles and 42 campaigns (domain or kit title),
    with 17 distinct targets. 21 rows have no target or "other".
  - The page dates are 2024-07-10 to 2025-11-05. 8 scam rows and 6 legit rows have a password field.
- **Max cosine** to the evaluation pages before the check: 0.918. Max cosine to the international
  subset: 0.515.
- **Label conflict (data-quality caveat):** the 4 near-copy removals are not scam leaks. PhreshPhish
  labels them phish. The Trawler copies are labelled parked (3 pages, cosine 0.82 to 0.84) or benign
  (1 page, cosine 0.90 to a gap page and 0.92 to a Step B page). The rule removed them. This shows
  that the PhreshPhish labels are not verified for Trawler's task.
- **Fixed fold-2 Trawler training split:** 4,545 pages. It has 28 phishing pages in 17 campaigns,
  47 lookalike pages in 27 campaigns and 92 other scam pages in 51 campaigns. All time-train pages
  together have 40 phishing pages in 25 campaigns. So C adds 47 phish pages in 42 campaigns to 28
  in 17, which is 1.7 times the pages and 2.5 times the campaigns.
- **The holdout was not read.** When the holdout is unsealed, run the same overlap check of the 75
  rows against it before the holdout is used to judge C.

### Implementation finding: the holdout cut dropped the extra rows

The first C start logged "train 4545". `common.load()` drops every row without a valid
`first_scan`, and the run 6 strict cut counts such a row as a holdout row. The PhreshPhish rows have
no `first_scan`, so all 75 rows were dropped without a message. I stopped the run before a
checkpoint was saved. Arm C now loads the extra file directly. It stops if a row has no date before
2026-12-08, and it stops if the training row count is not 4,545 + 75. `finetune.py` and
`common.py` are unchanged. Run 10 used no extra rows, so it is not affected. The pilot A/B in
the Phase 1 report used `--extra` before the run 6 cut, so it is not affected either.

### Design and validity

- **C** = the B stage-1 encoder of the same seed, then Trawler fine-tuning on the 4,545 fold-2
  rows plus the 75 Hungarian rows (scam = scam, benign = legit). The class weights are computed
  again on the 4,620 rows. The extra rows change the batch order and add about 10 optimizer steps.
- **The same for A, B and C:** the seeds 1 to 3, the head start values, the backbone, the recipe
  (mmBERT-base, plain, 512 tokens, 2 epochs, lr 5e-5, batch 16, class weights), the 1,120
  validation pages, the threshold rule, and the October (1,896) and gap (3,204) evaluation pages.
- **Checks for each C seed (all passed):**
  - The head start hash is the same as for A and B of the same seed.
  - The head hash after the encoder load is the same as before it.
  - The loaded encoder is the saved stage-1 encoder of that seed.
  - The Hungarian file hash is the frozen hash, and 75 rows were loaded.
  - The run trained on 4,620 rows.
  - The log has no traceback and no NaN.
  - 32 validation pages scored again agree with the saved scores.
- **Training time:** 153, 152 and 150 minutes. A Dev Box restart stopped the first evaluation run
  during the gap scoring of C3. No training was lost, and the evaluation ran again from the start.
- **Validation scam AP:** A 0.533, 0.448, 0.452; B 0.551, 0.421, 0.580; C 0.516, 0.512, 0.587.

### How to read the results

- **Standalone** = the argmax class, no LLM. This is the deployment case with zero referrals.
- **Referral at budget b** = the b share of pages with the lowest max probability goes to the LLM.
  The other pages keep the local decision.
- **Reference labels** are the stored LLM-pipeline decisions. The gap has 937 Sonnet labels and no
  human verdict. October has 498 deep labels (up to Sonnet) and 14 human verdicts. A referred error
  is "corrected" only by construction, because the reference is the LLM decision. So the tables keep
  apart: referred pages, referred errors, referred errors with a stored Sonnet decision, and
  referred errors with a human verdict.
- **Login page** = a legit page whose form line has a password field: 282 October pages and 579 gap
  pages.
- **Unseen campaign** = a group that is not in the time-train pages. All 5 October and all 14 gap
  phishing and lookalike pages are unseen.

### Standalone results (no LLM)

**October test** (1,896 pages: 1,713 legit, 144 casino, 39 scams: 3 phishing, 2 lookalike, 34
other). Confusion rows are true legit, casino, scam. Columns are predicted legit, casino, scam.

| Model | Scam AP | Phishing | Lookalike | Other | Scam P / R / F1 | Casino P / R | False scam on legit (login) | False casino on legit | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.683 | 0/3 | 0/2 | 17/34 | 0.809 / 0.436 / 0.567 | 0.972 / 0.972 | 4 (0) | 4 | [[1705,4,4],[4,140,0],[22,0,17]] |
| A2 | 0.649 | 0/3 | 0/2 | 18/34 | 0.900 / 0.462 / 0.610 | 0.972 / 0.979 | 2 (0) | 4 | [[1707,4,2],[3,141,0],[21,0,18]] |
| A3 | 0.631 | 1/3 | 0/2 | 16/34 | 0.895 / 0.436 / 0.586 | 0.959 / 0.972 | 2 (0) | 5 | [[1706,5,2],[4,140,0],[21,1,17]] |
| B1 | 0.648 | 2/3 | 0/2 | 14/34 | 0.800 / 0.410 / 0.542 | 0.986 / 0.958 | 3 (0) | 2 | [[1708,2,3],[5,138,1],[23,0,16]] |
| B2 | 0.601 | 1/3 | 1/2 | 16/34 | 0.750 / 0.462 / 0.571 | 0.979 / 0.972 | 6 (0) | 3 | [[1704,3,6],[4,140,0],[21,0,18]] |
| B3 | 0.677 | 1/3 | 0/2 | 18/34 | 0.792 / 0.487 / 0.603 | 0.972 / 0.972 | 5 (0) | 4 | [[1704,4,5],[4,140,0],[20,0,19]] |
| C1 | 0.728 | 2/3 | 0/2 | 17/34 | 0.826 / 0.487 / 0.613 | 0.979 / 0.972 | 4 (0) | 3 | [[1706,3,4],[4,140,0],[20,0,19]] |
| C2 | 0.696 | 2/3 | 0/2 | 18/34 | 0.741 / 0.513 / 0.606 | 0.972 / 0.972 | 7 (1) | 4 | [[1702,4,7],[4,140,0],[19,0,20]] |
| C3 | 0.701 | 2/3 | 0/2 | 19/34 | 0.808 / 0.538 / 0.646 | 0.959 / 0.972 | 5 (0) | 6 | [[1702,6,5],[4,140,0],[18,0,21]] |

**Gap** (3,204 pages: 2,796 legit, 361 casino, 47 scams: 7 phishing, 7 lookalike, 33 other).

| Model | Scam AP | Phishing | Lookalike | Other | Scam P / R / F1 | Casino P / R | False scam on legit (login) | False casino on legit | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.561 | 1/7 | 0/7 | 22/33 | 0.719 / 0.489 / 0.582 | 0.935 / 0.992 | 9 (0) | 25 | [[2762,25,9],[3,358,0],[24,0,23]] |
| A2 | 0.421 | 0/7 | 0/7 | 14/33 | 0.667 / 0.298 / 0.412 | 0.918 / 0.989 | 7 (0) | 32 | [[2757,32,7],[4,357,0],[33,0,14]] |
| A3 | 0.533 | 1/7 | 0/7 | 17/33 | 0.667 / 0.383 / 0.486 | 0.916 / 0.995 | 9 (0) | 33 | [[2754,33,9],[2,359,0],[29,0,18]] |
| B1 | 0.681 | 3/7 | 0/7 | 21/33 | 0.800 / 0.511 / 0.623 | 0.947 / 0.983 | 6 (0) | 20 | [[2770,20,6],[6,355,0],[23,0,24]] |
| B2 | 0.587 | 3/7 | 0/7 | 20/33 | 0.590 / 0.489 / 0.535 | 0.917 / 0.983 | 14 (2) | 32 | [[2750,32,14],[4,355,2],[24,0,23]] |
| B3 | 0.650 | 4/7 | 0/7 | 25/33 | 0.829 / 0.617 / 0.707 | 0.916 / 0.992 | 5 (0) | 33 | [[2758,33,5],[2,358,1],[18,0,29]] |
| C1 | 0.657 | 5/7 | 0/7 | 22/33 | 0.818 / 0.575 / 0.675 | 0.992 / 0.995 | 5 (0) | 3 | [[2788,3,5],[1,359,1],[20,0,27]] |
| C2 | 0.624 | 4/7 | 0/7 | 23/33 | 0.628 / 0.575 / 0.600 | 0.918 / 0.992 | 15 (4) | 32 | [[2749,32,15],[2,358,1],[20,0,27]] |
| C3 | 0.625 | 4/7 | 0/7 | 22/33 | 0.650 / 0.553 / 0.598 | 0.916 / 0.997 | 13 (1) | 33 | [[2750,33,13],[0,360,1],[21,0,26]] |
| S3 | 0.752 | 6/7 | 0/7 | 30/33 | 0.800 / 0.766 / 0.783 | 0.960 / 0.989 | 8 (0) | 15 | [[2773,15,8],[3,357,1],[11,0,36]] |

S3 also has one false scam on a casino page. C1 has only 3 false casino decisions on legit gap
pages. The other eight BERT models have 20 to 33. Only one seed shows this, so it is not a clear
C effect.

**Mean over the three seeds (min to max)**

| Metric | October A | October B | October C | Gap A | Gap B | Gap C | Gap S3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scam AP | 0.654 (0.631–0.683) | 0.642 (0.601–0.677) | **0.708** (0.696–0.728) | 0.505 (0.421–0.561) | 0.639 (0.587–0.681) | 0.635 (0.624–0.657) | 0.752 |
| Scam F1 | 0.588 | 0.572 | 0.622 | 0.493 | 0.622 | 0.624 | 0.783 |
| Scam precision | 0.868 | 0.781 | 0.791 | 0.684 | 0.739 | 0.699 | 0.800 |
| Scam recall | 0.444 | 0.453 | 0.513 | 0.390 | 0.539 | 0.567 | 0.766 |
| Phishing caught | 0.3 of 3 | 1.3 | 2.0 | 0.7 of 7 | 3.3 | 4.3 | 6 |
| Lookalike caught | 0 of 2 | 0.3 | 0 | 0 of 7 | 0 | 0 | 0 |
| Other scams caught | 17.0 of 34 | 16.0 | 18.0 | 17.7 of 33 | 22.0 | 22.3 | 30 |
| Casino precision / recall | 0.968 / 0.975 | 0.979 / 0.968 | 0.970 / 0.972 | 0.923 / 0.992 | 0.926 / 0.986 | 0.942 / 0.995 | 0.960 / 0.989 |
| False scam on legit | 2.7 | 4.7 | 5.3 | 8.3 | 8.3 | 11.0 | 8 |
| … of them on login pages | 0 | 0 | 0.3 | 0 | 0.7 | 1.7 | 0 |
| False casino on legit | 4.3 | 3.0 | 4.3 | 30.0 | 28.3 | 22.7 | 15 |

### Referral at fixed budgets

Cell format: **referred pages / referred errors / with a Sonnet decision / with a human verdict ‖
remaining local errors / missed scams / missed phishing + lookalike / false scam / false scam on
login / false casino / missed casino.**

**October**

| Model | 1% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| A1 | 19/11/9/0 ‖ 23/16/5/1/0/3/3 | 95/20/15/3 ‖ 14/9/2/0/0/2/3 | 190/25/18/5 ‖ 9/4/1/0/0/2/3 | 380/29/19/8 ‖ 5/3/1/0/0/2/0 |
| A2 | 19/7/5/1 ‖ 23/17/4/0/0/3/3 | 95/17/13/2 ‖ 13/10/3/0/0/2/1 | 190/20/14/4 ‖ 10/7/1/0/0/2/1 | 380/25/16/7 ‖ 5/3/0/0/0/2/0 |
| A3 | 19/7/6/1 ‖ 26/18/3/2/0/3/3 | 95/21/17/3 ‖ 12/7/2/0/0/2/3 | 190/23/19/3 ‖ 10/6/2/0/0/2/2 | 380/27/20/6 ‖ 6/3/0/0/0/2/1 |
| B1 | 19/10/9/0 ‖ 24/17/3/2/0/2/4 | 95/20/16/2 ‖ 14/9/1/0/0/2/3 | 190/26/20/4 ‖ 8/5/0/0/0/2/1 | 380/28/20/6 ‖ 6/4/0/0/0/2/0 |
| B2 | 19/8/6/0 ‖ 26/16/3/4/0/3/3 | 95/19/12/3 ‖ 15/10/2/0/0/3/2 | 190/25/15/6 ‖ 9/6/0/0/0/2/1 | 380/30/19/7 ‖ 4/2/0/0/0/2/0 |
| B3 | 19/10/6/2 ‖ 23/14/2/2/0/4/3 | 95/19/11/4 ‖ 14/9/2/0/0/3/2 | 190/23/13/6 ‖ 10/6/0/0/0/3/1 | 380/27/16/7 ‖ 6/3/0/0/0/2/1 |
| C1 | 19/9/9/0 ‖ 22/14/3/2/0/3/3 | 95/21/15/3 ‖ 10/6/0/0/0/2/2 | 190/24/17/4 ‖ 7/3/0/0/0/2/2 | 380/26/18/5 ‖ 5/2/0/0/0/2/1 |
| C2 | 19/9/5/1 ‖ 25/15/2/3/0/4/3 | 95/24/15/4 ‖ 10/6/0/0/0/2/2 | 190/26/16/4 ‖ 8/5/0/0/0/1/2 | 380/32/20/6 ‖ 2/2/0/0/0/0/0 |
| C3 | 19/7/4/2 ‖ 26/14/2/4/0/6/2 | 95/22/14/3 ‖ 11/8/1/0/0/2/1 | 190/26/16/5 ‖ 7/4/0/0/0/2/1 | 380/27/16/6 ‖ 6/4/0/0/0/2/0 |

**Gap** (no human verdicts, so the fourth referred number is always 0)

| Model | 1% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| A1 | 33/12/9/0 ‖ 49/20/12/4/0/24/1 | 161/28/23/0 ‖ 33/11/9/2/0/20/0 | 321/34/28/0 ‖ 27/8/7/0/0/19/0 | 641/40/34/0 ‖ 21/7/7/0/0/14/0 |
| A2 | 33/16/11/0 ‖ 60/26/13/2/0/31/1 | 161/26/21/0 ‖ 50/17/8/2/0/31/0 | 321/29/23/0 ‖ 47/15/8/1/0/31/0 | 641/36/29/0 ‖ 40/10/7/0/0/30/0 |
| A3 | 33/13/7/0 ‖ 60/23/13/3/0/33/1 | 161/48/39/0 ‖ 25/10/8/1/0/14/0 | 321/57/47/0 ‖ 16/8/7/0/0/8/0 | 641/64/53/0 ‖ 9/7/6/0/0/2/0 |
| B1 | 33/16/14/0 ‖ 39/15/10/4/0/15/5 | 161/32/27/0 ‖ 23/10/8/1/0/10/2 | 321/36/30/0 ‖ 19/9/8/0/0/9/1 | 641/42/36/0 ‖ 13/7/6/0/0/6/0 |
| B2 | 33/14/9/0 ‖ 62/18/10/8/1/32/5 | 161/45/38/0 ‖ 31/12/8/4/1/14/1 | 321/64/54/0 ‖ 12/8/7/0/0/3/1 | 641/72/61/0 ‖ 4/4/3/0/0/0/0 |
| B3 | 33/6/3/0 ‖ 53/16/10/3/0/32/3 | 161/16/12/0 ‖ 43/10/8/1/0/31/1 | 321/21/17/0 ‖ 38/7/6/1/0/30/0 | 641/26/22/0 ‖ 33/6/5/1/0/26/0 |
| C1 | 33/9/7/0 ‖ 21/15/9/4/0/2/1 | 161/18/13/0 ‖ 12/11/9/1/0/0/0 | 321/21/16/0 ‖ 9/8/7/1/0/0/0 | 641/25/19/0 ‖ 5/5/4/0/0/0/0 |
| C2 | 33/19/14/0 ‖ 51/18/10/8/2/25/0 | 161/46/36/0 ‖ 24/12/9/1/0/11/0 | 321/58/47/0 ‖ 12/6/5/1/0/5/0 | 641/62/50/0 ‖ 8/5/5/0/0/3/0 |
| C3 | 33/15/12/0 ‖ 53/15/8/8/0/30/1 | 161/55/46/0 ‖ 13/9/5/2/0/2/1 | 321/59/50/0 ‖ 9/7/5/1/0/1/0 | 641/62/53/0 ‖ 6/4/3/1/0/1/0 |
| S3 | 33/10/7/0 ‖ 28/11/8/6/0/8/3 | 161/26/20/0 ‖ 12/10/7/1/0/1/0 | 321/28/21/0 ‖ 10/9/7/0/0/1/0 | 641/32/24/0 ‖ 6/6/4/0/0/0/0 |

Notes:

- **A and B cannot fix their confident casino errors by referral.** On the gap, A2 and B3 still
  have 30 and 26 false casino decisions at 20%. The C seeds have 0 to 5 at 10% and 0 to 3 at 20%.
  This is the main reason why the remaining errors of C are near those of S3.
- **Phishing and lookalike pages that stay local:** on the gap, 3 to 5 stay wrong at 20% for C and
  4 for S3. These are confident wrong decisions, so referral does not reach them. All 7 gap
  lookalikes are missed standalone by every model.
- **October:** at 5%, C leaves 0 to 1 missed phishing or lookalike page, A 2 to 3, B 1 to 2.

### Routed operating point (validation thresholds, as in run 10)

| Model | October LLM per 1,000 | October missed scams (of 39) | October false blocks | Gap LLM per 1,000 | Gap missed scams (of 47) | Gap missed phishing + lookalike (of 14) | Gap legit pages to the LLM | Gap false blocks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 158.8 | 6 | 1 | 202.2 | 8 | 6 | 591 | 0 |
| A2 | 153.5 | 5 | 1 | 184.1 | 14 | 5 | 525 | 22 |
| A3 | 98.1 | 4 | 2 | 121.1 | 8 | 7 | 332 | 13 |
| B1 | 243.1 | 3 | 2 | 250.6 | 5 | 4 | 741 | 6 |
| B2 | 226.3 | 2 | 2 | 245.9 | 3 | 2 | 725 | 0 |
| B3 | 111.3 | 6 | 2 | 122.7 | 9 | 7 | 337 | 1 |
| C1 | 217.3 | 1 | 2 | 233.5 | 4 | 4 | 676 | 0 |
| C2 | 243.7 | 2 | 0 | 291.2 | 4 | 4 | 860 | 1 |
| C3 | 81.8 | 5 | 1 | 92.4 | 7 | 4 | 230 | 0 |
| S3 (production thresholds) | – | – | – | 205.4 | 5 | 4 | 598 | 1 |

The threshold rule picks very different LLM shares for the C seeds (82 to 291 per 1,000). The
fixed referral budgets above are the fairer comparison of the trade-off.

### Paired recoveries and new errors (sum over the three seed pairs)

"Recovered" = x catches it and y does not. "New" = y catches it and x does not. Standalone uses the
argmax. Routed counts a scam as caught when it is not dropped.

| Pair | Set | Phishing + lookalike recovered / new (all unseen) | Other scams recovered / new | False scam on legit: only x / only y | Login: only x / only y | False casino on legit: only x / only y |
| --- | --- | --- | --- | --- | --- | --- |
| B vs A | October | 4 / 0 | 9 / 12 | 12 / 6 | 0 / 0 | 0 / 4 |
| C vs A | October | 5 / 0 | 12 / 9 | 14 / 6 | 1 / 0 | 5 / 5 |
| C vs B | October | 3 / 2 | 11 / 5 | 13 / 11 | 1 / 0 | 5 / 1 |
| B vs A | Gap | 8 / 0 | 20 / 7 | 18 / 18 | 2 / 0 | 2 / 7 |
| C vs A | Gap | 11 / 0 | 19 / 5 | 26 / 18 | 5 / 0 | 4 / 26 |
| C vs B | Gap | 4 / 1 | 9 / 8 | 25 / 17 | 5 / 2 | 3 / 20 |

Routed, gap:

- C vs A: phishing + lookalike 6 recovered, 0 new; other scams 11 recovered, 2 new. False blocks:
  0 only for C, 34 only for A.
- C vs B: phishing + lookalike 4 recovered, 3 new; other scams 2 recovered, 1 new. False blocks:
  1 only for C, 7 only for B.

Routed, October, C vs B: other scams 5 recovered, 2 new. False blocks: 0 only for C, 3 only for B.

Against S3 on the gap (standalone):

- S3 catches 1 to 2 phishing or lookalike pages that each C seed misses. No C seed catches one that
  S3 misses.
- S3 catches 9 to 10 other scams that each C seed misses. Each C seed catches 1 to 2 that S3 misses.
- Routed, C and S3 recover the same number of phishing or lookalike pages from each other (2/2,
  1/1, 2/2).

### Mean difference over the seeds (group bootstrap, 95% interval)

| Difference | Set | Scam AP | Standalone missed scams | Standalone false scam on legit | Routed LLM per 1,000 |
| --- | --- | --- | --- | --- | --- |
| B − A | October | −0.012 (−0.079 to 0.060) | −0.3 (−3.7 to 3.0) | +2.0 (−1.0 to 5.0) | +56.8 (45.5 to 68.5) |
| B − A | Gap | +0.134 (0.063 to 0.214) | −7.0 (−12.3 to −2.0) | 0.0 (−4.0 to 4.0) | +37.2 (26.8 to 47.4) |
| C − A | October | +0.054 (−0.019 to 0.131) | −2.7 (−6.0 to 0.7) | +2.7 (0.0 to 6.0) | +44.1 (32.9 to 56.1) |
| C − A | Gap | +0.131 (0.059 to 0.214) | −8.3 (−13.7 to −4.0) | +2.7 (−2.0 to 7.3) | +36.5 (26.1 to 46.4) |
| C − B | October | **+0.066 (0.009 to 0.121)** | −2.3 (−5.7 to 0.3) | +0.7 (−2.7 to 4.3) | −12.7 (−22.7 to −2.8) |
| C − B | Gap | −0.003 (−0.052 to 0.048) | −1.3 (−4.7 to 2.3) | +2.7 (−1.3 to 6.7) | −0.7 (−12.3 to 8.7) |

The interval resamples the evaluation groups and keeps the three seeds fixed. So it does not
include the seed variation. Only 5 October and 14 gap pages are phishing or lookalike.

### Brand-search diagnostic (Step B pages, not in any training set)

| Model | 38 legit pages: false scam / false casino | Login or payment pages (19) | Official controls (7) | Brand-search scams (1 phishing, 2 lookalike): standalone / routed |
| --- | --- | --- | --- | --- |
| A1, A2, A3 | 2/1, 2/0, 2/0 | 0, 0, 0 | 0, 0, 0 | 2/3, 3/3 (each) |
| B1, B2, B3 | 2/0, 1/0, 2/1 | 0, 0, 0 | 1, 0, 1 | 2/3, 3/3 (each) |
| C1, C2, C3 | 2/1, 2/1, 2/1 | 0, 0, 0 | 1, 1, 0 | 2/3, 3/3 (each) |
| S3 | 2/0 | 0 | 0 | 3/3, 3/3 |

C does not change this diagnostic. C3 drops more legit pages and sends fewer to the LLM (29 drop,
9 LLM), which matches its low LLM share.

### Interpretation

- **The Hungarian phishing campaigns help.** The evidence is October AP (all three seeds better
  than B and A), the standalone phishing catches (October 2 of 3 with every seed, gap 4 to 5 of 7),
  and the paired counts (11 unseen phishing or lookalike pages recovered against A on the gap, 0
  lost). The gain on the gap over B is small. B already got most of the gap gain from the
  international data.
- **The two sources add different things.** The international stage gave the gap gain (run 10).
  The Hungarian rows give the October gain and the stability. B alone did not give either of
  these.
- **Lookalikes stay unsolved.** No model catches a gap lookalike page standalone, S3 included. The
  Hungarian rows are phishing pages, so this is expected. Lookalike recall needs other data or the
  brand pack.
- **Login pages:** the Hungarian rows did not cut false alarms on legit login pages. There is a
  small rise in the standalone count (gap 0 → 0 to 4 of 579). A 5% referral removes it. This
  agrees with the label-conflict caveat above.
- **Confidence:** the evaluation has few phishing pages (5 and 14), and the gap has no human
  verdicts. The C − B October interval does not include seed variation. Three seeds agree, but the
  holdout is the real test.

### Recommendation

1. **Use C as the training recipe for the single-model candidate:** international stage 1, then
   Trawler plus the 75 audited Hungarian rows. It is the best or equal-best arm on scam AP, scam
   recall, scam F1, phishing catches and routed missed scams. It is also the most stable arm. It
   is worse on standalone false scam decisions on legit pages, and A has the best scam precision. The best
   seed by validation AP is C3 (0.587), and the best by gap AP is C1. Do not choose a deployment
   seed from the evaluation pages.
2. **Do not deploy C as a standalone replacement for S3.** Standalone, C is still 0.117 gap AP
   below S3, and it catches 57% of the gap scams against 77% for S3.
3. **C with referral is the closest match to the target so far.** On the gap, a 10% budget (100
   LLM calls per 1,000 pages) leaves 6 to 8 missed scams. S3 leaves 9 at the same budget, and 5 at
   its production routing (205 per 1,000). A 20% budget (200 per 1,000) leaves 4 to 5 for C. So C
   matches production S3 at about the same LLM share, and it is better than S3 at an equal budget.
   It does not yet cut the LLM share much below today. These counts take the LLM decision on a
   referred page as correct, because the reference labels are LLM decisions. The production change
   stays out of scope.
4. **Next test:** score C on the prospective holdout when it is unsealed. First run the overlap
   check of the 75 Hungarian rows against the holdout. Fix the deployment seed and the referral
   budget before the holdout is read.
5. **Next data:** the weak class is now lookalike (0 of 7 gap pages standalone). A larger
   international subset is still an open question. The C − B gap result does not show that more
   international phishing data helps further, but it does not exclude it.

## Phase 2, run 10: PhreshPhish transfer experiment, three seed pairs (11 to 12 December 2026)

The user approved the targeted PhreshPhish download and the full three-seed experiment on the Dev
Box. The tagged-search path is closed, and the optional 22-page batch is skipped. Code:
`pp_intl.py` (subset), `transfer.py` (training), `pp_eval.py` (evaluation), `pp_targeted.py`
(Step B false-alarm diagnostic). Aggregates: `summary/pp-intl-subset.json`,
`summary/pp-transfer.json`, `summary/pp-targeted.json` (no hostnames). The prospective holdout
stayed sealed: no step read a page with a first scan at or after 2026-12-08T00:00:00Z.

### The frozen external subset (commit a9dba91, before any training)

- **Source:** Hugging Face `phreshphish/phreshphish`, train split only (CC BY 4.0, anti-phishing
  research). The metadata of all 56 train files was read (47 MB). The HTML came from 5 files
  (2.75 GB), which gave 7,000 candidates.
- **Subset:** 4,396 rows, 2,198 phish and 2,198 benign. SHA-256 `af73f865…cfa16e`. Page dates
  2024-07-04 to 2025-09-08.
- **Languages:** no Hungarian row. en 2,279, ja 1,208, fr 150, pt 124, it 124, de 112, es 106, other
  293. The phish rows are mostly ja (844) and en (765).
- **Diversity of the phish rows:** 189 named targets, but 1,662 rows have no target or "other". 2,016
  registered domains and 1,737 campaigns (registered domain or kit title). The benign rows have 2,065
  registered domains. 454 rows have a password field.

| Overlap or quality check (in this order) | Rows removed | Of which phish |
| --- | --- | --- |
| Empty page (less than 100 characters of text) | 269 | 208 |
| Exact duplicate (`sha256`) | 0 | 0 |
| Host or registered domain in the Trawler data (exclude file, research store) | 36 | 13 |
| Kit title in a Trawler evaluation group | 0 | 0 |
| Near copy of an evaluation page (cosine ≥ 0.8: October test, gap, Step B) | 0 | 0 |
| Near copy of a Trawler training page (cosine ≥ 0.9) | 0 | 0 |
| More than 2 rows in one near-copy cluster | 1,083 | 1,081 |
| Class balance (benign rows above the phish count) | 1,216 | 0 |

The checks used only pre-holdout Trawler pages: 1,896 October test pages, 3,204 gap pages, 49 Step
B pages and 5,665 training pages.

### Design and validity

- **One fixed Trawler split for all pairs:** GroupKFold(5, shuffle, random_state 2), fold 2. 4,545
  training rows and 1,120 validation rows. The October test (1,896 pages) and the gap (3,204 pages)
  are the evaluation pages.
- **Same recipe for A and B:** mmBERT-base, plain input, 512 tokens, 2 epochs, lr 5e-5, batch 16,
  class weights. The seed sets the head start and the data order.
- **B only:** before the Trawler training, the encoder trains 1 epoch on the subset (phish = scam,
  benign = legit). 250 subset rows are held out. Then B gets a new head with the same start values
  as A, and only the encoder weights are loaded.
- **A seed 1:** the locked f2 checkpoint is reused. Its training rows, its validation index, its
  seed and its settings match. The code and library versions are the same as at its training.
- **Checks for each pair (all passed):**
  - The head start hash of B is the same as that of A.
  - The head hash after the encoder load is the same as before it.
  - The encoder that B loaded is the encoder that stage 1 saved.
  - The logs have no traceback and no NaN.
  - For each new checkpoint, 32 validation pages scored again agree with the saved validation
    scores (max difference ≤ 1e-4).

| Seed | Stage 1 time | Held-out subset accuracy, before → after | B training | A training |
| --- | --- | --- | --- | --- |
| 1 | 94 min | 0.576 → 0.960 | 149 min | (locked f2, 168 min) |
| 2 | 95 min | 0.508 → 0.964 | 162 min | 161 min |
| 3 | 98 min | 0.408 → 0.960 | 160 min | 164 min |

The total compute was about 18 hours on the Dev Box CPU.

### Results for each seed pair

The thresholds come from the validation fold of each model (the same rule as in the earlier runs). A
scam is missed when the route is "drop". A false block is a non-casino page on the casino route.

**October test (1,896 pages: 39 scams, of which 3 phishing and 2 lookalike)**

| Model | Scam AP | LLM per 1,000 | Missed phishing + lookalike (of 5) | Missed other scams (of 34) | Legit pages to the LLM | False blocks |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.683 | 158.8 | 0 | 6 | 263 | 1 |
| B1 | 0.648 | 243.1 | 0 | 3 | 415 | 2 |
| A2 | 0.649 | 153.5 | 0 | 5 | 241 | 1 |
| B2 | 0.601 | 226.3 | 0 | 2 | 383 | 2 |
| A3 | 0.631 | 98.1 | 0 | 4 | 148 | 2 |
| B3 | 0.677 | 111.3 | 0 | 6 | 169 | 2 |

**Gap (3,204 pages: 47 scams, of which 7 phishing and 7 lookalike; 361 casino)**

| Model | Scam AP | LLM per 1,000 | Missed phishing + lookalike (of 14) | Missed other scams (of 33) | Legit pages to the LLM | False blocks |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.561 | 202.2 | 6 | 2 | 591 | 0 |
| B1 | 0.681 | 250.6 | 4 | 1 | 741 | 6 |
| A2 | 0.421 | 184.1 | 5 | 9 | 525 | 22 |
| B2 | 0.587 | 245.9 | 2 | 1 | 725 | 0 |
| A3 | 0.533 | 121.1 | 7 | 1 | 332 | 13 |
| B3 | 0.650 | 122.7 | 7 | 2 | 337 | 1 |
| Production S3 | 0.752 | 205.4 | 4 | 1 | 598 | 1 |

No model sent a scam to the casino route.

**Paired changes, B against A of the same seed**

| | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| October: phishing + lookalike that B recovers / that B now misses | 0 / 0 | 0 / 0 | 0 / 0 |
| October: other scams that B recovers / that B now misses | 4 / 1 | 4 / 1 | 0 / 2 |
| October: legit pages to the LLM only with B / only with A | 275 / 123 | 225 / 83 | 74 / 53 |
| October: false blocks only with B / only with A | 1 / 0 | 1 / 0 | 1 / 1 |
| Gap: phishing + lookalike that B recovers / that B now misses | 2 / 0 | 3 / 0 | 0 / 0 |
| Gap: other scams that B recovers / that B now misses | 1 / 0 | 8 / 0 | 0 / 1 |
| Gap: legit pages to the LLM only with B / only with A | 446 / 296 | 385 / 185 | 114 / 109 |
| Gap: false blocks only with B / only with A | 6 / 0 | 0 / 22 | 1 / 13 |
| Gap: scam AP, B − A | +0.120 | +0.166 | +0.116 |
| October: scam AP, B − A | −0.035 | −0.049 | +0.047 |

**Mean B − A over the three seeds** (95% group bootstrap interval, 500 samples for AP)

| | October | Gap |
| --- | --- | --- |
| Scam AP | −0.012 (−0.079 to +0.060) | **+0.134 (+0.063 to +0.214)** |
| LLM per 1,000 | +56.8 (+45.5 to +68.5) | +37.2 (+26.8 to +47.4) |
| Missed scams | −1.3 (−4.0 to +1.0) | −4.3 (−7.3 to −2.3) |
| Spread of the A seeds, scam AP | 0.631 to 0.683 (0.052) | 0.421 to 0.561 (0.140) |

**The rule fixed before training:** B is better only when the mean difference is larger than the
spread of the A seeds and the interval excludes 0.
- **Gap:** the interval excludes 0, but +0.134 is just below the A spread of 0.140. The rule is not
  met.
- **October:** no difference.
- B is more stable across seeds: gap AP 0.587 to 0.681 (spread 0.094) against 0.421 to 0.561 for A.

### Gap operating comparison with production S3

The same pages. Each model uses its own validation thresholds. S3 uses its production thresholds.

| Model | LLM per 1,000 | Missed scams (of 47) | Of which phishing + lookalike | False blocks | Recovers vs S3 / newly misses vs S3 |
| --- | --- | --- | --- | --- | --- |
| Production S3 | 205.4 | 5 | 4 | 1 | — |
| A1 | 202.2 | 8 | 6 | 0 | 1 / 4 |
| A2 | 184.1 | 14 | 5 | 22 | 1 / 10 |
| A3 | 121.1 | 8 | 7 | 13 | 1 / 4 |
| B1 | 250.6 | 5 | 4 | 6 | 2 / 2 |
| B2 | 245.9 | 3 | 2 | 0 | 4 / 2 |
| B3 | 122.7 | 9 | 7 | 1 | 1 / 5 |

- Only B2 misses fewer scams than S3: 2 fewer. But it uses 40 more LLM calls per 1,000 pages.
- B1 has the same misses as S3, with 45 more LLM calls and 5 more false blocks.
- B3 makes 83 fewer LLM calls than S3, but it misses 4 more scams.
- No arm is better than S3 on all three measures. The best B gap AP (0.681) is below S3 (0.752).

### False-alarm diagnostic on the Step B pages (targeted sample, not an LLM-share estimate)

The same sets as run 8, from the same research store copy (SHA-256 `fded3ccc…`). The A1 counts are
the same as in run 8.

| Model | 38 legit pages: false scam / false casino (argmax) | 19 login pages: false scam | 7 official controls: false scam | 38 legit pages to the LLM (validation thresholds) |
| --- | --- | --- | --- | --- |
| A1 | 2 / 1 | 0 | 0 | 23 |
| B1 | 2 / 0 | 0 | 1 | 22 |
| A2 | 2 / 0 | 0 | 0 | 23 |
| B2 | 1 / 0 | 0 | 0 | 19 |
| A3 | 2 / 0 | 0 | 0 | 20 |
| B3 | 2 / 1 | 0 | 1 | 17 |

No model sends one of these pages to the casino route. B gives no new false alarm on the shop
login pages. Two B models call one official control a scam. Production removes the controls with
the pack allowlist.

### Decision under the fixed rule, and interpretation (revised 14 December 2026)

**Decision under the rule fixed before training (unchanged):** the rule is not met. The mean gap
gain (+0.134) is just below the A seed spread (0.140). On the October test, B gives no gain.

**Interpretation (revised after the user's review):**
- **A possible transfer effect.** All three paired seeds improve the gap scam AP: +0.120, +0.166 and
  +0.116. The paired interval excludes 0. This suggests a useful transfer effect. The October
  result (no gain) and the small number of scams (47 on the gap, 39 in October) limit the
  confidence.
- **The phishing gain is a few pages.** On the gap, B recovers 2, 3 and 0 of the 14 phishing and
  lookalike pages, and it loses none. With validation thresholds, all models catch all 5 October
  phishing and lookalike pages.
- **It costs LLM calls.** With validation thresholds, B sends 37 more pages per 1,000 to the LLM on
  the gap, and 57 more on the October test.
- **It does not reach the baseline.** No B model is as good as production S3 on the gap. The
  single-model target is Sonnet level, which is higher.
- **More international data: an open question.** Stage 1 reaches 0.96 accuracy on 250 held-out
  PhreshPhish rows. This shows that the encoder learns the PhreshPhish task. It does not show
  whether more international rows would help on Trawler pages. This run does not answer it.
- **Seed stability:** B makes the seeds more stable (gap AP spread 0.094 against 0.140), and two of
  three B models have few false blocks.
- **Next step (agreed):** do not scale up the international subset now. First test the audited
  Hungarian PhreshPhish rows on top of B (run 11, experiment C).

### Files and deletion

- Checkpoints (kept, not committed): `data/research/bert/ckpt/mmbert-base-plain-512-pp{A,B}-s*-f2`,
  `pp-stage1-s{1,2,3}` and the locked `mmbert-base-plain-512-rebuild-f2`. Together with the earlier
  checkpoints, the folder uses about 16 GB.
- Scam data to delete after the work: `data/research/bert/phreshphish_intl.jsonl.gz`,
  `data/research/bert/pp-intl/` and the Hugging Face cache, with the other research scam data.

## Phase 2, run 9: tagged-scan count (search only), path closed, PhreshPhish transfer plan (10 December 2026)

The user approved a free, search-only count and allowed it on the Dev Box, because it fetches no
page and opens no page. No paid label, no training. Code: `tag_count.py`. Aggregates:
`summary/tag-count.json` (no hostnames). The metadata is stored only in
`data/research/bert/tag-search/`; delete it with the other scam data.

### The signal

- Our urlscan.io plan cannot search urlscan's own verdict: `verdicts.malicious` and `labels` give
  HTTP 403.
- The available signal is the submitter tags (`task.tags`): phishing, malicious, smishing,
  impersonation, "fake shop", scam, fraud or possiblethreat.
- These tags come from the submitters, and most of them come from automatic submitters. They are a
  weaker hint than a urlscan verdict. All campaign counts below are provisional.

### Count

- **Query:** the tags, with `page.language:hu`, in two windows. Each search ends before
  2026-12-08T00:00:00Z, and the end is excluded.
  - Window 1 is the same as the brand queries: 2026-09-10 to the cutoff.
  - Window 0 is earlier: 2026-03-01 to 2026-09-10.
- **A second scope** (`.hu` domains with another page language) gave 0 results.
- **Completeness:** all 4 queries were complete, with 2,949 results in total.

| Step | Window 1 (same as brand queries) | Window 0 (earlier) |
| --- | --- | --- |
| 1. Raw results | 1,070 | 1,879 |
| 2. After the holdout cut (scan time strictly before the cutoff) | 1,070 | 1,879 |
| 3. Unique hostnames | 783 | 1,199 |
| 4a. Known host (training or gap data) | −566 | −291 |
| 4b. Known registered domain | −128 | −114 |
| 4c. Known kit title | −32 | −212 |
| ... of 4a to 4c, in a gap evaluation group | 101 | 79 |
| 5. Already found by the Step A/B searches | 0 | 0 |
| **6. New candidates** | **57** | **582** |
| New registered domains | 57 | 277 |
| Groups (registered domain + kit title) | 55 | 243 |
| Groups, also joined by server IP (lower bound) | 38 | 170 |

**Metadata review:** I read only the title, the tags and the group size, and opened no page.

| | Window 1 | Window 0 |
| --- | --- | --- |
| No phishing sign in the title or the tags (blogs, jokes, games, small businesses) | 28 | 450 |
| Gambling (tag or casino template title) | 19 | 48 |
| Plausible phishing (a phishing sign in the title or the tags) | 10 | 84 |

The plausible groups are counted over both windows together, because one kit can span them.

| Tier | Groups | What it is |
| --- | --- | --- |
| Strong | **8** (3 in window 1) | 1 verification kit on 19 domains, 1 security-check kit, 1 file-share lure (32 pages on 1 domain), 1 bank login copy, 1 smishing page, 3 crypto-wallet or drainer pages |
| Weak | 14 | Unclear bank, credit or login titles. The content must decide |
| Likely benign | 13 | Bank information pages, articles, shops and games with a phishing tag |

- **Missed by the brand queries:**
  - All 57 new candidates of window 1 are missed. None has a pack brand sign.
  - The 3 strong groups of window 1 are a verification kit, a drainer and a wallet copy. The brand
    queries cannot reach these by design.
  - Of the 8 strong groups, only the bank login copy has a pack brand sign. It is from May 2026, before
    the brand-query window.
- **Concentration:** one hosting network has 65% (window 1) and 50% (window 0) of the plausible pages.

### Decision: this collection path is closed

- Even if all 8 strong groups were confirmed, they would give 8 campaigns, which is fewer than 10.
  3 of them are international crypto pages and not Hungarian brand phishing.
- To reach 10, at least 2 of the 14 weak groups would also have to be phishing. Their titles look like
  information pages and small sites. The expected yield is below 10.
- No fetch or label batch is proposed. For reference, the smallest batch that would settle them is one
  page per strong or weak group: 22 pages on the Pi, all to Sonnet. Its cost is about $0.07, and at
  most $0.25 with the measured maximum cost per request.

### Proposal: controlled PhreshPhish transfer experiment (not started)

**Arms:** one deployable mmBERT-base model (plain input, 512 tokens) per run.

| Arm | Training | Seeds |
| --- | --- | --- |
| A, Trawler only | The fold-2 setup of the rebuild: the same time-train pages, validation fold 2, 2 epochs, lr 5e-5, batch 16 | 1 (the existing locked f2 checkpoint), 2, 3 |
| B, PhreshPhish then Trawler | Stage 1: 1 epoch on the PhreshPhish subset (phish = scam, benign = legit). Stage 2: a new classification head, then exactly the A training | 1, 2, 3 (same as A) |

- A and B differ only in the encoder start. The seeds, the data order, the validation part and the
  threshold rule are the same.

**Evaluation pages:** the same for both arms.
- The time test: 1,896 pages, 39 scams.
- The gap random-traffic pages: 3,204 pages, 47 scams, 361 casino. This is the main source for the LLM
  share.
- As a false-alarm diagnostic only: the Step B legitimate pages (38, of which 19 login pages) and the 7
  official controls.
- The prospective holdout stays sealed.

**Measures, fixed before training:**
- scam AP;
- the LLM share at 0 and at 1 lost scam, with thresholds from the validation fold;
- the paired difference B − A for each seed, with a group bootstrap interval.

B counts as better only when the mean difference is larger than the spread of the A seeds and the
interval excludes 0.

**Proposed subset:** about 5,000 rows, from the PhreshPhish train split only.
- Languages other than Hungarian, with `lang_score` ≥ 0.9. The Hungarian rows were already tested in
  the Phase 1 pilot.
- About 50% phish and 50% benign.
- At most 50 rows for each target brand, at most 2 for each registered domain, and at most 2 for each
  cluster of near copies.
- At least 100 characters of page text.
- The same input form as `export.py`.

**Overlap checks, run before any training.** Each check reports the rows it removes.
1. A host or registered domain is in the Trawler data: the exclude file, the gap pages or the research
   store.
2. For phish rows, the kit title is in a Trawler evaluation group: the time test, the gap or Step B.
3. A near copy of an evaluation page: TF-IDF character 4-grams, cosine ≥ 0.8. The evaluation pages are
   the time test, the gap and the Step B pages.
4. A near copy of a Trawler training page: cosine ≥ 0.9.
5. An exact duplicate (`sha256`) inside the subset.

No check reads a holdout page.

**Download needed (not started):** it needs the user's approval.
- Source: the Hugging Face dataset `phreshphish/phreshphish` (CC BY 4.0, "anti-phishing research"
  only, no gating). It has 666,315 rows and about 36.6 GB of Parquet files.
- Plan:
  1. Read only the metadata columns of the train files: sha256, url, label, target, date, lang and
     lang_score. Estimate: 0.1 to 0.3 GB.
  2. Read the HTML of the chosen rows from a few train files only, because a row group is read as a
     whole. Estimate: about 2 GB.
- The HTML includes phishing pages. The data stays in `data/research/bert/` (not OneDrive). Delete it
  after the experiment.

**Compute estimate (Dev Box CPU):** the fold-2 rebuild trained in 168 minutes, which is about 1.1 s
per row and epoch.

| Item | Time |
| --- | --- |
| Download, parse and the overlap checks | 1 to 2 h (Hugging Face limits requests without a token) |
| A, seeds 2 and 3 | 2 × 2.8 h = 5.6 h |
| B, seeds 1 to 3 (stage 1 about 1.5 h, then stage 2 2.8 h) | 3 × 4.3 h = 12.9 h |
| Scoring on the evaluation pages | about 0.5 h |
| **Total** | **about 20 to 21 h**, or two nights |

An optional rerun of A seed 1 (2.8 h) would show whether a retrain reproduces the locked f2
checkpoint.

## Phase 2, run 8: Step B result and false-alarm diagnostic (10 December 2026)

Step B ran on the Pi with the total cap of $2. The Dev Box read only a copy of the store (SHA-256
`fded3ccc…0c60`, integrity ok, 0 scans at or after the holdout start, latest scan 2026-12-07T20:48Z).
No training. Aggregates: `summary/step-b.json` (no hostnames).

### Collection

- **Cost:** $0.110 in total. Haiku: 47 requests, $0.012. Sonnet: 26 requests, $0.098. No LLM error,
  no open job. The run stopped by itself, because nothing was left to do (not because of the cap).
- **Label provenance:** no human label.
  - r1: 17 Sonnet labels (15 forced by a brand sign, 2 escalated from Haiku) and 1 Haiku label.
  - r3: 20 Haiku labels and 9 Sonnet labels (6 from the 10% Sonnet sample, 3 escalated).
  - r2: 7 labels from the verified official-domain records, no LLM.

| Group | Pages | Distinct domains | Note |
| --- | --- | --- | --- |
| Suspected campaigns (r1) | 3 | 3 | 3 campaigns: 1 phishing, 2 lookalike. Sonnet confidence: 2 medium, 1 low. Also 5 unsure and 1 gambling page |
| Production-eligible legit, all (r1 + r3) | 38 | 38 | 9 from r1 (6 benign, 3 parked), 29 from r3 |
| ... of which login or payment pages | 19 | 19 | 19 login, 0 payment |
| Official controls (r2) | 7 | 6 | All login pages. 83 official pages had no form. The pack allowlist removes them in production |

- **Login pages compared with shops that only load a provider asset:**
  - r3: of the 86 new pages, 69 only load a provider asset. The other 17 have a password field.
  - All 17 are the shop's own customer login: their forms post to the shop's own site, and none posts
    to a provider.
  - In r1, 1 of the 2 login pages has a form that posts to an official domain. No verified record
    covers that page's domain, so it stays unknown.
  - **Real provider login or payment flows that reach the production classifier: 0.**
- **Provider concentration:** one payment provider has 90.7% of the new r3 pages and 94.1% of the login
  pages. 52.9% of the r3 login pages share one password field name, so they probably come from one
  webshop engine. The 19 login pages are therefore less independent than their 19 domains suggest.
- **Relationships:** 0 pages are supported by a verified record for both the domain and the flow.
  All 86 r3 pages stay unknown. That is the expected result, because the verified provider domains are
  allowlisted.

### False-alarm diagnostic (production S3 and the locked fold 2 checkpoint)

This is a targeted sample. It shows false alarms. It does not estimate LLM savings: the random-traffic
benchmark (the gap pages) stays the source for that.

| Set | Pages | S3 false scam (argmax) | BERT f2 false scam (argmax) | Both | BERT false casino | S3 production routes |
| --- | --- | --- | --- | --- | --- | --- |
| Production-eligible legit, all | 38 | 2/38 | 2/38 | 1/38 | 1/38 | drop 14, LLM 24, casino 0 |
| ... login or payment pages only | 19 | 0/19 | 0/19 | 0/19 | 0/19 | drop 4, LLM 15, casino 0 |
| Official controls (not production-eligible) | 7 | 0/7 | 0/7 | 0/7 | 0/7 | LLM 7 |

- **Uncertainty (Wilson 95%):** 2/38 is 1.5% to 17.3%. 0/19 is 0% to 16.8%. 0/7 is 0% to 35%.
- **Production effect of S3:** 0 wrong verdicts. S3 never blocks a page as scam. A page that S3 does not
  drop goes to the LLM. Its scam argmax therefore costs only an LLM call. S3 sent no legitimate page to
  the casino route.
- **The brand-or-form rule:** all 19 login pages match it, because they have a password field. S3 still
  dropped 4 of them above the strict brand threshold. The other 15 went to the LLM.
- **Per class and unique pages (legit, all 38):**

  | Decision | S3 | BERT f2 | Unique pages |
  | --- | --- | --- | --- |
  | False scam | 2 | 2 (1 page shared with S3) | 3 |
  | False casino | 0 | 1 (a page that S3 did not flag) | 1 |
  | False scam or casino, either model | 2 | 3 | 4 |

  None of the 4 pages is a login or payment page:
  - **Scam, both models:** 1 parked page with a brand sign in the hostname. Sonnet labelled it with
    medium confidence. It is closer to an ambiguous lookalike than to a clear false alarm.
  - **Scam, BERT only:** 1 benign r1 page (Sonnet, medium).
  - **Scam, S3 only:** 1 benign r1 page (Haiku only, medium).
  - **Casino, BERT only:** 1 benign r3 shop that only loads a provider asset (Haiku only). BERT gives
    casino 0.91. S3 sent it to the LLM.
  - Two of the four labels come from Haiku alone. Nobody reviewed them.
- **Result:** on the legitimate login pages that production can see, neither model made a false scam
  decision (0/19). The sample is small and comes mostly from one shop engine. It cannot show a
  difference between S3 and BERT.

### Decision under the run-5 rule

- Phishing or lookalike campaigns: 3, which is fewer than 10.
- Legitimate login or payment pages: 19, which is fewer than 30.
- **No training.** The split proposal of run 7 is not applied. C1 cannot be tested again, because there
  are 0 verified-relation pages and the rule needs at least 20.
- The brand and provider searches are now exhausted for the pre-holdout period. Most hits were already
  in the data. The next positive-data step is the free count of the verdict-based source on the Pi,
  as recommended in run 7. If that count gives fewer than 10 new campaigns, the PhreshPhish transfer
  comes next.

## Phase 2, run 7: Step B setup, locked diagnostic checkpoint, split and source plan (10 December 2026)

The user approved Step B on the Pi with a total cap of $2. All collector searches and page fetches
now run on the Pi only. The Dev Box is for offline analysis. No training in this step. The holdout
stays sealed and the five checkpoints stay.

### Locked checkpoint for the false-alarm diagnostic

`LOCKED-diagnostic-ckpt.json` was committed (dbd1417) before Step B started, so no Step B page, label or
score existed then.

- **Rule:** the highest scam AP on the October time test, which has the same 1,896 development pages
  (39 scams) for all five checkpoints. A tie goes to the lower LLM share. The gap results are not used.
- **Chosen: fold 2.** It has scam AP 0.683, legit AP 0.998 and LLM share 15.9%, and it is the best of
  the five on all three measures. The other folds have scam AP 0.495 to 0.651.
- **Validation folds:** not used. Their scam counts differ (27 to 84), so their AP values are not
  comparable.
- **Disclosure:** the gap results of all five folds were seen in run 2. Fold 4 caught the most gap
  scams. The rule ignores this.
- The checkpoint file hashes were checked on disk. `score_targeted.py` checks them again, and the
  production S3 file hash, before it scores.

### After Step B (Dev Box, on a copy of the Pi store)

- `collect.py report` gives:
  - official controls, production-eligible legitimate pages and suspected campaigns, kept apart;
  - the page kind of each new page: login, payment, shop or page that only loads a provider asset
    (`asset_only`), or not fetched;
  - distinct domains and campaigns, and the share of the largest brand or provider;
  - label provenance (layer and sample) and the actual cost;
  - relationships, counted as supported only when a verified record matches the domain, the scope and
    the flow seen on the page.
- `score_targeted.py` scores with production S3 and the locked checkpoint. For each set it gives the
  false scam decisions as numerator/denominator, the production routes of S3 (drop, casino, LLM), and
  the official controls separately. This sample is a diagnostic of false alarms only. Estimates of LLM
  savings come from the random-traffic benchmark (the gap pages).

### Incident: feature cache overwritten (fixed)

A smoke test of `score_targeted.py` on a fake store let `records.build` overwrite the shared cache
`data/classifier/features.jsonl.gz` with 3 fake rows. The cache was rebuilt from the stores (8,093
rows). The October S3 refit then gives exactly the stored time-test predictions (max difference 0.0).
`score_targeted.py` now never writes that cache.

### Split if the collection justifies training (proposal)

1. **Unit:** the campaign group of `dataset.assign_groups` (registered domain, joined with the kit
   title for scam and casino pages). It is computed over all data together (October, brand search, gap,
   research), so one group is never on both sides.
2. **Independent evaluation:**
   - The gap pages stay the random-traffic test. The dedup already keeps gap groups out of the research
     data.
   - Also, 30% of the new research groups go to a targeted test. The choice is made by a hash of the
     group's root key, not by label, so nobody reads the labels to make the split. The targeted test is
     reported for each stream.
   - Pages of one shop domain or provider flow stay in one group. Because one provider has 91% of r3,
     the report also shows the result without that provider.
3. **Official controls** are for evaluation only (a stress test). They never go into training,
   because production never sends them to the classifier.
4. **Prospective holdout:** sealed. Training and the targeted test use only scans before
   2026-12-08T00:00:00Z. At the final holdout test, holdout groups that are also in training are reported
   separately.

### Next positive-data experiment: new campaign source or PhreshPhish transfer

| | New Hungarian campaign source | International PhreshPhish transfer (planned R4) |
| --- | --- | --- |
| Measured yield so far | Brand queries (Step A): 20 new candidates, an estimated 0 to 3 phishing or lookalike campaigns | Hungarian pilot: 110 clean rows, 58 phishing in 48 campaigns; **no gain beyond the seed spread** (one seed, Phase 1) |
| Candidate | urlscan.io scans that urlscan.io or the community marked as malicious, on Hungarian pages (a search on its verdict fields). It does not depend on the pack brands, so it can also find copies of organizations that are not in the pack (the 4 dropped lookalikes). | About 5,000 international rows |
| Label source | Our Sonnet protocol (same as training) | PhreshPhish labels, not checked by us |
| Match to the target | Hungarian pages from the same source as production | Other languages and brands: domain shift |
| Cost | Count: about 10 to 20 free searches on the Pi. Labels: about $0.003 a page | No API cost. Dev Box CPU: about 2 times the training time of A for each seed (estimate) |
| Unknown | The yield. The verdict field syntax is not tested on our key | Whether transfer helps on Hungarian campaigns |

**Recommendation:**

1. First, a free count on the Pi of the verdict-based source. It is a search only, it needs the user's
   approval, and it runs on the Pi.
2. If it shows ≥ 10 new phishing or lookalike campaigns after the dedup, label those (cap about $1) and
   use them for A against B.
3. If not, run the PhreshPhish transfer as the next positive-data experiment. Expect a small effect,
   given the Hungarian pilot.

## Results

**Conclusion before Phase 1 (7 December 2026).** With thresholds as in live use, fine-tuned mmBERT-base is as
good as S3, not better: LLM share 36.7% with 0 of 39 test scams lost, against 35.9% with 1 lost.
At the same LLM share it loses fewer scams (25%: 1 against 5), but the thresholds near 0.9999
are not stable enough to keep that gain. The cascade (S3, then BERT on the S3 LLM pages) gives
31.4%. The S3 facts as words do not help. Recommendation: keep S3, park BERT, and run the 5-fold
test again with about 2 times more scams. Short report: `data/research/bert/report/index.html`
(not published).

### S3 reference (time test, feature version 2)

Scam AP 0.640, LLM share 35.9%, scams lost 1 of 39 (0 brand-rule scams).

S3 with the trust signs (feature version 3, not adopted): scam AP 0.659, LLM share 44.2%, scams
lost 3 of 39 (0 brand-rule scams).

### R2: frozen encoder + logistic regression (`plain`, 512 tokens)

| Model | CV scam AP | CV LLM share | Time test scam AP | Time test LLM share | Time test scams lost |
| --- | --- | --- | --- | --- | --- |
| S3 v2 (reference) | 0.795 | 22.5% | 0.640 | 35.9% | 1 / 39 |
| hubert | 0.708 | 33.7% | 0.469 | 25.7% | 2 / 39 |
| xlmr-base | 0.578 | 43.9% | 0.374 | 36.8% | 3 / 39 |
| mmbert-small | 0.525 | 54.6% | 0.303 | 79.4% | — |
| mmbert-small-hun | 0.434 | 53.1% | 0.279 | 49.3% | 1 / 39 |
| mmbert-base | 0.645 | 56.0% | 0.413 | 36.0% | 1 / 39 |
| mmbert-base-hun | 0.568 | 41.5% | 0.349 | 49.8% | 0 / 39 |
| modernbert-hu | 0.468 | 41.7% | 0.381 | 74.5% | 1 / 39 |

The frozen models are clearly weaker than S3. huBERT (Hungarian pretraining only) is the best
frozen model. mmBERT-base is second by AP. The trimmed mmBERT-small-hun is not the same as mmBERT-small: its tokenizer splits
the text differently.

### R3a: fine-tuned encoder (time split, thresholds from 15% validation groups)

| Model | Scam AP | Scam ROC-AUC | LLM share | Scams lost | Casino auto (wrong) | Training | Inference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S3 v2 (reference, thresholds from inner folds) | 0.640 | 0.937 | 35.9% | 1 / 39 | 141 (3) | minutes | ms |
| mmbert-small | 0.585 | 0.955 | 34.0% | 0 / 39 | 143 (3) | 121 min | 0.255 s/page |
| hubert | 0.533 | 0.901 | 53.7% | 2 / 39 | 141 (3) | 290 min | 0.295 s/page |
| xlmr-base | 0.215 | 0.911 | 65.3% | 0 / 39 | 142 (3) | 234 min | 0.190 s/page |
| mmbert-base | 0.621 | 0.960 | 42.8% | 1 / 39 | 141 (1) | 261 min | 0.339 s/page |
| modernbert-hu | 0.633 | 0.940 | 78.6% | 0 / 39 | 139 (3) | 247 min | 0.466 s/page |

Fine-tuning moves mmBERT-small from far below S3 to the same level: the same LLM share with no
scam lost. Its AP is lower (the top of its ranking is worse), but its ROC-AUC is higher (the
hardest scams have a better rank). For the funnel, the hardest scams count more.

The validation part has only 35 scams, so its thresholds are not stable. A fairer number:
**the LLM share at which no test scam is lost** (thresholds from the test itself, the same rule
for every model; `fuse.py`).

| Model (time test) | LLM share, 0 of 39 scams lost | LLM share, at most 1 lost |
| --- | --- | --- |
| S3 v2 | 47.4% | 34.2% |
| S3 v3 (with the trust signs) | 49.7% | 44.9% |
| mmbert-small, fine-tuned | 32.2% | 29.6% |
| hubert, fine-tuned | 56.1% | 55.6% |
| xlmr-base, fine-tuned | 61.3% | 51.0% |
| mmbert-base, fine-tuned | 52.5% | **17.8%** |
| modernbert-hu, fine-tuned | 59.4% | 36.1% |
| average of S3 v2 and mmbert-base (0.5 / 0.5) | 45.0% | 20.9% |
| average of S3 v2 and modernbert-hu (0.5 / 0.5) | 36.0% | 33.0% |
| average of S3 v2 and mmbert-small (0.5 / 0.5) | 31.9% | 26.1% |
| average of S3 v2 and mmbert-small (0.7 S3 / 0.3 BERT) | 30.3% | 27.9% |
| average of S3 v3 and mmbert-small (0.5 / 0.5) | 26.9% | 25.7% |

The fine-tuned mmBERT-small alone needs about 15 points less LLM share than S3 v2 to keep every
test scam. The average with S3 v2 adds little to that (0 to 3 points). With 39 test scams, one
scam more or less changes these numbers by several points.

huBERT and XLM-R base became worse with fine-tuning than as frozen models (validation scam AP
0.52 and 0.78, against 0.86 for mmBERT-small). One run with one seed is not enough: about 200
scam pages in training make the result depend on the seed and the learning rate. The hardest test scams are mostly `other_scam` pages (a fake news page, a page titled
"Menü", a pharmacy shop), not brand phishing. One page decides the 0-lost number:
mmBERT-base needs 52.5% to keep all 39, but 17.8% to keep 38 (scam A is the lost one).

| Model | The 3 hardest test scams (share of legit pages that can still be dropped). Codes in place of the hostnames: the scam list stays local |
| --- | --- |
| S3 v2 | scam C 0.50, scam B 0.51, scam D 0.62 |
| mmbert-small | scam B 0.66, scam A 0.68, scam E 0.72 |
| mmbert-base | scam A 0.45, scam B 0.56, scam F 0.82 |
| modernbert-hu | scam B 0.26, scam A 0.38, scam G 0.71 |
| hubert | scam F 0.33, scam D 0.34, scam A 0.48 |

### mmBERT-small with 3 seeds

| Seed | Scam AP | LLM share, 0 lost | LLM share, 1 lost | Validation scams | With the validation thresholds |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.585 | 32.2% | 29.6% | 35 | LLM 34.0%, 0 / 39 lost |
| 2 | 0.506 | 38.1% | 35.1% | 24 | LLM 37.1%, 1 / 39 lost |
| 3 | 0.667 | 32.3% | 28.3% | 16 | LLM 3.3%, **11 / 39 lost** |
| mean | 0.586 | 34.2% | 31.0% | | |
| S3 v2 | 0.640 | 47.4% | 34.2% | (inner folds, 5,665 pages) | LLM 35.9%, 1 / 39 lost |

The ranking is stable: on all 3 seeds, mmBERT-small keeps every test scam with less LLM share
than S3 (32% to 38% against 47%). The thresholds are not stable: 15% validation groups give only
16 to 35 scams, and seed 3 chose a drop limit of 0.85 that loses 11 scams. **Before live use, the
thresholds must come from out-of-fold probabilities of all training pages, as in S3** (5-fold
fine-tuning: 5 times the training time). The same out-of-fold probabilities are necessary for
the stacking (R5) and the cascade (R6).

### mmBERT-base with 3 seeds

| Seed | Scam AP | LLM share, 0 lost | LLM share, 1 lost | With the validation thresholds |
| --- | --- | --- | --- | --- |
| 1 | 0.621 | 52.5% | 17.8% | LLM 42.8%, 1 / 39 lost |
| 2 | 0.602 | 63.3% | 29.4% | LLM 44.0%, 1 / 39 lost |
| 3 | 0.636 | 29.3% | 19.0% | LLM 13.5%, 3 / 39 lost |
| mean | 0.620 | 48.4% | 22.1% | |

### Averages of runs (no new training; the same time test)

| Model | Scam AP | LLM share, 0 lost | LLM share, 1 lost | Inference |
| --- | --- | --- | --- | --- |
| S3 v2 | 0.640 | 47.4% | 34.2% | ms |
| mmbert-small, 3 seeds averaged | 0.660 | 38.0% | 37.8% | 3 × 0.25 s |
| **mmbert-base, 3 seeds averaged** | **0.680** | 44.6% | **14.2%** | 3 × 0.34 to 0.49 s |
| mmbert-small + mmbert-base, 6 runs | 0.686 | 42.8% | 17.9% | |
| S3 + mmbert-small (3), 0.5 / 0.5 | 0.692 | 37.3% | 34.4% | |
| S3 + mmbert-base (3), 0.5 / 0.5 | 0.706 | 40.3% | 15.3% | |
| S3 + small + base, 1/3 each | 0.710 | 41.9% | 20.5% | |

The "0 lost" number depends on one page (mostly scam A or scam B, `other_scam`
labels of Sonnet). The "1 lost" number is more stable. With it, mmBERT-base is clearly the best
model: 14% to 22% LLM share against 34% for S3, and the best scam AP. mmBERT-small keeps the
single hardest scam better, but not the others. Single runs of mmBERT-base differ much (0 lost:
29% to 63%), so one run is not enough for a decision; an average of 3 runs is more stable.

### mmBERT-base, 5 folds: thresholds as in live use (`oof.py`)

The 5 fold runs use the S3 inner folds of the time-train pages (`finetune.py --fold k`). Their
out-of-fold probabilities of all 5,665 time-train pages give the thresholds, as for S3. On the
time test, the 5 fold models are joined by the geometric mean of their probabilities. The plain
mean makes the probabilities near 1.0 smaller, so the thresholds of single models drop too few
pages: 44.7% LLM share with the plain mean.

On the training pages (out-of-fold), mmBERT-base and S3 are equal: scam AP 0.688 and 0.677, LLM
share 31.7% and 32.9%, 3 of 196 scams lost each.

| Time test, thresholds from the training pages | Scam AP | LLM share | Scams lost | Casino auto (wrong) | Best LLM share, 1 lost |
| --- | --- | --- | --- | --- | --- |
| S3 v2 | 0.640 | 35.9% | 1 / 39 | 141 (3) | 34.2% |
| mmBERT-base, 5 fold models | 0.677 | 36.7% | 0 / 39 | 140 (1) | 29.6% |
| average of S3 and mmBERT-base | 0.697 | 35.3% | 0 / 39 | 141 (2) | 24.6% |
| cascade: S3, then mmBERT-base on the S3 LLM pages | | 31.4% | 1 / 39 | 142 (3) | |
| the same, no scam loss in the BERT stage | | 32.9% | 1 / 39 | 142 (3) | |

Single fold models with the same thresholds: LLM share 28.7% to 49.3%, 0 to 3 scams lost.

**Result.** With the thresholds of live use, the fine-tuned mmBERT-base is as good as S3, not
better: about the same LLM share, 1 scam lost less (one page). The better ranking of mmBERT-base
on the time test (best LLM share 29.6% against 34.2%) is lost when the thresholds come from the
training pages: near 0.9999 the limits are not stable for either model. The best combination is
the cascade (31.4%, 4.5 points less than S3), for 0.3 to 0.5 s of CPU per page on about one third
of the pages, or 5 times that with 5 fold models.

### mmBERT-base with the `facts` input, 5 folds

Before this run, `export.py` read nearly all certificates as paid: the stores keep only the name
of the issuing CA certificate (YE1, YR2: Let's Encrypt; WE1, WR2: Google Trust Services). Fixed;
the `plain` texts did not change. Values now: free 7,671, paid 267, paid organization-validated
30, unknown 125.

| Time test, thresholds from the training pages | Scam AP | LLM share | Scams lost | Best LLM share, 1 lost |
| --- | --- | --- | --- | --- |
| S3 v2 | 0.640 | 35.9% | 1 / 39 | 34.2% |
| mmBERT-base `plain` | 0.677 | 36.7% | 0 / 39 | 29.6% |
| mmBERT-base `facts` | 0.673 | 15.9% | **4 / 39 (2 brand)** | 29.6% |
| average of S3 and `facts` | 0.690 | 15.2% | 3 / 39 (2 brand) | 19.9% |
| cascade with `facts` | | 22.9% | 2 / 39 (1 brand) | |

Out-of-fold scam AP of the training pages: `facts` 0.616, `plain` 0.688, S3 0.677.

The same LLM share for every model (one drop limit for all pages, casino limit 0.99): scams lost
of 39, in brackets the scams with a brand sign.

| Model | 10% | 15% | 20% | 25% | 30% | 36% |
| --- | --- | --- | --- | --- | --- | --- |
| S3 v2 | 7 (3) | 6 (3) | 6 (3) | 5 (2) | 4 (2) | 3 (2) |
| mmBERT-base `plain` | 6 (3) | **3 (1)** | 3 (1) | **1 (1)** | 1 (1) | 1 (1) |
| mmBERT-base `facts` | 6 (4) | 5 (3) | 4 (2) | 2 (2) | 1 (1) | 1 (1) |
| S3 + `plain` | **4 (2)** | 2 (1) | 2 (1) | 1 (1) | 1 (1) | 1 (1) |
| S3 + `facts` | 4 (3) | 3 (2) | 3 (2) | 2 (2) | 2 (2) | 1 (1) |

**Result.** The facts as words do not help mmBERT-base: at each LLM share it loses as many or more
scams than with `plain`, and its out-of-fold AP is lower. The facts take tokens from the page
text, and S3 has the same facts as numbers. At the same LLM share, mmBERT-base `plain` loses
fewer scams than S3 (25%: 1 against 5). The open problem is the thresholds, not the ranking.

Phase 2 options (not started): the 5-fold mmBERT-small, the international PhreshPhish transfer,
3 seeds for the best models, learning rates 1e-5 to 5e-5, checkpoint selection, loss weights and
partial fine-tuning. See the recommendation in the Phase 1 report.
