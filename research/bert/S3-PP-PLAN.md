# Run 13 plan: S3 with PhreshPhish knowledge

Status: prepared on 16 December 2026 while experiment D ran. Code: `s3_pp.py`. Production S3
(`hu-2026-11`) and the pack do not change. The prospective holdout (first scan on or after
2026-12-08) stays sealed: every Trawler row is checked against the holdout start in `prep`, and the
last first scan in the data is 2026-12-07T23:55Z.

## 1. What S3 is

`trawler.classifier.model.FunnelModel`:

- **Text head.** Title, description and the first 1,500 characters of the visible text go into
  hashed character 3- to 5-grams (2^20). Then TF-IDF and a 3-class logistic regression (C 4, balanced
  classes). The trees get its 3 scores. The training rows get out-of-fold scores from an inner
  GroupKFold(5).
- **Trees.** HistGradientBoosting over 58 features plus the 3 text scores.
- **Funnel.** Three thresholds (`drop`, `drop_brand`, `casino`) come from the out-of-fold scores of the
  training pages. Pages with a brand or form sign have a stricter drop limit.

The training data is 8,093 October-store pages: 6,679 legit, 1,072 casino and 342 scam (4.2%).

## 2. Which S3 features PhreshPhish can give

We kept only the text form of each PhreshPhish page: URL host and path, title, description, the
brand line, the form line (at most 12 inputs, and whether the form posts to another host), and the
visible text (at most 4,000 characters). The HTML was not stored. Thus:

| Group (count) | From PhreshPhish | Notes |
| --- | --- | --- |
| Text head input | yes, exactly | the same reader (`trawler.evidence.page_text`) and the same 1,500-character cut |
| Hostname (12) | 11 of 12 | `shared_host` needs the Trawler site row |
| Brand matcher and filter signs (10) | yes, but almost always 0 | they use the Hungarian pack; international pages rarely match |
| Page (12) | 10 approximately | inputs are cut at 12 in the text form; `link_hosts` needs the HTML; `dom` is always 1 |
| Domain and certificate (10) | no | domain age, TLS, country, ASN, server, Tranco, urlscan language |
| Scan (14) | no | redirects, first hop, status, requests, domains, IPs, link counts |

So about 26 of the 58 tree features are missing for every PhreshPhish row and for almost no Trawler
row. HTML structure features would need the HTML again (a new 27 GB download). The user asked us to
reuse the downloaded data, so we do not use them in this run.

## 3. How we handle the missing infrastructure features

**PhreshPhish rows never go into the trees.** If they did, "infrastructure missing" would be a
perfect sign of the source. Also, the PhreshPhish class mix (50/50) would be visible to the trees
through that sign. The trees train on Trawler rows only, with all 58 features, as now. PhreshPhish
knowledge enters in one of two ways:

- through the **text head** (S3-A and S3-B), which reads only text; or
- through **one extra tree feature** (S3-C): the score of a separate model that reads only fields
  that both datasets have.

We impute no values.

## 4. How we stop source shortcuts and prevalence distortion

1. **Trees see Trawler rows only.** The class priors and the calibration of the funnel come from
   Trawler labels.
2. **S3-B weighting by class.** For each class, all external rows together weigh `lam` times the
   Trawler rows of that class. Then the legit-to-scam ratio of the text head does not change, and
   non-Hungarian text does not become "more scam" because PhreshPhish is 50/50. `lam` is 0.25, 1 or 4.
   PhreshPhish has no casino class, so the casino weight stays the Trawler weight.
3. **The IDF comes from Trawler rows only.** Then 20,000 external rows do not change the Trawler
   feature space.
4. **The S3-C model reads no URL path.** In the D subset, 91% of the benign PhreshPhish URLs have a
   path, but only 41% of the phishing URLs have one. In Trawler, 91% of all pages are root pages. A
   path feature would therefore mark every Trawler page as phishing. S3-C reads the hostname only.
5. **No language, brand-line or Tranco input in S3-C.** PhreshPhish benign pages come from popular
   sites, and its language detector is not the urlscan language. These inputs show the source, not
   the class.
6. **Overlap checks.** These checks were already applied when the subsets were frozen: Trawler hosts
   and domains removed, near copies (cosine ≥ 0.8) of October-test, gap and Step B pages removed,
   near copies (≥ 0.9) of Trawler training pages removed. The Hungarian rows are the 75 audited rows
   of arm C.

## 5. How we keep the casino and other-scam ability

- The trees stay 3-class, and they train on Trawler rows only. The casino threshold rule does not
  change.
- S3-B adds no casino rows, and it keeps the Trawler class mass of the casino class.
- S3-C adds one feature. The trees use it only where it helps on Trawler labels.
- Guard metrics: casino precision and recall, false casino decisions at the routed thresholds
  ("false blocks"), other-scam recall, and false scam on legit login and payment pages.

## 6. Training without leakage

- The text scores of the training rows are out-of-fold (inner GroupKFold(5) by domain and kit
  group, as `FunnelModel`). External rows are training rows of every text head, and they are never
  scored.
- The S3-C model trains on PhreshPhish only and never sees a Trawler label. So its score for a
  Trawler page is not a stacked prediction, and it needs no out-of-fold step. Its C (0.25, 1 or 4)
  comes from a grouped 5-fold log loss on PhreshPhish only (groups: registered domains).
- The thresholds come from the out-of-fold scores of the training pages (outer GroupKFold(5)), as in
  production training.
- `lam` and the S3-C subset are chosen before any test page is read. The rule: the best out-of-fold
  scam AP on the 5,665 time-train pages (October protocol, seed 1). On a tie, the smaller `lam` or
  the smaller subset wins.
- **Reproduction check.** S3-0 seed 1 must give the production-recipe predictions (difference below
  1e-6). For October, this is `s3-v2-predictions.npz`. For the gap, these are the production
  `hu-2026-11` probabilities and its thresholds. If the check fails, nothing else runs.

## 7. Experiments

| Variant | Text head | Extra tree feature |
| --- | --- | --- |
| S3-0 | Trawler | none (the reproduction) |
| S3-A | Trawler + 75 Hungarian PhreshPhish rows, each with the weight of one Trawler row | none |
| S3-B4k | Trawler + 4,396 international rows, chosen `lam` | none |
| S3-B20k | Trawler + 19,630 international rows, chosen `lam` | none |
| S3-C4k | Trawler | PhreshPhish phishing score (model on the 4,396 rows) |
| S3-C20k | Trawler | PhreshPhish phishing score (model on the 19,630 rows) |
| S3-AC | as S3-A | as S3-C, chosen subset |
| S3-Ctext (secondary) | Trawler | text-only PhreshPhish score, chosen subset (see 8a) |

Protocols (the same pages as the BERT runs):

- **October:** train on the 5,665 time-train pages, then score the 1,896-page October time test.
- **Gap:** train on all 8,093 October-store pages, as production, then score the 3,204 gap pages.

Seeds 1, 2 and 3. The seed changes the inner and outer folds, so it measures the stacking spread.

## 8. Evaluation

We use the same code as runs 11 and 12 (`pp_compare.py` functions):

- standalone: phishing, lookalike and other-scam recall; scam precision, recall, F1 and AP; casino
  precision and recall; false scam on legit, login and payment pages;
- referral at 1%, 5%, 10%, 15% and 20%;
- coverage-risk and AURC;
- routed at the variant's own production-style thresholds: LLM calls per 1,000 pages, scams
  dropped, false blocks;
- pairs against S3-0, with distinct pages and campaigns next to page-seed counts;
- against production S3 on the gap pages;
- mean difference against S3-0 over the seeds, with a group bootstrap interval;
- lookalike tiers as a sensitivity analysis.

BERT C and D (run 12) are the reference.

**October reference.** Production S3 trained on the October test pages, so it is not a reference
on October. On October, the reference is the time-split S3: trained on the 5,665 time-train pages
only, with thresholds from their out-of-fold scores (`s3-v2-predictions.npz`). S3-0 must reproduce
it. Production S3 is a reference on the gap pages only.

**Primary question:** at production-style thresholds on the gap pages, does a variant send fewer
pages to the LLM without more dropped scams and without more false casino blocks?

**Decision rule** (fixed before the test pages are read). A variant is a candidate if both of
these are true on the gap pages, as the mean over 3 seeds against S3-0:

1. the LLM calls per 1,000 pages are lower, and the bootstrap interval is below 0; and
2. the scams dropped are not higher by more than 0.5, and the casino false blocks are not higher
   by more than 1.

On the October time test, the same result must not reverse. A candidate goes to the holdout only
together with a locked BERT or S3 candidate, and only after a decision by the user.

**Added criteria** (added on 16 December 2026, before any S3 run). The rule above does not change.
`s3_pp.py criteria` computes all three. All comparisons are against S3-0, as the mean of 3 seeds,
on the gap pages, and the October result must not reverse:

- **E1, lower LLM use with comparable detection.** At 2 or more of the 10%, 15% and 20% budgets, the
  variant reaches the missed-scam count of S3-0 with a referral budget at least 1 point lower.
- **E2, better detection with comparable LLM use.** At 2 or more of the 5%, 10%, 15% and 20% budgets,
  all of these are true:
  - the mean missed scams are lower by 1 or more;
  - more distinct pages are recovered than newly missed;
  - the local false scams on legit pages are not higher by more than 1.

  E2 is also true when the routed LLM calls are within 10 per 1,000 of S3-0, the dropped scams are
  lower by 0.5 or more, and the false blocks are not higher by more than 1.

For each budget (5%, 10%, 15%, 20%), the trade-off table gives:

- the mean remaining missed scams of both models;
- the local false scams on legit pages;
- the distinct pages and campaigns recovered and newly missed, with page-seed counts;
- the referral budget that the variant needs to match the reference.

At a fixed budget, the LLM use is the same by construction. So a fixed budget measures detection,
and the matched budget measures LLM use. The comparisons are against S3-0, production S3 (gap only),
BERT C and BERT D. Run 12 uses the same table for D against C, B and A (`pp_compare.tradeoff`).

## 8a. What S3-C reads

S3-C reads three inputs:

- the page text: title, description and the first 1,500 characters, as character n-grams. The text
  is the same as the S3 text head input.
- the hostname, as character n-grams.
- 8 form flags.

It does not read the URL path. Thus most of the international phishing knowledge must come from
the page content. `ppmodel` measures each input alone with the same C: text, hostname, form flags,
and hostname with form flags. It gives the PhreshPhish grouped-CV AUC and the AUC on the Trawler
time-train pages for scam, phishing or lookalike, other scam and casino against legit. As a
secondary variant, **S3-Ctext** uses the text-only PhreshPhish score as the tree feature. It shows
how much of S3-C comes from the page content.

## 8b. URL-path diagnostic for BERT (`url_path_diag.py`)

The BERT input starts with `url: host/path`. PhreshPhish rows (`pp_intl.cmd_fetch`) and Trawler
rows (`export.py`) both include the full path, without the query string. So arms B, C and D saw the
path asymmetry in stage 1. Arm A never saw PhreshPhish, so it is the control. The stage-1
directories keep only the encoder, so the diagnostic scores the 12 final checkpoints. It is
inference only, and only the URL line changes:

- **PhreshPhish rows that no stage 1 trained on** (397 rows): the D held-out rows outside the 4k
  training part. Path rows are scored as host only. Root rows are scored as host + `/index.html`.
- **Trawler pages with a path:** the validation pages (84), October (163) and gap (321). These are
  scored as host only.
- **Trawler root pages (secondary):** all scams, every legit page that any model calls scam, and 300
  random legit pages. These are scored as host + `/index.html`.

Read-out:

- the change of p(scam) and of the scam decisions by label;
- the false scams and missed phishing on root pages against path pages;
- arm A against B and C (4k) against D (20k).

The saved probabilities are checked on 32 pages per checkpoint.

## 9. Cost

- **Training.** S3-0, S3-A and S3-C cost as much as one S3 training per fit: 36 text-head fits and
  6 tree fits per protocol and seed, 6 parallel jobs. S3-B fits its text head on up to 25,000 rows,
  so it costs more. We measure the minutes per run, and `run` records them. In a smoke test, one fit
  on 800 training rows took 70 s. It ran on one core at below-normal priority while D trained. The
  wide (2^20) logistic regression is most of the cost. Estimate with 6 jobs: about 5 to 10 minutes
  per S3-0, S3-A or S3-C run (about 30 runs, 3 to 5 hours) and 15 to 25 minutes per S3-B run (16
  runs, 4 to 6 hours). Total: about 7 to 11 hours of otherwise idle Dev Box time, with no GPU and
  no download. The S3-C model fits once
  for each subset (a few minutes), and it is frozen after that. A Pi does not need to train it again.
- **Inference.**
  - S3-A and S3-B: none. The model has the same form and size.
  - S3-C: one hostname hashing and one sparse dot product per page, below 1 ms. `ppmodel` measures
    it. The extra weights are about 1.3 million (5 MB as float32). The S3-C model hashes the text the
    same way as the S3 text head, so the hashed text can be shared.

## 10. Order of work

The BERT run D finishes first. S3 work starts after it, at below-normal priority.

1. `prep`. Done on 16 December: 11,297 Trawler rows, 0 new feature rows, no holdout page.
2. Run S3-0 seed 1 on both protocols, then `verify`.
3. `ppmodel 4k` and `ppmodel 20k`.
4. October seed 1 for S3-A, S3-B (both subsets, all `lam` values), S3-C4k and S3-C20k. Then `select`
   and S3-AC.
5. The chosen variants on all seeds and both protocols, then `eval` into
   `summary/s3-pp-compare.json`.
6. README run 13 and a local commit.
