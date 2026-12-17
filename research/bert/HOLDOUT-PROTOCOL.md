# Prospective holdout protocol (frozen 17 December 2026, run 14)

The prospective holdout is sealed. This protocol fixes everything before anyone reads a holdout
label or score. Nothing in it may change after the seal is opened. A change before that date needs a
new version of this file, committed before the opening.

## 1. Question

Can a local routing policy send about 10% of the pages to the commercial LLM and keep the scam
detection of production S3, which sends about 20% of the pages?

## 2. Holdout pages

- Pages with `first_scan` at or after 2026-12-08T00:00:00Z, labelled by the running labeler (no
  extra paid labeling). The same label rules and stores as the gap pages.
- Reference label: the stored LLM pipeline decision, as for the gap. The four ambiguous lookalikes
  and all other labels stay as they are.
- All pages count. The report also gives the pages of campaigns with no page before the holdout.
- **Opening date:** the first day on which the holdout has **220 scam pages** (see section 6), or
  2027-03-01, whichever comes first. If the count is lower on 2027-03-01, the report is descriptive
  only, and the acceptance decision waits for more pages.
- Before the opening, only the page count and the scam count may be read (to know the date). No
  score, no label per page, no model output.

## 3. Frozen candidates

All choices below use training and validation data only. The values are in
`summary/holdout-freeze.json`.

| Item | Frozen value | How it was chosen |
| --- | --- | --- |
| Code | commit of this file (recipes as of `1d2f0d9`) | – |
| S3-B4k | `s3_pp.py` variant S3-B4k-l0.25, seed 1, gap protocol (trained on the 8,093 October-store pages, as production) | seed 1 = the production seed, fixed before any result |
| S3-B4k model check | refit with one thread; the gap scores must match the stored hash within 1e-9 | the model is not stored |
| BERT C | checkpoint `ppC-s3` (SHA-256 in the freeze file) | best validation scam AP: 0.587 against 0.516 (s1) and 0.512 (s2) |
| Pair | the mean of the S3-B4k and BERT C probabilities | – |
| Referral rule | a page goes to the LLM if its top probability is at or below the cutoff | – |
| Pair cutoff (primary) | 0.99408 (10% of the 1,120 validation pages) | validation pages with the S3-B4k out-of-fold score |
| S3-B4k cutoff | 0.99825 (10% of its out-of-fold training scores) | out-of-fold scores |
| BERT C cutoff | 0.99612 (10% of its validation pages) | validation pages |
| Copy rule (secondary) | `clone_signal.py`, `names_that_site_young_domain` | post hoc (from the gap pages) |
| Comparator | production S3 `hu-2026-11`, routed, with its own thresholds | unchanged |

A page that is not referred keeps the local decision (argmax). Local "scam" counts as caught. Local
"scam" on a legit page is a false block. Local "casino" on a legit page is a false casino decision.

## 4. Arms

- **Primary:** Pair at the frozen 10% cutoff.
- **Secondary (reported, they do not decide):** Pair + copy rule; Pair at the frozen 12.5% and 15%
  cutoffs; S3-B4k alone and BERT C alone at their frozen 10% cutoffs; the oracle-quantile results
  (the exact 5, 10, 12.5, 15 and 20% of the holdout pages) for comparison with runs 10 to 14.

## 5. Metrics

Primary:

1. **LLM share:** referred pages / all pages (the real share, not the target).
2. **Missed scams:** scam pages that are neither referred nor called scam locally; for production,
   the scam pages that it drops. Paired against production on the same pages: recovered and newly
   missed pages and campaigns.

Secondary: missed scams by type (phishing, lookalike by tier L1/L2/L3, other scam); false blocks
and false casino decisions on legit pages, also on legit login or payment pages; casino precision
and recall; LLM calls per 1,000 pages; the 3-seed variation of the BERT C arm (C1 and C2 as a
sensitivity check only).

## 6. Sample size

The margin is the largest acceptable increase of missed scams, as a share of all scam pages. On the
gap, the pair and production disagree on 6 of 47 scam pages (12.8%). With that rate, a one-sided
5% test and 80% power, a true difference of 0 needs:

| Margin (share of scams) | Scam pages | Weeks at the gap rate (about 22 scams a week) |
| --- | --- | --- |
| 0.04 (2 in 50) | 493 | 22 |
| 0.05 | 316 | 14 |
| **0.06 (3 in 50)** | **219** | **10 (about mid-February 2027)** |
| 0.08 | 123 | 6 |
| 0.10 | 79 | 4 |

The protocol uses the margin 0.06 and a minimum of **220 scam pages**, of which at least 30 are
phishing or lookalike pages. If there are fewer than 30, that part is descriptive.

## 7. Acceptance criteria (primary arm, all must pass)

1. LLM share at most **12%** (target 10%; the cutoff is fixed in advance, so the share can move).
2. Missed scams: the upper bound of the one-sided 95% interval of (pair − production) / scam pages is
   at most **0.06**. The interval is a campaign-group bootstrap (10,000 draws). The point estimate
   is at most +0.02.
3. Phishing and lookalike L1 pages: the pair misses at most 2 more pages than production.
4. False blocks on legit pages: at most 1 per 1,000 legit pages, and none on a legit login or payment
   page of a pack brand.
5. False casino decisions on legit pages: at most production's auto-casino count + 1 per 1,000 legit
   pages.

**Decision:**

- If all criteria pass, propose a shadow run on the Pi. This is a separate user approval, and it
  includes Pi latency and memory.
- If criterion 1 fails and the others pass, report the share that the pair would need.
- If criterion 2 or 3 fails, report the missed pages by type, as in run 14 section 2.

## 8. Label review (no paid labeling)

The pages where the pair and production disagree (expected 15 to 30) go to the user for a blind
review: the reviewer does not see which model caught the page. The primary analysis uses the
original labels. A second analysis uses the reviewed labels. The run 12 tier rules give the lookalike
tiers of the holdout pages.

## 9. Steps on the opening day

1. Check the code commit, the BERT C checkpoint hash and the prep hash.
2. Refit S3-B4k (about 5 minutes) and confirm the gap score hash.
3. Score the holdout pages with S3-B4k, BERT C (about 0.26 s per page on the Dev Box) and
   production S3.
4. Compute the copy-rule flags (`clone_signal.py` code, without change).
5. Run the analysis once, and commit the report.
