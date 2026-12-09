# Targeted collection for phishing and lookalike pages (draft, 9 December 2026)

Status: **proposal only. Nothing is enabled.** The normal Pi collection continues unchanged. This
plan needs the user's approval of the Pi change and the API cost before any run.

## Why

- The single-model results are limited by brand phishing and lookalike pages: 85 phishing pages
  and 85 lookalike pages in all labelled data. The gap has 7 phishing campaigns.
- C1 (brand, domain and form-destination evidence) could not be tested. No labelled page is on an
  official brand domain or on a known third-party domain (`c1-coverage.json`).
- The new random data (B) adds only 6 or 7 phishing campaigns and no legitimate login/payment page
  of the same brands.

## Three streams, kept apart

| Stream | What | Can it reach the classifier in production? | Evaluation set |
| --- | --- | --- | --- |
| 1. Brand campaigns | New phishing and lookalike pages of pack brands: brand title phrases and brand hostname tokens, on Hungarian pages | Yes | "brand search" (production-eligible, not random); never pooled with random traffic |
| 2. Official controls | Verified login and payment pages on the brands' own official domains | **No**: the pack allowlist removes them before S1 | "official-domain controls" only; never pooled with production-eligible traffic |
| 3. Third-party flows | Legitimate pages on other domains that carry a flow of a pack brand (merchant checkout handing off to a payment provider, a utility bill portal, a courier tracking partner) | Yes | "brand search" (legitimate side), with the relationship record |

Random language-search traffic stays the main evaluation set. The three streams are reported
separately, each with its own denominator.

## Rules

- **Holdout.** Only pages with first_scan before 2026-12-08T00:00:00Z. The urlscan.io history goes
  back about 89 days, so the earliest usable pages (about 10 September) expire first: the run must
  start soon after approval. Pages after 8 December are not collected for research until a
  candidate is locked (`HOLDOUT.md`: the groups of brand pages could overlap holdout campaigns).
- **Campaigns.** A campaign is a group (registered domain and kit title, as in the time test).
  Report distinct new campaigns, not pages. A campaign that has a page in the October data or the
  gap is not new.
- **Labels.** The normal label pipeline (Haiku, then Sonnet). All brand-sign pages go to Sonnet.
  No paid human review and no software-filled report forms. Official controls get no LLM label:
  their label comes from the verified domain.
- **Pack version.** The pack of 30 November 2026 (SHA-256 in `c1-coverage.json`) guides the
  queries. Its use on the gap pages (23 November to 8 December) is retrospective: it was edited
  inside that period.
- **Store.** A separate research store on the Pi (for example `data-research/trawler.db`), never the
  production store. The research store publishes nothing.

## Authorized third-party relationships

A new research file, `research/bert/third-parties.yaml`, not the pack, until each entry is
verified. One entry for each relationship:

| Field | Meaning |
| --- | --- |
| brand | pack brand id |
| third_party_domain | registered domain of the third party |
| flow | what the visitor does there (card payment, bill payment, parcel tracking, login) |
| scope | which pages: a path or host pattern; which part of the flow |
| source | a page on the brand's own official domain that names the third party (or a public register) |
| verified_on | date of the check |
| verified_by | person |
| expires | date for a new check (for example 6 months) |

A domain without an entry stays "unknown". The pack domain lists are also checked against the
brands' own websites, with the same fields (the pack says they come from memory).

## Proposed Pi change (not made)

1. A research query set in `trawler/sources/urlscan.py`, off by default, used only with a separate
   config file:
   - stream 1: `page.domain:*<token>*` for the national brand hostname tokens (6 characters or
     more), and the existing title phrases, with a Hungarian page filter for short tokens;
   - stream 3: `domain:<official domain> AND NOT page.domain:<official domain>` on Hungarian
     pages (pages that load a resource from a brand domain);
   - stream 2: `page.domain:<official domain>` with login or payment paths, saved without an LLM
     label.
2. A one-time backfill with that config over 2026-09-10 to 2026-12-08 into the research store,
   with `--target` caps for each stream.
3. Copy the research store to the Dev Box with `sqlite3.backup`, as for the gap.

## Expected cost (one-time, Batches API prices measured on the gap run)

Measured on the gap backfill: Haiku $0.00018 and Sonnet $0.00325 for each page; the whole gap run
(8,063 sites, 4,872 Haiku and 1,507 Sonnet verdicts) cost $5.79.

| Stream | Pages (cap) | LLM | Estimate |
| --- | --- | --- | --- |
| 1. Brand campaigns | about 1,500 | Haiku all, Sonnet for brand-sign pages (about 60%) | about $3 |
| 3. Third-party flows | 2,000 | Haiku all, Sonnet 10% sample and brand-sign pages | $1 to $7 |
| 2. Official controls | 500 | none | $0 |
| **Total** | | | **about $5 to $10**, at most $15 with the caps |

urlscan.io: search requests only, inside the current key's quota; no new scan submissions.

## Expected yield and its limit

The earlier brand backfill found 35 phishing pages in 21 groups over 87 days (the brand-search
set). The new period before the holdout (20 November to 8 December) and the new query types can
add perhaps 5 to 15 new phishing campaigns. **That is probably not enough for 20 new campaigns.**
More campaigns need collection after a candidate is locked, or a change of the holdout plan that
the user decides.
