# Targeted collection for phishing and lookalike pages (9 December 2026)

Status: **implemented, NOT enabled.** The code is `research/bert/collect.py`. Nothing runs until the
user starts it on the Pi. The normal Pi collection continues unchanged. Step A (no cost) and
Step B (paid) each start only on the user's decision.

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

## Implementation (done, disabled)

`research/bert/collect.py` uses the Trawler pipeline parts but changes no file of `trawler/`. The
normal service, its store and the production routing do not change. Tests:
`research/bert/test_collect.py` (10 tests: holdout cut, dedup before the LLM, cap across restarts,
brand-sign pages to Sonnet, group caps, controls without the LLM, relationship records, hashed
exclude file, refusal of the production data folder, no hostnames in the status).

| Part | What it does |
| --- | --- |
| Store | `data-research/trawler.db` (config `research/bert/pi/trawler-research.yaml`). The script refuses a data folder whose name does not contain "research". |
| Holdout | Each query ends at 2026-12-08T00:00:00Z. A search result with a later scan time is dropped before it is stored. |
| Streams | Column `research_pages.stream`: r1 brand campaigns, r2 official controls, r3 third-party flows. A host that two streams find goes to r2, then r1, then r3. |
| Dedup | `exclude.json.gz`: SHA-256 of 20,546 hostnames, 17,321 registered domains and 3,962 scam/casino kit titles of all pages before the holdout start in the four Dev Box stores (October data, brand search, gap). A match gets the state `known` and never goes to the filter or the LLM. |
| Group caps | At most 2 pages of one registered domain and 3 of one kit title go to the LLM. Stream caps: r1 1,500, r3 2,000 pages, r2 500 controls (25 per brand). The rest get the state `held`. |
| Labels | The gap protocol (Haiku, then Sonnet, batch, 10% Sonnet sample). Also, every page with a brand sign goes to Sonnet. No paid label for pages that the filter removes. |
| r2 controls | Only domains in the `official` part of `relationships.yaml` with a full record. A page with a password or card field gets the label legit from that record, with no LLM. |
| r3 relation | `verified:<n>` if the host and path match a full `third_party` record that has not expired, else `unknown`. It is computed again at each cycle, so a record added later counts. |
| Production eligibility | `research_pages.production_eligible` = 1 if the production filter passes the page to S3. |

### Changes from the draft

- The queries are in the research script, not in `trawler/sources/urlscan.py`.
- r1 uses the same 66 queries as the earlier brand search (all brand tokens of 4 characters or more,
  with a Hungarian filter for short or international tokens), not only tokens of 6 characters or
  more. So the dedup against the brand-search store is exact.
- r2 searches the whole official domain and keeps pages with a password or card field. A path
  filter in the search was not used, because its syntax is not tested.
- r2 needs verified records. `relationships.yaml` is empty now, so **r2 has 0 queries** and r3
  has no verified relation until the user fills the file.

## The $15 cap

```
committed = SUM(verdicts.cost_usd in the research store) + reserve of each open LLM job
reserve   = 0.013 USD for a Haiku job (it can still go to Sonnet), 0.012 USD for a Sonnet job
```

- A new page goes to the LLM only if `committed + 0.013 <= cap`.
- The reserve is above the most expensive single request of 12,000 Haiku requests (0.00077 USD) and 4,600
  Sonnet requests (0.0108 USD) in the existing stores.
- The cap is saved in the store at the first run. A restart reads the spent amount and the open
  jobs from the store, so the cap holds across stops, crashes and reboots.
- A later `--cap` can lower the cap. Only `--raise-cap` raises it.
- The test `test_cap_holds_across_restarts` charges each request at the reserve, restarts 6 times
  with `--cap 1.0`, and checks that the spent amount plus the reserve of the open jobs never passes the saved cap.
- Batches that were sent before a stop are still billed. Their cost is inside the reserve, and the
  next run reads their results.
- `llm.daily_budget_usd: 15` in the config is a second guard.

## Activation decision

**Step A, no cost (search API only).** It finds and counts the candidates. It does not open pages,
fetch scan results or call the LLM.

**Step B, paid (up to $15), only after the user approves it.**

### Files on the Pi

`dist/trawler-research.tar.gz` (SHA-256 `ae7a886d…8ba7`) has the script, its test, the config,
`relationships.yaml` and `data-research/exclude.json.gz` (hashes only). The `trawler/` code on the
Dev Box is the same as in `~/trawler-gap` on the Pi (checked with `diff` against
`dist/trawler-gap.tar.gz`), so the script uses the existing `~/trawler-gap/.venv`.

```
tar xzf ~/Downloads/trawler-research.tar.gz -C ~/trawler-gap && cd ~/trawler-gap
```

```
read -rs URLSCAN_API_KEY && export URLSCAN_API_KEY
```

```
read -rs ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY
```

### Step A command (no cost)

```
PYTHONPATH=. nohup .venv/bin/python research/bert/collect.py run --discover-only --loop > research.log 2>&1 &
```

### Step B command (paid, cap 15 USD)

```
PYTHONPATH=. nohup .venv/bin/python research/bert/collect.py run --loop --cap 15 > research.log 2>&1 &
```

### Status, stop and resume

```
PYTHONPATH=. .venv/bin/python research/bert/collect.py status
```

```
tail -n 30 research.log
```

```
pkill -INT -f "research/bert/collect.py run"
```

To resume, run the same command again. The plan, the dedup state, the spent amount and the cap
come from the store.

### Copy to the Dev Box

```
.venv/bin/python -c "import sqlite3; sqlite3.connect('data-research/trawler.db').backup(sqlite3.connect('research-copy.db'))"
```

### Date range and queries

- Range: from 2026-09-10T00:00:00Z to 2026-12-08T00:00:00Z (the end is not included).
- urlscan.io keeps about 89 days, so the real start is the run day minus 89 days. A run on
  10 December starts at about 12 September. Each day of delay loses one day at the start.
- 96 queries: r1 66 (title phrases and hostname tokens of the 30 pack brands, not on their official
  domains), r3 30 (Hungarian pages that load a resource from the brand's official domains, not on
  those domains), r2 0 (no verified official records). Examples:
  - r1 `page.title:("<brand phrase>") AND NOT page.apexDomain:(<official domains>)`
  - r1 `page.domain:(*<brand token>*) AND (page.language:hu) AND NOT page.apexDomain:(<official domains>)`
  - r3 `domain:(<official domains>) AND (page.language:hu) AND NOT page.apexDomain:(<official domains>)`
- `collect.py plan --show` prints all queries.
- A query with more than 500 results is cut into two date halves.
- The r3 field `domain:` (domains that a page loads) is not tested on this key. If urlscan.io
  rejects it, Step A stops with the HTTP status, and the query stays open.

### Step A result (10 December 2026, Dev Box, search only, $0)

New candidates after the dedup: r1 20 (20 domains), r2 87 hosts on 8 verified official domains, r3 86 (83
domains, 91% one payment provider). 203 searches, no failed query. Details and the Step B recommendation:
README, "Phase 2, run 6". **Step B: recommended cap `--cap 2` (worst case $1.38), on the Pi, after approval.**

### Expected numbers (estimates; Step A replaces them with counts) (written before Step A)

The basis is measured data:

- The earlier brand search ran the same r1 queries from 25 August to 20 November. In 87 days, it found
  15 phishing and 33 lookalike registered domains.
- On the gap pages (15 days, Hungarian, fully searched), 62 labelled pages load a resource from an
  official brand domain. Of these, 24 are legitimate pages with a password or card field on 24 different
  domains, all production-eligible, 49 of the 62 pages from one brand. There are also 8 phishing pages
  (2 domains) and 1 lookalike.
- The random October windows cover about 40% of the hours from September to November, so about 60% of
  r3 pages in that period are new.

| Item | Estimate |
| --- | --- |
| Searches | 200 to 400 (300 a day): Step A takes 1 to 2 days |
| New phishing campaigns | 3 to 10 (r1: 1 to 5, mostly 20 November to 8 December, because the same queries already ran to 20 November and the gap has the Hungarian pages; r3: 2 to 6) |
| New lookalike campaigns | 2 to 7 (r1 only) |
| Production-eligible legitimate login or payment pages (r3, relation unknown) | 35 to 110 distinct domains; most of one brand |
| Verified third-party flows | **0** until `relationships.yaml` has records |
| Official controls (r2) | **0** until `relationships.yaml` has records; with records, about 1 to 3 login or payment hosts for each brand |
| Pages for the LLM | 300 to 700 |
| Cost | about $0.5 to $3 (r1: all to Sonnet, $0.0034 a page; r3: $0.0005 to $0.0035 a page); the cap is $15 |

**The yield stays below 20 new phishing campaigns.** This is lower than the draft (5 to 15), for
two reasons. The dedup removes the pages that the brand search and the gap already have. Also, the
same r1 queries already ran to 20 November.

### What this collection cannot find

The four gap lookalike pages that production S3 drops would not be found:

- no pack brand token in the hostname;
- no pack title phrase;
- no resource from a pack official domain;
- the copied organizations are not in the pack.

Pages like these need a different search signal: copied sites of organizations that are not in the
pack. That is not part of this plan.
