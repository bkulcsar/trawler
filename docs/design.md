# Design

This document explains why Trawler works as it does, and what the measurements were. The
numbers come from the Hungarian pack: a research run from August to November 2026 on a
Raspberry Pi 4, with 8,786 LLM labels and a human review of 143 pages.

## 1. The problem

Phishing and scam lists are good for global brands and English pages. Local scams (a fake
parcel fee of the national post, a fake fine of the local police, a copy of a local bank, an
illegal casino in the local language) appear later on these lists, or never. The people of a
small country get little protection.

A local list needs three things: a stream of candidate pages of the country, local knowledge
to judge them, and a judge that scales without a large team.

## 2. The source: pages that someone already scanned

A first idea was the certificate transparency stream with a hostname matcher. It found only
about one third of a set of confirmed local scam sites: many scam hostnames have no brand name
in them.

A scan service such as urlscan.io gives more: the saved page, the loaded files and the facts of
each scan, and a search by page language. About 500 Hungarian pages a day are scanned there, so
Trawler can look at all of them; it needs no brand list to find candidates. The free plan
(1,000 searches and 10,000 downloads a day) is sufficient for one country of this size.

Rules for every source:

- Trawler never opens a candidate page. It reads only stored evidence.
- The verdicts of the source and of other people (malicious flags, tags, votes) are left out of
  the evidence. They can change after the scan, and a model that learns them learns the
  answer, not the page.
- The search history of urlscan.io is about 90 days in practice. A backfill of random past
  windows gives a quick, unbiased first data set.

## 3. The funnel

Each stage decides only the pages that it is sure about and sends the rest on. The LLM is the
last stage, because it is the most expensive one.

### S1 filter (free)

Real brand domains and licensed casinos are removed. An old domain (more than 2 years, or in
the Tranco top list) is removed only when the page shows no risk sign: a brand in the hostname
or title, a password or card field, a lure word or a casino word in the title. Criminals put
phishing pages on hacked old sites, so the sign keeps those.

In the random data, the filter removed about 45% of the pages at no cost. A random 5% of the
removed pages goes to the LLM anyway, to measure what the filter misses.

### The hostname matcher

Tokens of each brand are searched in the hostname: long tokens inside labels and with near
spellings, short tokens only as complete label parts with local context (a country label such
as `hu`, or a local lure word). International brands need local context, because they have
many real sites abroad.

A measured lesson: a pattern of the form `(?:\d+)*` made the matching time double with each
digit of a hostname. A hostname with 40 digits needed days and stopped the service. The pattern
now takes one digit for each step; the results on 213,895 hostnames did not change.

### S2 kit memory (free)

Criminals copy one kit to many domains. For each confirmed page (a human verdict, or a high
confidence verdict of a page that went through all LLM layers), Trawler keeps 5 fingerprints:
a SimHash of the tag structure, a SimHash of the visible text, the rare loaded files, the
favicon, and the form fields. A new page inherits a class only when one confirmed page matches
in 2 kinds with the text or the form among them, or in 3 kinds.

Structure and files alone are not sufficient: parking pages and site builders share them. A
first rule without this condition made 4 errors on parked pages. With the rule, the kit memory
decided 2.8% of the pages in a time simulation, with 0 errors.

### S3 classifier (free)

About 60 features from the search fields, the saved page and the scan facts (hostname shape,
domain and certificate age, form fields, loaded domains, scan method, brand signs), plus a text
model (hashed character n-grams of the title, description and visible text, with a logistic
regression). Gradient-boosted trees combine them.

- **Leakage control.** The text scores that the trees learn from come from cross-validation.
  The tests are grouped by registered domain and by kit, so copies of one kit are never in the
  training and the test part at the same time. A second test trains on the earlier weeks and
  tests on later pages of new domains.
- **Thresholds.** The limit for "sure legit" loses at most 2% of the scams in cross-validation.
  Pages with a brand or form sign have their own, stricter limit: no brand scam of the training
  data may be dropped.
- **Results.** Cross-validation on random pages: 20% of the pages to the LLM, 3 of 87 scams
  lost, no brand scam lost. Later weeks and new domains: 36% to the LLM, 1 of 39 scams lost.
- **Text hashing** instead of a vocabulary: the model file then contains no text of the pages,
  and a training needs about 1.1 GB of memory (a Raspberry Pi can train it). The quality was the
  same within the noise of the test.

### LLM layers

Layer 1 reads every page that the free stages sent. A page goes to the next layer only when the
verdict is in `pass_on`. The default sends **harmful and unsure** verdicts on: in the review,
about 30% of the pages that the second model called unsure were harmful, so stopping them would
lose real scams.

- **One prompt for all providers.** The page evidence goes into a marked data block, and the
  answer must match a JSON schema: reasons first, then the category, the copied brand, what the
  page asks for, and the confidence.
- **Categories:** phishing, lookalike (a brand copy that asks for nothing yet, or a decoy page),
  other scam, gambling, benign, parked, unsure.
- **Casino rule.** A sure casino verdict of the first layer goes no deeper, except a 10% sample:
  the first model was good enough for casino pages.
- **Batch.** With Anthropic, a batch layer costs half the price; the answers come in a later cycle.
  The jobs are in the store, so a restart loses nothing.

## 4. Labels and the human review

The review showed that the boundary between phishing and lookalike is not stable: it depends on
whether the saved page already has the form. The person and the LLM agreed on "brand scam" for
92 of 93 pages, but on phishing against lookalike for only 79 of 93. So the classifier uses
three classes: **scam** (phishing, lookalike, other scam), **casino** and **legit** (benign,
parked). The store keeps the detailed categories.

The review page shows the screenshot and the facts, hides the LLM verdict until the person
decides, and writes all page data as text, never as HTML.

## 5. Training that does not hide its own errors

When the classifier drops a page, the LLM does not read it, so that page never gets a label. A
model that learns only from the pages that it sent on can never learn from its own misses.

- **Audit sample:** the LLM also reads a random share of the dropped and the casino pages. A
  page of a 5% sample counts 20 times in the training, because it stands for 20 similar pages.
- **A new model from all labels** each time, not a continued old model: tree models cannot
  correct old trees, and a model that learns only new pages forgets old kits.
- **Shadow test:** a candidate model decides next to the active one. It replaces the active model
  only when it loses no more scams and does not send more pages to the LLM.
- **A store model as a prior:** its scores are inputs of the new model, so a new user with few
  labels keeps its knowledge.

## 6. Safety of the code

- Model files: skops, with a list of permitted types and a SHA-256 check. No pickle.
- The HTML parser of some Python versions can be very slow on broken pages: each parse runs
  in a child process with a time limit.
- The web app: local address only, Host and Origin checks, a token, a strict content security
  policy, and only safe settings.
- Exported lists: hostnames only, never paths or queries; IP addresses and very popular domains
  never.

## 7. Open questions

- Grey pages: income funnels that collect contacts, self-hosted tool logins, anonymous logins on
  disposable hosts. The categories do not decide them yet.
- A visual stage (logo match on the screenshot) would find copies with no brand text. It needs
  more computing power than a Raspberry Pi.
- More sources: the certificate stream as candidate names for a scan service.
