# Proposal: a local encoder layer for Hungary

Status: **proposal**. Nothing is built or trained. Date: 1 December 2026.

## 1. The question and the short answer

**Question.** Can a small, local, fine-tuned encoder model (BERT family) decide a large part of
the pages that now go to the paid LLM layers (Claude Haiku, then Claude Sonnet), without the
loss of more scams?

**Short answer.** Perhaps, but our data cannot show it yet. We have 156 brand-scam pages, which
are 83 independent templates, and 131 pages with a human verdict. A fair test needs more
independent scams and a human test set. The first work is data and evaluation, not a model.

This proposal follows the technical handover "Hungarian phishing detection using specialized
language models" and the article by Le, Hoang and Nguyen-Vinh, *Content-aware malicious website
detection using multilingual BERT*, Discover Computing 29:684 (2026).

Each fact has a mark:

- **[M]** measured in this work, on our stores;
- **[V]** verified from a public source (link given);
- **[E]** an estimate or an assumption. Do not use it as a fact.

## 2. What Trawler has now

The funnel (see [design.md](../design.md)): source → S1 free filter → S2 kit memory → S3
classifier → LLM layers (Haiku, then Sonnet) → human review. "S" is "stage". S3 is a fast
statistical model: a character n-gram text model (TF-IDF and logistic regression) and decision
trees on about 60 URL, TLS, form and brand features. It drops only the pages that it is sure
are legitimate, and it sends all other pages to the LLM layers. The encoder is a candidate for a new
step between S3 and the LLM layers. Section 8 explains where it fits.

Parts that the encoder work can use without change:

| Part | File | Use for the encoder |
| --- | --- | --- |
| The stores (saved DOM, scan result, screenshot, labels) | `trawler/store.py` | The training data |
| The page reader (visible text, inputs, form hosts, description, link hosts) | `trawler/evidence.py` | The same input text in training and in production |
| The brand matcher and the pack | `trawler/match/`, `trawler/packs/hu/` | The brand context (brand, official domains, relation) outside the model weights |
| The dataset loader, label merge and weights | `trawler/classifier/dataset.py` | Labels, label source (human, deep, first), groups |
| The kit fingerprints | `trawler/classifier/kits.py` | Template groups against leakage |
| The evaluation (group folds, time test, funnel statistics, thresholds) | `trawler/classifier/__main__.py`, `model.py` | The same measure for the encoder and S3 |
| The model file format and the model store | `trawler/classifier/modelfile.py`, `trawler/models.py` | Publication of a trained model |
| The LLM layer protocol (`pass_on`, depth, unsure) | `trawler/stages/llm.py`, `trawler/llm/` | A local layer that sends unsure pages on |

## 3. The data inventory [M]

The two stores on the Dev Box: `backfill.db` (random past time windows, August to November
2026) and `labels.db` (the live service, November 2026).

| Item | Count |
| --- | --- |
| Labelled pages (after the merge of the two stores) | 8,093 usable (9,059 label rows) |
| Classes | legit 6,679, casino 1,072, scam 342 |
| Scam: brand scam (phishing + lookalike) | 156 |
| Scam: other scam (investment, shop, other) | 186 |
| Label source: human | 131 (93 brand scams, 30 benign, 5 other scams, 3 casinos) |
| Label source: deep (Haiku and Sonnet) | 2,355 |
| Label source: first layer only (Haiku) | 5,607 |
| Unsure labels (not used for training) | 678 |
| Pages from the random language search (an unbiased sample) | 5,126, with 87 scams |
| Saved DOM | 9,034 of 9,059 label rows |
| Screenshot | all label rows |
| Page language (urlscan.io) | hu 94%, en 2%, others 4% |
| Scam pages by scan month | Aug 15, Sep 109, Oct 137, Nov 81 |

Fields that the stores have for each labelled page: URL, first hop of the redirect, title,
language, domain age, TLS issuer and date, IP, ASN, country, Tranco rank, saved DOM, the full
scan result (requests, files, hashes, link domains), screenshot, the LLM verdicts of each layer
(category, confidence, brand, `asks_for`, reasons, cost), and the human verdict if there is one.

Fields that the stores do **not** have: WHOIS data other than the domain age, and a verified
target brand for each page (the LLM brand field is filled on 443 of 8,786 rows). The redirect
chain is only in the raw scan result; the features use the first hop and the final URL.

## 4. Template groups and leakage [M]

Scam kits are copied to many domains. A random split puts copies of one kit into the training
set and the test set, and the score is too high. We joined pages into groups by:

1. the registered domain;
2. the scam or casino kit title (digits removed), as S3 does now;
3. a strong kit-memory match between two pages of the same class (`kits.strong_match`).

| Class | Pages | Groups (1 + 2) | Groups (1 + 2 + 3) | Largest groups | Single pages |
| --- | --- | --- | --- | --- | --- |
| Scam | 342 | 192 | **172** | 73, 22, 9, 9, 6 | 134 |
| Brand scam | 156 | | **83** | | |
| Other scam | 186 | | **90** | | |
| Casino | 1,072 | 971 | 853 | 75, 17, 12, 10, 7 | 780 |
| Legit | 6,679 | 5,962 | 5,962 | 30, 24, 14, 13 | 5,494 |

Scam groups by month: August 13, September 55, October 81, November 47.

Consequences:

- **The real data size is 83 brand-scam templates, not 156 pages.** One kit has 73 pages.
- A test set from the last month has about 47 scam groups. With 47 independent cases, one
  missed scam changes the recall by 2 points. Small differences between models are noise.
- All splits in this proposal use these groups. A group is never in both the training set and
  the test set.

## 5. Tokenizers on Hungarian text [M]

Input: host + path, title, description and the visible text (at most 4,000 characters), as
`evidence.py` reads them. Sample: 948 Hungarian pages (all scams and a random sample of the
other classes). Only the tokenizer files were downloaded, no model weights.

| Tokenizer (model) | Tokens, median | Tokens, p90 | Characters per token | Pages that fit in 512 tokens | Share of the text in 512 tokens | Unknown or byte tokens |
| --- | --- | --- | --- | --- | --- | --- |
| PULI-BERT-Large (WordPiece, 32k) | 794 | 1,153 | 3.79 | 42% | 73% | 0.32% |
| huBERT (WordPiece, 32k) | 800 | 1,169 | 3.74 | 43% | 72% | 0.75% |
| XLM-R (SentencePiece, 250k); also multilingual MiniLM | 899 | 1,200 | 3.65 | 41% | 71% | 0 |
| ModernBERT-HU-4k (Hungarian BPE, 50k) | 875 | 1,291 | 3.40 | 41% | 69% | 0 |
| ModernBERT-base-hungarian (BPE, 52k) | 891 | 1,311 | 3.36 | 40% | 69% | 0 |
| HPLT BERT hun (32k) | 866 | 1,333 | 3.35 | 40% | 69% | 0 |
| mmBERT (Gemma 2, 256k) | 1,249 | 1,627 | 2.75 | 38% | 63% | 0.01% |
| mmBERT-*-hun-32768 (trimmed) | 1,285 | 1,673 | 2.67 | 38% | 62% | 0.41% |
| mmBERT-*-hun-16384 (trimmed) | 1,312 | 1,717 | 2.57 | 37% | 61% | 0.46% |
| MobileBERT / PhishLang (English, uncased) | 1,322 | 1,683 | 2.53 | 38% | 62% | 0.31%, and all accents removed |
| UltraBERT (English BPE, 49k) | 1,841 | 2,354 | 1.90 | 35% | 54% | 0 |

Example: "csomagja kézbesítése sikertelen vámkezelési díj bankkártyaadatait visszatérítés
Ügyfélkapu" needs 15 word pieces with PULI-BERT, 16 with ModernBERT-HU-4k, 17 with huBERT, 22
with XLM-R, 29 to 30 with all mmBERT variants, 36 with MobileBERT and 50 with UltraBERT.
MobileBERT removes the accents (`kézbesítése` becomes `ke ##z ##bes ##ites ##e`).

Consequences:

- **The Hungarian tokenizers are the best** (3.35 to 3.79 characters per token). XLM-R is as
  good as them.
- **The English tokenizers (PhishLang, UltraBERT) are a poor fit.** They need the most tokens;
  MobileBERT also removes the accents.
- **mmBERT needs about 40% more tokens than huBERT or XLM-R for the same text.**
- **The trimmed mmBERT-hun models split the text as the original mmBERT does** (the same word
  pieces, and about 0.4% of the characters fall back to byte tokens). The trimming makes the
  model file and the memory smaller. It does not make the input shorter or the computation
  faster: the 22 transformer layers are the same.
- At 512 tokens, more than half of the pages are cut. Put the important parts first: URL, title,
  brand context and form fields, then the text. The article found that 512 tokens were as good
  as 2,048 tokens, but on mostly English pages. The ModernBERT models (mmBERT, ModernBERT-HU-4k)
  can read 1,024 to 2,048 tokens at a low cost (local attention). Test 512 and 1,024 tokens for
  them; at 1,024 tokens, 90% of the pages fit completely with ModernBERT-HU-4k.

## 6. The candidate models

All facts in this section are [V] from the Hugging Face API, the `config.json` files and the
model cards (1 December 2026), unless they have another mark. "Body" is the transformer layers:
the computation per token depends on it. "Embedding" is the vocabulary table: it costs memory,
not much computation.

| Model | Repository | Licence | Layers × width | Total parameters | Body | Context | Pretraining | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| huBERT | `SZTAKI-HLT/hubert-base-cc` | Apache-2.0 | 12 × 768 | 111M | 87M | 512 | Hungarian Common Crawl + Wikipedia | The established Hungarian baseline. Only `vocab.txt`. |
| ModernBERT-HU-4k | `magyar-nlp-szine-java/ModernBERT-HU-4k` | Apache-2.0 | 22 × 768 | 150M | 111M | 4,096 (trained) | From zero, 4.4B Hungarian tokens (web, parliament, forums) | Modest HuLU scores (overall F1 0.651). A new, small team. Config special-token ids do not match the tokenizer. |
| mmBERT-small | `jhu-clsp/mmBERT-small` | MIT | 22 × 384 | 141M | 42M | 8,192 | 1,833 languages; 32.8B Hungarian tokens | Ready INT8 ONNX: 143 MB. No Hungarian benchmark. |
| mmBERT-small-hun | `alphaedge-ai/mmBERT-small-hun-32768` (also `-16384`) | MIT | 22 × 384 | 55M (48M) | 42M | 8,192 | mmBERT-small with the vocabulary trimmed to Hungarian; no new training | Same body as mmBERT-small. No evaluation on the card. An automated publisher with about 7,000 models. Config for Transformers 5. |
| mmBERT-base | `jhu-clsp/mmBERT-base` | MIT | 22 × 768 | 308M | 110M | 8,192 | As mmBERT-small | |
| mmBERT-base-hun | `alphaedge-ai/mmBERT-base-hun-16384` (also `-32768`) | MIT | 22 × 768 | 123M (135M) | 110M | 8,192 | Trimmed, as above | As mmBERT-small-hun. |
| XLM-R base | `FacebookAI/xlm-roberta-base` | MIT | 12 × 768 | 279M | 87M | 512 | 100 languages | The benchmark of the article (99.01%). |
| PhishLang | GitHub `UTA-SPRLab/phishlang` | **No licence** | 24 × 512 (MobileBERT) | 25M | | 512 (trained at 128) | English pages, PhishPedia | Weights on GitHub, not on Hugging Face. English, uncased. |
| UltraBERT-380M | `dmis-lab/UltraBERT-380M` | Apache-2.0 | 24 × 1,024 | 430M | about 330M | 32,768 | English only | Needs custom code (`trust_remote_code`) before Transformers 5.20. |
| PULI-BERT-Large | `NYTK/PULI-BERT-Large` | **CC-BY-NC-4.0** | 24 × 1,024 | about 338M [E] | about 305M | 512 | 36.3B Hungarian words | Non-commercial. Only a pickle `.bin` file. |

Other Hungarian encoders that we found and do not propose: `GaborMadarasz/ModernBERT-base-hungarian`
and `KRLabsOrg/ModernBERT-base-hu` (cards with almost no information),
`HPLT/hplt_bert_base_2_0_hun-Latn` (custom code), `SzegedAI/huDeBERTa-*` and
`NYTK/electra-small-discriminator-hungarian` (no licence), `magyar-nlp-szine-java/hun-modernBERT-large-1k`
(the card is not consistent, and 396M parameters). A model "magyarBERT" does not exist.

**Candidates for the proof of concept.** The encoder does not have to run on the Pi (section 8,
"Where the encoder runs"). So the choice is by quality first, and the size only decides the
hardware.

| Candidate | Why | Risk |
| --- | --- | --- |
| **mmBERT-base** (the original `jhu-clsp` file) | The main quality candidate: the largest body of the family (110M), long context, 32.8B Hungarian tokens in pretraining, an official and evaluated release | Expensive tokenizer for Hungarian (40% more tokens than huBERT) |
| **XLM-R base** | The best single model of the article; efficient tokenizer for Hungarian | 512 tokens only |
| **huBERT** | Hungarian-native, efficient tokenizer, Apache-2.0, widely used | 512 tokens only; an older architecture |
| **ModernBERT-HU-4k** | Hungarian-native tokenizer, long context at a low cost, modern architecture | New and little tested; modest benchmark scores; check the special tokens before the fine-tuning |
| **mmBERT-small** | The cheap point of comparison: is the 110M body of mmBERT-base necessary? The article found the same accuracy for small and base | Expensive tokenizer |
| XLM-R large (`FacebookAI/xlm-roberta-large`, MIT, 24 × 1,024, 561M) [V] | Only if the base-size models are clearly below Sonnet: more capacity | More overfitting risk with 83 brand-scam templates; about 3 times the training cost |

**The trimmed mmBERT-hun files are not necessary when the memory is not a problem.** Their
transformer layers are the original mmBERT, and their tokenizer splits Hungarian text as the
original does (section 5). The trim only saves memory and disk. Use the original mmBERT files:
they are the official, evaluated release. The trimmed files are an option for a small device
later, after a check on one fold.

Not proposed:

- **PhishLang.** It has no licence: we cannot use or publish a model made from it. Its English
  tokenizer is the worst fit for Hungarian. Only its preprocessing (tag types as labels, form
  inputs as fields) is a useful reference.
- **UltraBERT-380M.** English only (1.90 characters per token on our pages) and custom code.
- **PULI-BERT-Large.** The non-commercial licence does not fit an Apache-2.0 project.

The two trimmed `alphaedge-ai` models have no evaluation, and their configuration is for
Transformers 5: with Transformers 4, the RoPE setting can silently fall back to a wrong value.
Use Transformers 5 for all ModernBERT models.

## 7. Public data: PhreshPhish

PhreshPhish ([dataset](https://huggingface.co/datasets/phreshphish/phreshphish),
[paper](https://arxiv.org/abs/2507.10854)) [V]:

- Licence CC BY 4.0, with the condition of the authors that it "should only be used for
  anti-phishing research". Trawler is an anti-phishing tool, but check this condition before a
  model trained on PhreshPhish is published. CC BY needs the attribution in the model card.
- Fields: `sha256`, `url`, `html`, `label` (`phish`, `benign`), `target` (brand), `date`, `lang`,
  `lang_score`.
- Size: train 498,255 rows (27.4 GB Parquet), test 168,060 rows (9.2 GB). The `html` column is
  almost all of the size.

**Hungarian rows** [M]. We counted them exactly: DuckDB read only the `lang`, `label`,
`target` and `date` columns over HTTP, not the HTML.

| | Phishing | Benign | Total |
| --- | --- | --- | --- |
| train | 146 | 43 | 189 |
| test | 105 | 25 | 130 |
| All | **251** | **68** | 319 of 666,315 rows (0.05%) |

- Dates: July 2024 to November 2025. 109 of the 319 rows are from October 2025, probably one
  campaign.
- Targets of the Hungarian phishing rows: `other` 125, Google 67, MBH 11, Facebook 6, DPD 6,
  UniCredit 3, MVM 3, Vodafone 2, and single others. There are no rows for OTP, Magyar Posta,
  Foxpost or the government services.
- The language field is from `langdetect`. A Hungarian page with an English login form can have
  `lang = en`.

Consequences:

- **PhreshPhish gives about 250 Hungarian phishing pages.** This is more than our 156 brand-scam
  pages, but they are older and they show mostly global targets. Use them as a second test set
  for "campaigns not seen in training", and as extra training data in one test arm.
- **The English and multilingual part (more than 600,000 rows) teaches general phishing
  patterns.** The handover proposes a first fine-tuning stage on international data. Test it as
  one arm: a subset of about 50,000 rows (balanced, recent, with a language mix) is sufficient
  and takes about 3 to 5 GB of download [E]. Read only the necessary row groups.
- PhreshPhish has no casino class and no "other scam" class. The international stage can teach
  only phishing vs benign; our 3-class head comes in the Hungarian stage.

## 8. Where the encoder goes in the funnel

The cascade of the handover (classifier → local model → commercial LLM → human) is the Trawler
funnel. Two ways to add the encoder. The proof of concept tests both.

**Variant A: the encoder score as an input of S3.** S3 already takes the scores of a prior model
as inputs. The encoder gives three class probabilities; the S3 trees combine them with the URL,
TLS, form and brand features. This is the "stacking" that gave the best result in the article.
S3 keeps its thresholds and its rule "a page is dropped only when the model is sure".

**Variant B: the encoder as the first LLM layer.** A new provider `encoder` in `trawler/llm/`
runs the local model. Its verdict is "sure" only above a calibrated threshold; all other pages
are "unsure" and go to Haiku (`pass_on`). This fits the layer design: the funnel does not know
where a layer runs.

Variant A is simpler and keeps one decision point. Variant B lets a runner with no API key use
the encoder as the last layer. Recommendation: build A first; B only if A shows a clear gain.

**Where the encoder runs.** As for the LLM layers, the funnel does not know where the model
runs. The encoder provider has two modes:

- *local*: the Trawler process loads the ONNX file (good for a small model on the same
  computer);
- *remote*: the provider sends the input text to a small inference server on another computer
  (a PC, a server with or without a GPU) and gets the class probabilities back.

So a base-size or large model can serve a Pi in the remote mode. The inference server is a
separate small program in the same package (`trawler encoder serve`). It listens only on the
local network, needs a token, and gets only the text that the LLM layers get now.

**The brand context comes from the pack, not from the model weights.** The input of the encoder
starts with what the matcher found: the brand, its official domains from `brands.yaml`, and the
relation of the page to them (official, lookalike, brand in title only, none). A new brand domain
then needs a pack change, not a new training. A domain mismatch alone is not proof of a scam:
the model learns this from the hard negatives (section 9).

## 9. The dataset pipeline

One command, `trawler encoder dataset`, writes the training file. It is reproducible: the same
stores and the same code give the same file.

1. **Load** the labelled pages with `dataset.load` (labels, label source, weight, groups).
2. **Build the input text** with the production code, so training and production are the same:

   ```
   url: <host><path>
   title: <title>
   description: <meta description>
   brand: <brand> | official: <domains> | relation: <official | lookalike | title only | none>
   form: <input types>, posts to: <self | other host>
   site: domain age <under 7 days | under 30 days | under 1 year | older | unknown>,
         certificate <new | old>, <free | paid> certificate, shared hosting <yes | no>,
         redirect <none | same site | other site | shortener>, legal pages <yes | no>,
         own email <yes | no>
   ---
   <visible text, cut at the token limit>
   ```

   The facts of S3 go in as words, not as numbers: a BERT model reads "under 7 days" well, but
   it does not compare numbers such as "3" and "3,000" reliably. The lines take about 60 to 80
   tokens. The proof of concept tests the input with and without the `site:` line.

   No raw HTML, no scripts, no link targets. Markdown cues (headings, bold) are an option for a
   later test: the article measured +0.45 points from them.
3. **Remove duplicates**: the same text SimHash and the same label give one row; the group keeps
   the count as a weight.
4. **Assign the groups** (section 4) and the folds by group.
5. **Write** a gzip JSONL file in `data/encoder/` (not published): uuid, group, scan month,
   label, raw category, label source, weight, input text. Parquet is not necessary at this size.
6. **Hard negatives**: real pages of the brands are in the stores only when someone scanned them.
   Add them from the brands' own domains in the urlscan.io search (`page.domain:otpbank.hu` and
   so on), with the label "legit" and source "official". Only stored scans: Trawler never opens a
   page. This also helps S3.

Unsure labels, parked pages with no text, and pages with no DOM are not in the training set. A
separate class "cannot tell" is not necessary: the funnel sends unsure pages to the next layer.

## 10. The evaluation method

**Splits.** All splits are by group (section 4).

- *Development*: 5 group folds on August to October.
- *Time test*: train on August to October, test on November (about 47 scam groups).
- *Final test*: a **human test set** of pages that the Pi collects after the model choice
  (December 2026 and later). Nobody looks at it during the development.

**The human test set.** LLM labels are not ground truth. To compare the encoder with Haiku and
Sonnet, a human labels the test pages:

- all pages that any of S3, the encoder, Haiku or Sonnet calls scam, casino or unsure;
- a random sample of 300 pages that all of them call legit, to estimate the scams that all miss.

[E] At the rate of September to November, one month gives about 50 to 80 scam groups and about
300 to 500 pages to review. Two months are better.

**Metrics.** For each model, on the same pages:

- precision, recall, F1, PR-AUC and ROC-AUC for each class (scam, brand scam, casino);
- recall at a fixed false-positive rate (1% and 0.1%);
- precision at the real scam rate of the random sample (1.7% [M]);
- calibration (reliability curve, Brier score);
- per brand, on brands not in the training set, on kits not in the training set;
- on the hard negatives;
- on the pages where S3 is wrong;
- latency p50 and p95, peak memory and file size on the Pi 4 and on a PC;
- cost for 1,000 pages.

**The decision measure** is the one S3 uses now: at **0 brand scams lost**, which share of the
pages must still go to the LLM? The encoder is useful only if it lowers this share clearly
against S3 alone (S3 now: 19.8% of the random pages [M]).

## 11. The proof of concept

Small and cheap. No large downloads before step 3.

1. **Dataset** (section 9) from the stores on the Dev Box.
2. **Baselines** on the development folds and the time test: S3 as it is now, and S3 with the
   new trust features of the article (terms and privacy links, an email on the own domain,
   cookie notice, `og:image`, header and footer links).
3. **Fine-tuning**, the same folds, 3 classes, 512 tokens: mmBERT-base, XLM-R base, huBERT,
   ModernBERT-HU-4k, mmBERT-small. Then mmBERT-base and ModernBERT-HU-4k at 1,024 tokens (they
   need more tokens for the same text, and their long context is cheap). XLM-R large only if
   all base-size models are clearly below the LLM layers.
4. **International stage**, one arm only: the best model, first on a PhreshPhish subset
   (about 50,000 rows), then on our data. Against the same model on our data only.
5. **The facts in the input** with the best encoder: text only; text with the `site:` line
   (section 9); and each of the two as an input of S3 (Variant A, section 8). Four arms, the
   same folds.
6. **The report**: the table of section 10 without the human test set, and the 251 Hungarian
   PhreshPhish phishing pages as a test of campaigns not seen in training. Then a decision:
   stop, or collect the human test set and build.

Not in the proof of concept: distillation with soft labels, continued pretraining, a generative
model, quantization. They come only if step 6 shows a gain.

## 12. Hardware and cost [E]

All numbers in this section are estimates. The proof of concept measures them.

| Item | Estimate |
| --- | --- |
| Fine-tuning, 8,000 pages, 512 tokens, 4 epochs, one model | 10 to 30 minutes on a rented GPU (about 1 USD an hour); 3 to 10 hours on the Dev Box CPU |
| The proof of concept, 5 models, 5 folds + time test + 1,024-token runs + the international arm | about 40 GPU-hours: 40 to 70 USD of rented GPU time (XLM-R large adds about 20 USD) |
| PhreshPhish subset for the international arm | 3 to 5 GB of download, deleted after the test |
| Pages for the encoder | only what S3 sends on: about 100 to 200 a day |
| Inference on a PC CPU, one page, 512 tokens, ONNX (from about 2 × body parameters × tokens, at 100 to 300 GFLOPS) | mmBERT-base, ModernBERT-HU-4k: 0.4 to 1.2 s; huBERT, XLM-R base: 0.3 to 0.9 s; XLM-R large: 1 to 3 s. Less than 10 minutes a day; a GPU is not necessary |
| Inference on a Pi 4 (local mode, INT8, at 10 to 30 GFLOPS) | mmBERT-small: 1.5 to 4 s; base-size models: 3 to 11 s. Possible, but not a requirement |
| Memory, base-size model (FP32, CPU) | about 1 to 2 GB at runtime |
| Model file | base size: 0.5 to 1.2 GB at FP32, 0.1 to 0.3 GB at INT8 |
| LLM cost now | about 4 to 7 USD a month for Hungary; this is the maximum saving |

The encoder is trained on a computer with a GPU and published in the model store, like the S3
model. The automatic training on the Pi stays for S3.

## 13. Risks and open questions

- **Too few independent scams.** 83 brand-scam templates is little for a fine-tuning. Mitigation:
  more months of collection, PhreshPhish for general patterns (section 7), the group split.
- **The labels are mostly from Haiku and Sonnet.** A student trained on them learns their
  errors, and it cannot be better than them on that data. Only the human test set can show
  "better than Sonnet".
- **The use of LLM outputs to train another model.** The training labels come from Claude.
  Check the Anthropic terms for this use before a model trained on them is published. This
  proposal makes no legal statement.
- **New dependencies.** PyTorch and Transformers for training; ONNX Runtime for inference. They
  must be an optional extra (`pip install phish-trawler[encoder]`), not a base requirement.
- **A second computer.** A base-size model on a Pi-only installation needs the remote mode and
  a computer that is always on. A runner with only a Pi can use mmBERT-small in the local mode,
  if the proof of concept shows that it is good enough.
- **Page instructions.** Page text is data. An encoder has no instruction risk, but the teacher
  LLMs do: the prompt already treats the page as data.

## 14. Recommendation

1. Now: add the trust features to S3 (section 11, step 2). Small work, no new dependencies.
2. Now: let the Pi collect; keep the human review of the brand scams.
3. When the Pi has 2 more months of data: run the proof of concept (section 11), with a rented
   GPU for about 40 to 70 USD. Candidates: mmBERT-base (main), XLM-R base, huBERT,
   ModernBERT-HU-4k, and mmBERT-small as the cheap comparison; XLM-R large only if necessary.
4. Only if the encoder lowers the LLM share clearly at 0 brand scams lost: collect the human
   test set and build Variant A.
