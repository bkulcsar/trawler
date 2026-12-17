# Trawler Hungarian hybrid model, December 2026 (`hybrid-hu-2026-12`)

Release tag: `model-hu-2026-12`. Model license: **CC BY-NC 4.0** (non-commercial use only; see
`LICENSE-CC-BY-NC-4.0.txt`). Third-party notices: `THIRD_PARTY_NOTICES.md`.

## What it does

The model classifies one web page into one of three classes: `legit`, `casino` (illegal gambling)
or `scam` (phishing, fake shops, fake fees). It is the local classifier of
[Trawler](https://github.com/bkulcsar/trawler), a self-hosted scam radar for Hungary. It is not a
general-purpose or generative model.

## Architecture

Two models give class probabilities. Trawler uses their arithmetic mean.

| Part | File | What it is |
| --- | --- | --- |
| S3-B4k, seed 1 | `s3.skops` (22.5 MB) | Character n-gram text head (hashing 3–5 char_wb n-grams, 2^20 features, TF-IDF, logistic regression) plus the page features (forms, links, certificate, brand signals), into scikit-learn histogram gradient-boosted trees. Stored with skops (no pickle). |
| BERT C, seed 3 | `bert-c-s3.onnx` (1,230.7 MB, fp32) | `jhu-clsp/mmBERT-base` (ModernBERT architecture) fine-tuned with a 3-class head. Exported to ONNX (opset 18). |
| Tokenizer | `tokenizer.json` (34.4 MB) | The mmBERT-base tokenizer (Gemma 2 vocabulary), 512 tokens, right truncation. |

Routing: `p = (p_s3 + p_bert) / 2`. If `max(p) <= 0.994080880114897`, Trawler sends the page to an
LLM. Else `argmax(p)` is the final class. The cutoff was fixed on 10% of the 1,120 BERT C
validation pages before the evaluation. Class order: `legit, casino, scam`.

`manifest.json` has the SHA-256 of each file, the class order, the cutoff, the input versions
(feature version 2, BERT input form 1) and the runtime versions. `golden.json` has 5 synthetic
pages with the expected probabilities and routes for the self-test.

## Training data

No training data is in this archive.

- **Trawler pages:** 8,093 Hungarian-targeted web pages from public urlscan.io scans, collected
  before 23 November 2026. Labels: human (131), Claude Haiku + Claude Sonnet (2,355), Claude Haiku
  only (5,607), through the Anthropic API. Unsure labels were not used. Class share in training:
  about 81% legit, 15% casino, 4% scam.
- **PhreshPhish** (CC BY 4.0): 4,396 international rows (2,198 phishing, 2,198 benign) and 75
  audited Hungarian rows (47 phishing, 28 benign).
- **S3-B4k:** all 8,093 Trawler pages; the 4,396 international PhreshPhish rows in the text head
  (class weight λ = 0.25).
- **BERT C:** stage 1 on the 4,396 international PhreshPhish rows; then fine-tuning on 4,545 Trawler
  pages plus the 75 Hungarian PhreshPhish rows; validation on 1,120 Trawler pages.

Research run 14 of the Trawler BERT research (`research/bert/README.md` in the repository) froze this
pair on 17 December 2026.

## Development results

Development data: 3,204 Trawler pages from 23 November to 7 December 2026, not used in training.
The labels are mostly LLM labels, so the numbers measure agreement with the LLM labeler.

- LLM referral share: **7.7%** of the pages.
- Scam pages with a wrong local verdict: **5 of 47**.
- The ONNX fp32 model reproduces the research checkpoint: maximum probability difference 3.9e-6,
  0 route changes on the 3,204 pages.
- Speed (Dev Box CPU, 2–4 threads): 0.7–0.9 s per page. Memory: about 1.5 GB after load, 2.2 GB
  peak. A Raspberry Pi 4 is expected to be 3–5 times slower (not measured yet).

A sealed prospective holdout (pages first scanned on or after 8 December 2026) will measure the
accuracy on new data. It is not reported here.

## Limitations

- Hungarian pages only. Other countries need their own model.
- Lookalike pages that copy a real brand closely are hard for the local model; most go to the LLM.
- Scam campaigns change. Accuracy on new campaigns can be lower than on the development data.
- The labels come mostly from an LLM. Some labels are wrong.
- Do not use the model alone to block or report a site. Trawler uses it to decide which pages an
  LLM must read, and a human can review every verdict.

## Runtime

Python 3.12 or later. The model was built and verified with numpy 2.5.5, scikit-learn 1.9.1,
skops 0.16.0, onnxruntime 1.32.0 and tokenizers 0.23.3. Use these exact versions. No PyTorch is
necessary.

## Use

Intended use: non-commercial anti-scam, anti-phishing and illegal-gambling detection and research.
