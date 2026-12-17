# Third-party notices: Trawler model `hybrid-hu-2026-12`

## The model

The model weights, the manifest and the golden test pages in this archive are licensed under the
Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC 4.0), see
`LICENSE-CC-BY-NC-4.0.txt` and https://creativecommons.org/licenses/by-nc/4.0/.

Attribution: "Trawler hybrid-hu-2026-12 model, Trawler contributors, https://github.com/bkulcsar/trawler".

The Trawler application source code is a separate work under the Apache License 2.0.

## mmBERT-base (base model of `bert-c-s3.onnx`, and `tokenizer.json`)

Source: https://huggingface.co/jhu-clsp/mmBERT-base and https://github.com/JHU-CLSP/mmBERT.
BERT C is a fine-tuned version of mmBERT-base. `tokenizer.json` is the mmBERT-base tokenizer,
saved again after the fine-tuning: the vocabulary (256,000 entries) and the merges are the same; the
file format, the truncation setting (512 tokens) and the flags of the `<mask>` token differ.
License: MIT.

```
MIT License

Copyright (c) 2026 JHU-CLSP

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Citation:

```
@misc{marone2025mmbertmodernmultilingualencoder,
  title={mmBERT: A Modern Multilingual Encoder with Annealed Language Learning},
  author={Marc Marone and Orion Weller and William Fleshman and Eugene Yang and Dawn Lawrie and Benjamin Van Durme},
  year={2025}, eprint={2509.06888}, archivePrefix={arXiv}, primaryClass={cs.CL},
  url={https://arxiv.org/abs/2509.06888}
}
```

The mmBERT tokenizer uses the Gemma 2 tokenizer vocabulary (Google). Information about Gemma:
https://ai.google.dev/gemma/terms.

## PhreshPhish (training data, not included)

Some training rows come from the PhreshPhish dataset, https://huggingface.co/datasets/phreshphish/phreshphish,
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The dataset card says
that the dataset should only be used for anti-phishing research. This archive contains no
PhreshPhish rows: only model weights that were trained with some of them. Changes: subsets were
selected, audited and de-duplicated (4,396 international rows and 75 Hungarian rows).

```
@article{dalton2025phreshphish,
  title={PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website Dataset and Benchmark},
  author={Thomas Dalton and Hemanth Gowda and Girish Rao and Sachin Pargi and Alireza Hadj Khodabakhshi and Joseph Rombs and Stephan Jou and Manish Marwah},
  year={2025}, journal={arXiv preprint}, eprint={2507.10854},
  url={https://arxiv.org/abs/2507.10854}
}
```

## urlscan.io (training data source, not included)

Most training pages come from public scans on urlscan.io (https://urlscan.io), read through its
search API under its terms of use (https://urlscan.io/terms/). This archive contains no
urlscan.io data: no page text, no URLs, no screenshots. The model is released for non-commercial
use only.

## Claude labels (Anthropic)

Most training labels were made by Claude Haiku and Claude Sonnet through the Anthropic API. The
model is a non-generative 3-class web page classifier for scam detection. It is not a
general-purpose language model and does not compete with Claude.

## Runtime libraries (not included)

numpy (BSD-3-Clause), scikit-learn (BSD-3-Clause), skops (MIT), ONNX Runtime (MIT),
Hugging Face tokenizers (Apache-2.0). Install them separately; Trawler pins the exact versions.
