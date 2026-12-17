"""The BERT C model at run time: ONNX Runtime and the tokenizer file (no PyTorch).

One session, loaded one time, used by one thread at a time (a lock). Each page is one forward
pass of at most 512 tokens with no padding, so the result does not depend on other pages.
"""

from __future__ import annotations

import threading
import time

import numpy as np

MAX_LENGTH = 512


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class BertModel:
    def __init__(self, onnx_path, tokenizer_path, threads: int = 2, max_length: int = MAX_LENGTH) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=max_length)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_cpu_mem_arena = False      # memory goes back after each page: a flat profile
        t0 = time.monotonic()
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.load_seconds = time.monotonic() - t0
        self.lock = threading.Lock()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def predict_one(self, text: str) -> np.ndarray:
        ids = np.array([self.encode(text)], dtype=np.int64)
        mask = np.ones_like(ids)
        with self.lock:
            logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        return softmax(logits.astype(np.float64))[0]

    def predict(self, texts: list[str]) -> np.ndarray:
        return np.array([self.predict_one(t) for t in texts]) if texts else np.zeros((0, 3))
