"""A replay LLM: it answers with verdicts that a real model gave earlier. No network, no cost.

Use it for development, tests and demonstrations. The verdicts come from a JSON-lines file that
`trawler import pages --replay` writes from an older store: one line for each (hostname, model)
with the verdict and the recorded token counts. The cost in the store is then the cost that the
real request had, so the cost views show realistic numbers. The provider name "replay" is
recorded with each verdict, so the web app can say that no real request was made.

A page with no recorded verdict for this model gets the error "bad replay: no recorded verdict"
(no retry): the deepest earlier verdict becomes the final label.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .base import LLMRequest
from .verdict import Result, Verdict

HOST = re.compile(r"^hostname: (\S+)$", re.MULTILINE)


class ReplayLLM:
    name = "replay"
    supports_batch = False
    batch_price = 1.0

    def __init__(self, model: str, path: str = "", api_key: str | None = None, api_key_env: str = "", **_) -> None:
        self.model = model
        self.answers: dict[tuple[str, str], dict] = {}
        p = Path(path)
        if not path or not p.is_file():
            raise ValueError(f"replay provider: the verdict file {path!r} does not exist")
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    self.answers[(r["hostname"], r["model"])] = r

    def verify(self, req: LLMRequest) -> Result:
        m = HOST.search(req.text)
        r = self.answers.get((m.group(1) if m else "", self.model))
        if r is None:
            return Result(None, error="bad replay: no recorded verdict")
        res = Result(None, error=r.get("error") or "", input_tokens=int(r.get("input_tokens") or 0),
                     output_tokens=int(r.get("output_tokens") or 0), seconds=float(r.get("seconds") or 0.0))
        if r.get("verdict"):
            res.verdict = Verdict.model_validate(r["verdict"])
        elif not res.error:
            res.error = "bad replay: no verdict"
        return res

    def submit(self, reqs: list[LLMRequest]) -> str:  # pragma: no cover - no batch
        raise NotImplementedError

    def results(self, batch_id: str):  # pragma: no cover - no batch
        raise NotImplementedError
