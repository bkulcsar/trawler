"""The interface of an LLM adapter.

An adapter sends the verify prompt (trawler.llm.prompt) to one model and gives back a Result
(trawler.llm.verdict). To add a provider, write a class with these members and set it in the
config, by its name or by its Python path (for example `llm.provider: mypackage.myllm:MyLLM`).

Batch: some providers process many requests later for a lower price (Anthropic: half price,
results in less than 24 hours). An adapter without batch sets `supports_batch = False`; then
the pipeline sends each request directly.

The quality of the labels depends on the model. The prompts are tested with Claude Haiku and
Sonnet. With another model, measure the quality with the human review before you trust it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .verdict import Result


@dataclass
class LLMRequest:
    id: str                     # your id; a batch gives the results back by this id
    system: str                 # the system prompt (the same for many requests: cacheable)
    text: str                   # the user message (trawler.llm.prompt.user_text)
    image: bytes | None = None  # an optional PNG screenshot


class LLMUnavailable(Exception):
    """The provider cannot take or give a batch now (network, rate limit, server error). Try later."""


class LLM(Protocol):
    name: str                   # the provider, for example "anthropic"
    model: str
    supports_batch: bool
    batch_price: float          # the share of the normal price that a batch request costs (1.0 if none)

    def verify(self, req: LLMRequest) -> Result:
        """One request, answered now."""
        ...

    def submit(self, reqs: list[LLMRequest]) -> str:
        """Send requests as one batch. Return the batch id."""
        ...

    def results(self, batch_id: str) -> dict[str, Result] | None:
        """The results of an ended batch by request id, or None while the batch runs. A request
        with no entry in the dict must be sent again."""
        ...
