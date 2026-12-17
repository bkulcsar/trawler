# Extend Trawler: sources and LLM providers

A source and an LLM provider are each one Python class. Trawler has no plugin system: you name
the class in `trawler.yaml` by its Python path, and the module must be importable (installed,
or on `PYTHONPATH`).

```yaml
source:
  type: mypackage.mysource:MySource       # built-in: urlscan
  options: {region: eu}                   # more arguments of the constructor

llm:
  layers:
    - name: mine
      provider: mypackage.myllm:MyLLM     # built-in: anthropic, openai-compatible
      model: my-model
      options: {endpoint: "https://llm.example/v1"}
```

## A source adapter

A source finds the candidate pages of a country and gives the **stored** evidence of each scan.
The interface is in [trawler/sources/base.py](../trawler/sources/base.py), the data types in
[trawler/snapshot.py](../trawler/snapshot.py), and the urlscan.io adapter is the example:
[trawler/sources/urlscan.py](../trawler/sources/urlscan.py).

```python
from trawler.snapshot import Candidate, Snapshot
from trawler.sources.base import Discovery


class MySource:
    name = "mysource"

    def __init__(self, key: str | None, region: str = "eu") -> None:
        self.key, self.region = key, region          # the key comes from source.api_key_env

    def discover(self, pack, since: str, until: str, budget: int) -> Discovery:
        """The pages of the pack scanned between since and until (ISO 8601 UTC).
        Use pack.languages, pack.title_phrases, pack.watchlist. Stop at `budget` API calls."""
        d = Discovery()
        # ... search, then for each result:
        d.candidates.append(Candidate(source=self.name, ref="scan-id", hostname="a.example",
                                      title="...", language="hu", seen_at="2026-11-01T10:00:00Z"))
        d.searches += 1
        return d

    def similar(self, title: str, since: str, until: str, budget: int) -> Discovery:
        return Discovery()                           # if the source cannot search titles

    def snapshot(self, c: Candidate) -> Snapshot | None:
        """The stored evidence of the scan c.ref: the saved HTML and the scan facts."""
        return Snapshot(ref=c.ref, html="<html>...</html>", domain=c.hostname)

    def screenshot(self, c: Candidate) -> bytes | None:
        return None                                  # a PNG, if the source has one
```

**Rules:**

1. **Never open a candidate page.** Give only what the source already stored. Trawler must not
   send any request to a scam site.
2. **Leave out every verdict** of the source and of other people (malicious flags, tags, votes,
   blocklist results). They change after the scan, and the classifier must not learn them.
3. **Fill the Snapshot as far as the source can.** Unknown values stay empty or `None`; the
   classifier handles missing values. The more fields you fill (loaded files, requests, domain
   and certificate age), the better the free stages work.
4. **Respect the limits** of the service: stop at `budget` searches, and return
   `complete=False` with a `note` when a rate limit stops the search.
5. No submissions: a source must not ask the service to scan new pages.

## An LLM adapter

An LLM adapter sends the verify prompt to one model and returns a `Result`. The interface is in
[trawler/llm/base.py](../trawler/llm/base.py); the examples are
[anthropic_llm.py](../trawler/llm/anthropic_llm.py) (direct and batch) and
[openai_compat.py](../trawler/llm/openai_compat.py) (direct, plain HTTP).

```python
from trawler.llm.base import LLMRequest, LLMUnavailable
from trawler.llm.verdict import SCHEMA, Result, parse_verdict


class MyLLM:
    name = "myllm"
    supports_batch = False
    batch_price = 1.0

    def __init__(self, model: str, api_key: str | None = None, endpoint: str = "", **_ignored) -> None:
        self.model, self.key, self.endpoint = model, api_key, endpoint

    def verify(self, req: LLMRequest) -> Result:
        # Send req.system as the system prompt and req.text as the user message. Ask for JSON
        # that matches SCHEMA (structured output if the provider has it).
        answer_text, tokens_in, tokens_out = "...", 0, 0
        res = Result(None, input_tokens=tokens_in, output_tokens=tokens_out)
        return parse_verdict(answer_text, res)       # fills res.verdict, or res.error

    def submit(self, reqs: list[LLMRequest]) -> str:
        raise NotImplementedError

    def results(self, batch_id: str) -> dict[str, Result] | None:
        raise NotImplementedError
```

**Rules:**

1. **Errors go into `Result.error`, not into an exception.** Use `"refusal"` and `"max_tokens"`
   for those cases; any other text means "try again later". A batch adapter raises
   `LLMUnavailable` when it cannot send or read a batch now.
2. **Keys only from the arguments** (Trawler reads them from the environment variable of the
   layer). Never send a key over plain `http` to another computer.
3. **Prices:** add the model to `trawler.llm.verdict.PRICES` (or take `prices` from the options,
   as the OpenAI-compatible adapter does), so that the daily budget works.
4. **Measure the quality** of a new model with the human review before you trust its labels.

## Test without network

Both interfaces are small, so a test can use a fake. See
[tests/test_pipeline.py](../tests/test_pipeline.py) (a fake source and a fake LLM) and
[tests/test_llm_layers.py](../tests/test_llm_layers.py) (3 layers, direct and batch).
