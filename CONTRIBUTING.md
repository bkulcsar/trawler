# Contributing to Trawler

Thank you for your help. Read [SECURITY.md](SECURITY.md) first: the safety rules apply to all
changes.

## Set up

```
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev,ml]"     # Windows: .venv\Scripts\python
.venv/bin/python -m pytest -q
```

Python 3.12 or later. The tests need no network and no API keys.

## Rules for changes

- **Tests use no network and no keys.** Use fixed data in the test.
- **Tests use no real scam sites.** Use names under `.example` (for example
  `posta-csomag.example`). A real scam host in the repository is a published scam list.
- **Never commit data.** Stores, saved pages, scam lists, review files and keys are in
  `.gitignore`. Check `git status` before each commit.
- **Keep the funnel order.** A stage removes only the pages that it is sure about. All other
  pages go to the next stage. A change that drops more pages must show, with numbers, how many
  scams it loses.
- **Write simple English** in the code comments and the documents: short sentences, active
  voice, one meaning for each word. Many users read English as a second language.

## What you can add

- **A country pack** (`packs/<country>/`): the languages, the brands and their legitimate
  domains, the lure words, the gambling authority and the licensed operators. No code.
- **A source adapter:** a new place to find candidates and their stored evidence.
- **An LLM adapter:** a new model provider.

Guides: [docs/packs.md](docs/packs.md) for a pack, [docs/extending.md](docs/extending.md) for a source or an LLM adapter.

## Pull requests

- One subject in each pull request.
- Run all tests before you send it.
- Describe what changes for the user, and give the numbers if the change affects the funnel.
