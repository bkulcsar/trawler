#!/usr/bin/env bash
# Codex Cloud environment setup for Trawler (also usable on any Linux development machine).
#
# Installs the application with its development dependencies into .venv, downloads the pinned
# model release from GitHub Releases (public: no GitHub account, no API keys), checks its SHA-256
# and the manifest hashes, and runs the model self-test. The model goes to data/models/ in the
# repository (git ignores it), so a cached container keeps it. A second run downloads nothing if
# the installed model is correct.
#
# Codex Cloud: Settings > Environments > your environment:
#   Setup script:        bash deploy/codex-setup.sh
#   Maintenance script:  bash deploy/codex-setup.sh
#   Python version:      3.13 (3.12 also works)
#
# Settings (environment variables): PYTHON (default python3), SELF_TEST=1 (0: skip the self-test),
# FETCH_DATA=1 (0: skip the research and training data, about 640 MB; research/DATA.md).
set -euo pipefail

cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
ROOT="$(pwd)"
PY="${PYTHON:-python3}"
SELF_TEST="${SELF_TEST:-1}"
FETCH_DATA="${FETCH_DATA:-1}"

say() { printf '\n== %s\n' "$*"; }

say "Python"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' \
    || { echo "ERROR: Trawler needs Python 3.12 or later ($("$PY" --version))" >&2; exit 1; }
"$PY" --version

say "Application and development dependencies"
[[ -x .venv/bin/python ]] || "$PY" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e ".[dev]" pyflakes
.venv/bin/trawler --version

say "Model (pinned release, SHA-256 checked)"
.venv/bin/trawler model download --models-dir data/models
.venv/bin/trawler model check --models-dir data/models

if [[ "$SELF_TEST" == "1" ]]; then
    say "Model self-test (golden pages)"
    .venv/bin/trawler model self-test --models-dir data/models --threads 2
fi

if [[ "$FETCH_DATA" == "1" ]]; then
    say "Research and training data (release data-hu-2026-12, SHA-256 checked)"
    .venv/bin/python research/data_release.py fetch
fi

# The agent runs in another shell: activate the venv there too (one line, added one time).
line="source \"$ROOT/.venv/bin/activate\""
grep -qxF "$line" ~/.bashrc 2>/dev/null || echo "$line" >> ~/.bashrc

say "Ready: tests with 'python -m pytest -q' (no network, no keys needed)"
