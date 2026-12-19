# Application and model releases

One repository has three independent release series. The source code is in git. The model and data files
are too large for git, so they are GitHub Release assets.

| Series | Tag | Example | Content |
| --- | --- | --- | --- |
| Application | `v<major>.<minor>.<patch>` | `v0.2.0` | the source code (git); optional app bundle |
| Model | `model-<country>-<yyyy>-<mm>` | `model-hu-2026-12` | one model archive and its `.sha256` file |
| Data | `data-<country>-<yyyy>-<mm>` | `data-hu-2026-12` | research and training data archives (`research/DATA.md`) |

- A model tag never starts with `v`, so tools that look for application versions do not see it.
- Create model and data releases with "Set as the latest release" off (`gh release create ...
  --latest=false`), and application releases with it on. While no application release exists,
  GitHub shows the newest release as "latest" (now `data-hu-2026-12`); the first `v*` release
  with "latest" on takes that place.
- Trawler never asks GitHub for "the latest model". Each application version pins its model
  releases in [`trawler/hybrid/releases.json`](../trawler/hybrid/releases.json).

## The pin: `trawler/hybrid/releases.json`

For each model release: the model folder name, the asset name and URL, the size, the SHA-256 of
the archive and the SHA-256 of `manifest.json` inside it. `default` names the release that
`trawler model download` installs without `--version`. The default config (`hybrid.model`) names
the folder of the default release; a test checks this.

The download is trusted because the hash comes from the repository, not from the release page. A
changed asset on GitHub fails the check and is not installed.

## The model folder name

The folder name is the model identity: `hybrid-<country>-<yyyy>-<mm>`. Never publish different
files under a name that exists. A retrained or fixed model gets a new tag and a new folder name
(for example `model-hu-2027-03` and `hybrid-hu-2027-03`). Old and new folders can be installed
side by side; the config chooses one.

## Publish a new model release

1. Make the artifact folder with `research/bert/package_hybrid.py` (or its successor), and verify
   it (`verify_app.py`, `trawler model check`, `trawler model self-test`).
2. Build the archive with the model card, the license and the notices of `deploy/model/` (update
   them first):

   ```
   python deploy/build_bundle.py --model --no-app --model-dir data/models/<name> --out dist/<tag>
   ```

3. Add the release to `releases.json` (size, `sha256`, `manifest_sha256`, URL). Change `default`
   and `hybrid.model` in `trawler/config.py` only if this application version moves to the new
   model. Run the tests, commit and push.
4. Create the release and upload the two files:

   ```
   gh release create <tag> dist/<tag>/<asset> dist/<tag>/<asset>.sha256 \
       --title "..." --notes-file <notes> --latest=false --target <commit>
   ```

5. Check the public download in a clean folder: `trawler model download --version <tag>
   --models-dir <empty folder>`, then `model check` and `model self-test` with that folder.

A model release can also need a new application version: a new feature version or input form,
another class order, or another runtime version. The manifest records these, and the loader
refuses a model that does not match the code.

## A new country

A new country has a country pack (code, `docs/packs.md`) and its own model series
(`model-<country>-<yyyy>-<mm>`). The release list can hold the releases of many countries; the
config of each installation names its model.

## Application releases

Increase `__version__` in `trawler/__init__.py` and `pyproject.toml`, commit, and tag the commit
`v<version>`. An optional GitHub release can carry the app bundle of `deploy/build_bundle.py`
(without `--model`). The Pi can also install straight from a git checkout (`deploy/README.md`).
