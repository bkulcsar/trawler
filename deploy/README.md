# Deploy Trawler on a Raspberry Pi

Target: Raspberry Pi 4 (8 GB), 64-bit Raspberry Pi OS, Python 3.13. One systemd service runs
the worker and the web app. The web app is on the local network (LAN), port 8765.

## What goes where

| On the Pi | What |
| --- | --- |
| `~/trawler/releases/<version>-<commit>/` | one installed release, with its own `.venv` |
| `~/trawler/current`, `~/trawler/previous` | links: the running release, the release before it |
| `~/trawler/trawler.yaml` | the config (made at the first install, then yours) |
| `~/trawler/data/` | the store `trawler.db`, logs, screenshots, backups, web settings |
| `~/trawler/data/models/hybrid-hu-2026-12/` | the classifier artifact (1.2 GB) |
| `~/.config/trawler/env` | the secrets, mode 600. Never copy it through OneDrive. |

## 1. Install from GitHub (the Pi downloads everything)

The Pi needs internet access, git and about 4 GB of free disk space. No GitHub account and no key
are necessary.

```bash
sudo apt install -y git python3-venv
git clone https://github.com/bkulcsar/trawler.git ~/trawler-src
cd ~/trawler-src
python3 deploy/build_bundle.py --out ~/bundle
bash deploy/install.sh ~/bundle
```

`build_bundle.py` makes the app bundle from the checked-out commit. `install.sh` finds no model
archive in `~/bundle`, so it downloads the model release that this app version pins
(`trawler/hybrid/releases.json`) from GitHub Releases. It checks the SHA-256 of the archive
against the value in the repository, and each model file against the manifest. If the download
stops, run the same command again: it continues from the partial file.

## 2. Or: install offline from a bundle (Dev Box, OneDrive)

On the Dev Box (commit first: the app bundle comes from `git archive HEAD`):

```powershell
.venv\Scripts\python deploy\build_bundle.py --model
```

This writes to `dist\`: `trawler-app-<version>-<commit>.tar.gz` (about 1 MB),
`trawler-model-hybrid-hu-2026-12-fp32.tar` (1.2 GB) and `SHA256SUMS`. The bundle has no keys, no
store and no research data. You can also put the model archive from the GitHub release into the
folder in place of `--model`.

Put the files into one OneDrive folder. On the Pi, copy them to a local folder, for example
`~/bundle/`. After the install, delete the bundle from OneDrive.

```bash
cd ~/bundle
tar -xzf trawler-app-*.tar.gz --wildcards '*/deploy/install.sh' --strip-components=2
bash install.sh ~/bundle
```

A model archive in the folder always wins. Set `MODEL_DOWNLOAD=0` to make sure that the script
never downloads.

## 3. What the install script does

The script:

1. checks the system: 64-bit, Python 3.12 or later, memory, disk, clock;
2. checks the SHA-256 hashes of the bundle;
3. unpacks the release and makes its `.venv` from `requirements-pi.txt`. Every package is pinned
   and has a hash, and all are binary wheels;
4. installs the model in `~/trawler/data/models/`: from the archive in the folder, or from
   GitHub Releases. A correct installed model is not downloaded again;
5. writes `~/.config/trawler/env` (empty keys) and `~/trawler/trawler.yaml`, if they do not
   exist. Then it checks the model hashes;
6. backs up the store, if one exists;
7. runs the tests and the model self-test with the new release;
8. switches `current` to the new release;
9. installs and starts `trawler.service` and a daily backup timer (03:30, 14 copies kept), then
   waits for `/readyz`. If the worker and classifier do not become ready, it switches back.

If collection was already paused, it stays paused. The installer verifies the classifier with a
separate model self-test even with `RUN_TESTS=0`, then checks `/healthz` after starting the web app.

The first start loads the model and checks its hashes. This takes about 1 to 2 minutes on a Pi 4.

## 4. Set the secrets

```bash
nano ~/.config/trawler/env
```

```
URLSCAN_API_KEY=...
ANTHROPIC_API_KEY=...
TRAWLER_WEB_PASSWORD=...     a long password: the web app needs it for LAN access
```

```bash
sudo systemctl restart trawler
```

Without `TRAWLER_WEB_PASSWORD`, the web app listens only on `127.0.0.1`. Open it from another
computer on the LAN: `http://<pi address>:8765/`. The install script shows the address.

Check the LLM limits in `trawler.yaml` before the first run: `llm.daily_budget_usd` (default 1.0)
and `llm.monthly_budget_usd` (default 15.0). You can also change them in the web app (System).

## 5. Optional: import data of the older stores

On the Pi, the older stores of the labeler (for example `~/labeler/data/labels.db`) can give
the kit memory its confirmed pages, and the store can get the earlier pages:

```bash
T=~/trawler/current/.venv/bin/trawler; C=~/trawler/trawler.yaml
$T --config $C import kit-refs <old store>.db            # only fingerprints and the class
$T --config $C import pages <old store>.db               # optional: earlier pages, decided again
```

The import opens the old stores read-only. It never imports a page from the research holdout
window (`research.holdout_start`, 2026-12-08).

## Everyday commands

```bash
journalctl -u trawler -f                                         # the log
~/trawler/current/.venv/bin/trawler --config ~/trawler/trawler.yaml status
sudo systemctl stop trawler     /    sudo systemctl start trawler
curl -s http://127.0.0.1:8765/healthz                            # web liveness (no login)
curl -s http://127.0.0.1:8765/readyz                             # worker and classifier readiness (no login)
```

`/readyz` returns HTTP 200 when the worker is live, collection is enabled, and the classifier has
loaded and passed its self-test. It returns HTTP 503 while paused, loading, or unavailable.

The web app has the same controls (System): pause, resume, run a cycle now, retry failed pages,
end the LLM credit pause, and the safe settings.

## Update

From GitHub:

```bash
cd ~/trawler-src && git pull
python3 deploy/build_bundle.py --out ~/bundle
bash deploy/install.sh ~/bundle
```

From a bundle: build a new app bundle on the Dev Box, copy it, and run
`bash ~/trawler/current/deploy/install.sh ~/bundle`.

The model is downloaded again only if the new app version pins a different model release, or if
the installed files do not match the hashes. A new model release has a new folder name, so the
earlier model stays installed for a rollback of the app. If the new app pins a new model, set
`hybrid.model` in `~/trawler/trawler.yaml` to its folder name (the install prints a note).

The old release stays in `releases/`. The store is backed up before the switch
(`data/backups/before-<release>.db`).

### The model alone

```bash
T=~/trawler/current/.venv/bin/trawler
cd ~/trawler
$T model list                          # pinned releases, installed models, the configured one
$T model download                      # the pinned release (skipped if correct)
$T model download --version model-hu-2026-12 --force   # install again
$T model rollback                      # back to the model folder that the last install replaced
```

## Rollback

```bash
bash ~/trawler/current/deploy/rollback.sh               # the code only
bash ~/trawler/current/deploy/rollback.sh --with-data   # also the store from before the update
```

## Backup and restore

The timer makes a daily copy in `~/trawler/data/backups/` (SQLite backup API: a consistent copy
while the service runs). A manual copy and a restore:

```bash
T=~/trawler/current/.venv/bin/trawler; C=~/trawler/trawler.yaml
$T --config $C backup --out ~/trawler-$(date +%F).db
sudo systemctl stop trawler && $T --config $C restore ~/trawler-2026-12-20.db && sudo systemctl start trawler
```

`restore` checks the file (`PRAGMA integrity_check`) and keeps the current store as
`trawler.db.before-restore`. For a copy outside the Pi, also save `trawler.yaml`. Do not save
the env file to OneDrive.

## Benchmark

Stop the service, so that the two do not compete for the CPU:

```bash
sudo systemctl stop trawler
~/trawler/current/.venv/bin/trawler --config ~/trawler/trawler.yaml model benchmark --pages 50
~/trawler/current/.venv/bin/trawler --config ~/trawler/trawler.yaml model benchmark --pages 50 --threads 4
sudo systemctl start trawler
```

The output (JSON) has the load time, the memory before and after the load, the latency per page
(mean, p50, p95; S3 and BERT apart), and the pages per hour. With fewer than 50 saved pages, the
benchmark adds synthetic pages of 512 tokens (the slowest case).

Reference values from the Dev Box (x86-64, 8 logical CPUs, Windows; 60 stored pages, mean 366
tokens). Expect a Pi 4 to be about 3 to 5 times slower; send the Pi values back for the record.

| Threads | Load | Memory after load | Peak (at load) | Mean | p95 | Pages per hour |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 8.5 s | 1,462 MB | 2,209 MB | 862 ms | 1,294 ms | 4,169 |
| 4 | 8.6 s | 1,463 MB | 2,210 MB | 690 ms | 1,082 ms | 5,207 |

S3 needs about 20 ms of this; the rest is BERT. The expected volume is about 300 pages a day after
the filter: well under one hour of CPU each day even at 5 s for each page.

## Resource limits of the service

`MemoryHigh=2800M`, `MemoryMax=3500M`, `Nice=10`, two ONNX Runtime threads
(`hybrid.threads`), one page at a time. `ProtectSystem=strict` and `ProtectHome=read-only`: the
service writes only in `~/trawler`.

## Remove

```bash
sudo systemctl disable --now trawler trawler-backup.timer
sudo rm /etc/systemd/system/trawler.service /etc/systemd/system/trawler-backup.*
rm -rf ~/trawler            # also the store: back it up first
```
