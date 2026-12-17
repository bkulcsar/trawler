# Run Trawler as a service

[install.sh](install.sh) installs Trawler as a `systemd` service on Linux. It works on a
Raspberry Pi 4 or 5 with a 64-bit OS and 2 GB of memory or more (4 GB is better for the monthly
training).

```
git clone <the repository> ~/trawler
cd ~/trawler
bash deploy/install.sh
```

The script:

1. checks the system (64-bit, the clock);
2. makes `.venv` with Python 3.12 or later and installs Trawler with the classifier packages;
3. runs the tests;
4. writes `~/.config/trawler/env` for the API keys (only your user can read it) and
   `trawler.yaml` (pack `hu`, profile `learning`), but only if they do not exist;
5. installs `trawler.service`: one cycle every 15 minutes, a restart after a crash or a reboot.

Put your keys into `~/.config/trawler/env`, then start it with `sudo systemctl start trawler`.
After an update (`git pull`), run the script again: it keeps your keys, your config and your data.

## The first data

A new installation has no labels. Two ways to start:

- **With the store model** (Hungary): `trawler model pull hu-2026-11` and
  `trawler model use hu-2026-11`, then the profile `learning`.
- **From zero** (a new country): the profile `bootstrap`, and `trawler backfill` once for a quick
  first data set from random past time windows. A training needs at least 500 labels and 30 scams.

## The dashboard

`trawler web` listens only on `127.0.0.1`. From another computer, open an SSH tunnel and then
the address that `trawler web` printed:

```
ssh -L 8765:127.0.0.1:8765 user@raspberrypi
```

## Cost and load (Hungary, measured)

- About 500 pages a day from urlscan.io, inside its free plan.
- LLM: about 0.0013 USD for each labelled page with Claude Haiku and Sonnet in batch mode. With
  the classifier, only 20% to 35% of the pages that pass the filter go to the LLM.
- The classifier needs about 30 ms for each page on a PC (estimate on a Pi 4: 0.1 to 0.2 s).
  A training needs about 1.1 GB of memory: about 16 minutes on a PC, about 1 hour on a Pi 4.
