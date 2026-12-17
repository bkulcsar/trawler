#!/usr/bin/env bash
# Install or update Trawler on a Raspberry Pi (64-bit Raspberry Pi OS, Python 3.12 or later).
#
#   bash install.sh <folder>      the folder with trawler-app-*.tar.gz (and trawler-model-*.tar, SHA256SUMS)
#
# The model: a trawler-model-*.tar in the folder is installed from there (offline). Without one,
# the script downloads the model release that the app pins (trawler/hybrid/releases.json) from
# GitHub Releases and checks its SHA-256. An installed model that is correct is not downloaded again.
#
# The same command installs the first time and updates later. It keeps the config, the keys, the
# store and the models. Layout (TRAWLER_HOME, default ~/trawler):
#
#   releases/<version>-<commit>/   one folder for each installed release, each with its own .venv
#   current -> releases/...        the release that runs; previous: the release before (rollback)
#   data/                          the store, screenshots, logs, backups, web settings
#   data/models/<name>/            the classifier artifact (from trawler-model-*.tar)
#   trawler.yaml                   the config (made one time; then yours)
#   ~/.config/trawler/env          the secrets (mode 600): API keys and the web password
#
# Steps: check the system and the bundle hashes; unpack the release; make its .venv from the
# pinned, hashed requirements; install the model; back up the store; run the tests and the model
# self-test with the new release; switch `current`; restart the service; wait for /readyz.
# Paused deployments use the model self-test and /healthz. Failed checks trigger rollback.
#
# Settings (environment variables): RUN_TESTS=1, START=1, BACKUP_TIMER=1, TRAWLER_HOME=~/trawler,
# MODEL_DOWNLOAD=1 (0: never download; then the model must be in the folder or installed already)
set -euo pipefail

SRC="${1:-}"
[[ -n "$SRC" && -d "$SRC" ]] || { echo "usage: bash install.sh <folder with the bundle files>" >&2; exit 2; }
SRC="$(cd "$SRC" && pwd)"
HOME_DIR="${TRAWLER_HOME:-$HOME/trawler}"
RUN_TESTS="${RUN_TESTS:-1}"
START="${START:-1}"
BACKUP_TIMER="${BACKUP_TIMER:-1}"
MODEL_DOWNLOAD="${MODEL_DOWNLOAD:-1}"
ENV_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/trawler"
ENV_FILE="$ENV_DIR/env"
CONFIG="$HOME_DIR/trawler.yaml"
DATA="$HOME_DIR/data"

say() { printf '\n== %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

say "1. Check the system"
[[ "$(uname -m)" == "aarch64" || "$(uname -m)" == "x86_64" ]] || die "use a 64-bit OS (this is $(uname -m))"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' || die "Python 3.12 or later is necessary"
PYV="$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
[[ "$PYV" == "3.13" ]] || echo "WARNING: requirements-pi.txt is for Python 3.13 (this is $PYV): pip may not find the pinned wheels"
"$PY" -c 'import venv' 2>/dev/null || die "install python3-venv: sudo apt install python3-venv"
mem_mb=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
(( mem_mb >= 3500 )) || echo "WARNING: ${mem_mb} MB of memory; the classifier needs about 2 GB (8 GB Pi recommended)"
mkdir -p "$HOME_DIR/releases" "$DATA/models" "$DATA/backups"
free_mb=$(df -Pm "$HOME_DIR" | awk 'NR==2 {print $4}')
(( free_mb >= 3000 )) || die "only ${free_mb} MB free on the disk; at least 3 GB is necessary"
timedatectl show -p NTPSynchronized --value 2>/dev/null | grep -q yes || echo "WARNING: the clock is not synchronized (NTP)"

say "2. Check the bundle"
cd "$SRC"
APP_TAR="$(ls -t trawler-app-*.tar.gz 2>/dev/null | head -n1 || true)"
MODEL_TAR="$(ls -t trawler-model-*.tar 2>/dev/null | head -n1 || true)"
[[ -n "$APP_TAR" ]] || die "no trawler-app-*.tar.gz in $SRC"
if [[ -f SHA256SUMS ]]; then
    for f in "$APP_TAR" ${MODEL_TAR:+"$MODEL_TAR"}; do
        grep -F "  $f" SHA256SUMS | sha256sum -c - || die "$f: the SHA-256 hash is not correct (a broken copy?)"
    done
else
    echo "WARNING: no SHA256SUMS: the bundle files are not checked"
fi
NAME="$(basename "$APP_TAR" .tar.gz)"
REL="$HOME_DIR/releases/${NAME#trawler-app-}"

say "3. Unpack the release $NAME"
if [[ -d "$REL/.venv" && -f "$REL/.installed" ]]; then
    echo "this release is installed already: $REL"
else
    rm -rf "$REL"
    mkdir -p "$REL"
    tar -xzf "$APP_TAR" -C "$REL" --strip-components=1
    "$PY" -m venv "$REL/.venv"
    "$REL/.venv/bin/python" -m pip install --quiet --upgrade pip
    "$REL/.venv/bin/python" -m pip install --quiet --require-hashes --only-binary=:all: -r "$REL/requirements-pi.txt"
    # The release folder itself is on the path of its .venv (no build step), and a small launcher.
    site="$("$REL/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    echo "$REL" > "$site/trawler-release.pth"
    printf '#!/bin/sh\nexec "%s/.venv/bin/python" -m trawler "$@"\n' "$REL" > "$REL/.venv/bin/trawler"
    chmod 755 "$REL/.venv/bin/trawler"
    "$REL/.venv/bin/trawler" --version
    touch "$REL/.installed"
fi
TRAWLER="$REL/.venv/bin/trawler"

say "4. The model"
if [[ -n "$MODEL_TAR" ]]; then
    mname="$(tar -tf "$MODEL_TAR" | head -n1 | cut -d/ -f1)"
    if [[ -d "$DATA/models/$mname" ]] && cmp -s <(tar -xOf "$MODEL_TAR" "$mname/manifest.json") "$DATA/models/$mname/manifest.json"; then
        echo "model $mname: installed already"
    else
        tmp="$DATA/models/.new-$mname"
        rm -rf "$tmp" && mkdir -p "$tmp"
        tar -xf "$MODEL_TAR" -C "$tmp"
        rm -rf "$DATA/models/$mname.old"
        [[ -d "$DATA/models/$mname" ]] && mv "$DATA/models/$mname" "$DATA/models/$mname.old"
        mv "$tmp/$mname" "$DATA/models/$mname"
        rm -rf "$tmp"
        echo "model $mname: installed in $DATA/models/$mname"
    fi
elif [[ "$MODEL_DOWNLOAD" == "1" ]]; then
    # The pinned model release of this app from GitHub Releases (no account, no key). It is skipped
    # if the installed model is correct; the working model stays until the new one passes the checks.
    (cd "$HOME_DIR" && "$TRAWLER" model download --models-dir "$DATA/models") \
        || die "the model download failed (run the install again to continue the download)"
else
    echo "no model archive in $SRC and MODEL_DOWNLOAD=0: the installed model is used"
fi

say "5. The config and the secrets"
mkdir -p "$ENV_DIR" && chmod 700 "$ENV_DIR"
if [[ ! -f "$ENV_FILE" ]]; then
    ( umask 077; cat > "$ENV_FILE" <<'EOF'
# Trawler secrets. Only your user can read this file. Never copy it through OneDrive.
URLSCAN_API_KEY=
ANTHROPIC_API_KEY=
# The password of the web app. Without it, the web app listens only on 127.0.0.1.
TRAWLER_WEB_PASSWORD=
EOF
    )
    echo "written $ENV_FILE: put the keys and a web password into it"
fi
chmod 600 "$ENV_FILE"
if [[ ! -f "$CONFIG" ]]; then
    (cd "$HOME_DIR" && "$TRAWLER" --config "$CONFIG" init --data-dir "$DATA" --models-dir models)
fi
(cd "$HOME_DIR" && "$TRAWLER" --config "$CONFIG" model check) || die "the model is not usable (see above)"

say "6. Back up the store"
if [[ -f "$DATA/trawler.db" ]]; then
    (cd "$HOME_DIR" && "$TRAWLER" --config "$CONFIG" backup --out "$DATA/backups/before-${NAME#trawler-app-}.db")
fi

probe=readyz
if [[ "$START" == "1" ]]; then
    probe_config=$(cd "$HOME_DIR" && "$REL/.venv/bin/python" - "$CONFIG" <<'PY'
import sys
from trawler import config, paths, settings

cfg = config.load(sys.argv[1])
paths.set_data(cfg.data_dir)
print(cfg.web.port, int(settings.paused()))
PY
    )
    read -r PORT paused <<< "$probe_config"
    [[ "$paused" == "1" ]] && probe=healthz
fi
if [[ "$RUN_TESTS" == "1" || "$probe" == "healthz" ]]; then
    say "7. Verify the new release"
fi
if [[ "$RUN_TESTS" == "1" ]]; then
    (cd "$REL" && .venv/bin/python -m pytest -q -p no:cacheprovider)
fi
if [[ "$RUN_TESTS" == "1" || "$probe" == "healthz" ]]; then
    (cd "$HOME_DIR" && "$TRAWLER" --config "$CONFIG" model self-test)
fi

say "8. Switch to the new release"
OLD=""
[[ -L "$HOME_DIR/current" ]] && OLD="$(readlink -f "$HOME_DIR/current")"
if [[ -n "$OLD" && "$OLD" != "$REL" ]]; then ln -sfn "$OLD" "$HOME_DIR/previous"; fi
ln -sfn "$REL" "$HOME_DIR/current.new" && mv -Tf "$HOME_DIR/current.new" "$HOME_DIR/current"

say "9. The service"
unit="$(mktemp)"
cat > "$unit" <<EOF
[Unit]
Description=Trawler: scam, phishing and illegal gambling radar
Wants=network-online.target time-sync.target
After=network-online.target time-sync.target

[Service]
Type=simple
User=$(id -un)
WorkingDirectory=$HOME_DIR
EnvironmentFile=$ENV_FILE
Environment=PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=2
ExecStart=$HOME_DIR/current/.venv/bin/trawler --config $CONFIG serve
Restart=on-failure
RestartSec=30
TimeoutStopSec=60
Nice=10
MemoryHigh=2800M
MemoryMax=3500M
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths=$HOME_DIR

[Install]
WantedBy=multi-user.target
EOF
sudo install -m 644 "$unit" /etc/systemd/system/trawler.service
if [[ "$BACKUP_TIMER" == "1" ]]; then
    cat > "$unit" <<EOF
[Unit]
Description=Trawler: daily backup of the store

[Service]
Type=oneshot
User=$(id -un)
WorkingDirectory=$HOME_DIR
Nice=15
ExecStart=$HOME_DIR/current/.venv/bin/trawler --config $CONFIG backup --keep 14
EOF
    sudo install -m 644 "$unit" /etc/systemd/system/trawler-backup.service
    cat > "$unit" <<'EOF'
[Unit]
Description=Trawler: daily backup of the store

[Timer]
OnCalendar=*-*-* 03:30:00
RandomizedDelaySec=15m
Persistent=true

[Install]
WantedBy=timers.target
EOF
    sudo install -m 644 "$unit" /etc/systemd/system/trawler-backup.timer
fi
rm -f "$unit"
sudo systemctl daemon-reload
sudo systemctl enable trawler.service >/dev/null
[[ "$BACKUP_TIMER" == "1" ]] && sudo systemctl enable --now trawler-backup.timer >/dev/null

if [[ "$START" != "1" ]]; then
    echo "installed; not started (START=0). Start: sudo systemctl start trawler"
    exit 0
fi
sudo systemctl restart trawler.service
if [[ "$probe" == "healthz" ]]; then
    echo "collection is paused; the model passed its separate self-test"
fi
echo -n "waiting for /$probe "
ok=0
for _ in $(seq 1 60); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/$probe" >/dev/null 2>&1; then ok=1; break; fi
    echo -n "."; sleep 3
done
echo
if [[ "$ok" != "1" ]]; then
    echo "the new release did not pass /$probe. The log:" >&2
    journalctl -u trawler -n 30 --no-pager >&2 || true
    if [[ -n "$OLD" && "$OLD" != "$REL" ]]; then
        echo "switching back to $OLD" >&2
        ln -sfn "$OLD" "$HOME_DIR/current.new" && mv -Tf "$HOME_DIR/current.new" "$HOME_DIR/current"
        sudo systemctl restart trawler.service
    fi
    exit 1
fi
grep -qE '^TRAWLER_WEB_PASSWORD=.+' "$ENV_FILE" && where="http://$(hostname -I | awk '{print $1}'):$PORT/" \
    || where="http://127.0.0.1:$PORT/ only (set TRAWLER_WEB_PASSWORD in $ENV_FILE for LAN access)"
cat <<EOF

Trawler ${NAME#trawler-app-} runs. Web app: $where
  journalctl -u trawler -f                      the log
  $HOME_DIR/current/.venv/bin/trawler --config $CONFIG status
  bash $HOME_DIR/current/deploy/rollback.sh     back to the previous release
  sudo systemctl stop trawler                   stop (it starts again at boot)
EOF
