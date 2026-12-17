#!/usr/bin/env bash
# Install Trawler as a systemd service on Linux (also a Raspberry Pi 4 or 5 with a 64-bit OS).
#
#   git clone <the repository> ~/trawler && cd ~/trawler && bash deploy/install.sh
#
# Steps: check the system, make .venv, install Trawler, run the tests, make the key file and
# trawler.yaml (only if they do not exist), install and start the service trawler.service.
# The script asks for sudo only for the service step. Run it again after an update.
#
# Settings (environment variables):
#   PACK=hu              the pack for a new trawler.yaml
#   PROFILE=learning     the profile for a new trawler.yaml
#   RUN_TESTS=1          0 to skip the tests
#   START=1              0 to install the service without a start
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACK="${PACK:-hu}"
PROFILE="${PROFILE:-learning}"
RUN_TESTS="${RUN_TESTS:-1}"
START="${START:-1}"
ENV_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/trawler"
ENV_FILE="$ENV_DIR/env"
cd "$APP_DIR"

echo "== 1. Check the system"
if [[ "$(uname -m)" == "armv7l" ]] || { command -v dpkg >/dev/null && [[ "$(dpkg --print-architecture)" == "armhf" ]]; }; then
    echo "This is a 32-bit ARM system. Use a 64-bit OS: some packages have no 32-bit ARM wheels." >&2
    exit 1
fi
if ! timedatectl show -p NTPSynchronized --value 2>/dev/null | grep -q yes; then
    echo "WARNING: the clock is not synchronized (NTP). The search windows use the clock." >&2
fi

echo "== 2. Make .venv (Python 3.12 or later) and install Trawler"
if [[ ! -x .venv/bin/python ]]; then
    if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
        python3 -m venv .venv || { echo "Install python3-venv: sudo apt install python3-venv" >&2; exit 1; }
    elif command -v uv >/dev/null; then
        uv venv --python 3.12 .venv
    else
        echo "Python 3.12 or later is necessary. Install uv (https://docs.astral.sh/uv/) and run this script again." >&2
        exit 1
    fi
fi
if command -v uv >/dev/null; then
    uv pip install --python .venv/bin/python -e '.[dev,ml]'
else
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -e '.[dev,ml]'
fi

if [[ "$RUN_TESTS" == "1" ]]; then
    echo "== 3. Run the tests"
    .venv/bin/python -m pytest -q
fi

echo "== 4. The key file and the config"
mkdir -p "$ENV_DIR"
chmod 700 "$ENV_DIR"
if [[ ! -f "$ENV_FILE" ]]; then
    umask 077
    cat > "$ENV_FILE" <<'EOF'
# The API keys of Trawler. Only your user can read this file.
URLSCAN_API_KEY=
ANTHROPIC_API_KEY=
EOF
    echo "Written $ENV_FILE: put your API keys into it."
fi
chmod 600 "$ENV_FILE"
if [[ ! -f trawler.yaml ]]; then
    .venv/bin/trawler init --pack "$PACK" --profile "$PROFILE"
fi
.venv/bin/trawler pack check "$(.venv/bin/python -c 'import yaml; print(yaml.safe_load(open("trawler.yaml"))["pack"])')" || true

echo "== 5. Install the service"
unit="$(mktemp)"
cat > "$unit" <<EOF
[Unit]
Description=Trawler, a localized phishing and scam radar
Wants=network-online.target time-sync.target
After=network-online.target time-sync.target

[Service]
Type=simple
User=$(id -un)
WorkingDirectory=${APP_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${APP_DIR}/.venv/bin/trawler run
Restart=always
RestartSec=60
Nice=10
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ReadWritePaths=${APP_DIR}

[Install]
WantedBy=multi-user.target
EOF
sudo install -m 644 "$unit" /etc/systemd/system/trawler.service
rm -f "$unit"
sudo systemctl daemon-reload
sudo systemctl enable trawler.service

if [[ "$START" == "1" ]]; then
    if grep -qE '^(URLSCAN_API_KEY|ANTHROPIC_API_KEY)=$' "$ENV_FILE"; then
        echo "The service is installed but NOT started: put the API keys into $ENV_FILE first, then:"
        echo "  sudo systemctl start trawler"
    else
        sudo systemctl restart trawler.service
        systemctl --no-pager status trawler.service | head -n 5
    fi
fi

cat <<EOF

Useful commands:
  journalctl -u trawler -f                        the log of the service
  ${APP_DIR}/.venv/bin/trawler status             the store
  ${APP_DIR}/.venv/bin/trawler web                the dashboard (open it through an SSH tunnel:
                                                  ssh -L 8765:127.0.0.1:8765 $(id -un)@<this computer>)
  sudo systemctl stop trawler                     stop it (it starts again at boot)
  sudo systemctl disable --now trawler            stop it for good
EOF
