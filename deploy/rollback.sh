#!/usr/bin/env bash
# Switch Trawler back to the previous release (the release before the last install.sh).
#
#   bash rollback.sh               the code only: the store stays as it is
#   bash rollback.sh --with-data   also the store of the backup made before the last update
#
# A newer release can change the store (new columns). The older release reads such a store in most
# cases; if it does not, use --with-data (the changes after the update are then lost).
set -euo pipefail
HOME_DIR="${TRAWLER_HOME:-$HOME/trawler}"
CONFIG="$HOME_DIR/trawler.yaml"
[[ -L "$HOME_DIR/previous" ]] || { echo "no previous release in $HOME_DIR" >&2; exit 1; }
PREV="$(readlink -f "$HOME_DIR/previous")"
CUR="$(readlink -f "$HOME_DIR/current")"
echo "current:  $CUR"
echo "previous: $PREV"
sudo systemctl stop trawler.service
if [[ "${1:-}" == "--with-data" ]]; then
    backup="$HOME_DIR/data/backups/before-$(basename "$CUR").db"
    [[ -f "$backup" ]] || { echo "no backup $backup" >&2; sudo systemctl start trawler.service; exit 1; }
    "$PREV/.venv/bin/trawler" --config "$CONFIG" restore "$backup"
fi
ln -sfn "$PREV" "$HOME_DIR/current.new" && mv -Tf "$HOME_DIR/current.new" "$HOME_DIR/current"
ln -sfn "$CUR" "$HOME_DIR/previous"
sudo systemctl start trawler.service
echo "switched to $PREV (run this script again to switch back)"
