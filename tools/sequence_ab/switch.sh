#!/usr/bin/env bash
# Single-host switch for the existing shiye-web systemd runtime unit.
# Run from the release root after HTTP acceptance on the isolated listener.
set -euo pipefail
root=$(pwd -P)
source env.sh
target=/run/systemd/system/shiye-web.service.d/75-shiye-sequence.conf
unit=shiye-web.service
health() {
    for i in {1..60}; do
        if curl --max-time 2 --noproxy '*' -sf http://127.0.0.1:18080/api/health | grep -q '"ok":true'; then
            return 0
        fi
        sleep 1
    done
    journalctl -u "$unit" -n 8 --no-pager
    return 1
}
rollback() {
    cmp -s "$root/web/sequence.conf" "$target" || return 1
    rm -- "$target"
    systemctl daemon-reload
    systemctl restart "$unit"
    health
}
if [[ ${1:-} == rollback ]]; then
    rollback
    exit
fi
[[ ${1:-} == promote && -s qa/accepted.sha256 && -s web/sequence.conf && ! -e "$target" ]]
[[ $(systemctl show -p MainPID --value "$unit") == "${EXPECTED_PID:?Current shiye-web process}" ]]
grep -Fq "ExecStart=/bin/bash $root/web/start.sh 18080 " web/sequence.conf
sha256sum --check qa/accepted.sha256
health
# A hard link installs without overwriting an existing drop-in.
tmp=$(mktemp "${target}.XXXXXX")
install -m 644 web/sequence.conf "$tmp"
ln "$tmp" "$target"
rm "$tmp"
trap 'trap - ERR HUP INT TERM; echo "Reverting sequence release" >&2; rollback; exit 1' ERR HUP INT TERM
systemctl daemon-reload
systemctl restart "$unit"
health
PYTHONPATH="$root/web/code/src:$PYTHONPATH" "$py" check_http.py 18080 release.npz "$COLD_USER"
systemctl is-active "$unit"
trap - ERR HUP INT TERM
