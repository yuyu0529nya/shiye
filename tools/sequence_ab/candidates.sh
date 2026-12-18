#!/usr/bin/env bash
set -euo pipefail
source env.sh
for f in collect.py active.py write210.py final100.py; do ln -s "$REPLAY/$f" .; done
for i in {1..300};do test ! -s pub/control.npz || break; sleep 2;done
test -s pub/control.npz
sleep 2
bash "$REPLAY/pool.sh"
bash "$REPLAY/follow.sh"
bash "$REPLAY/deep.sh"
