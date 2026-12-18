#!/usr/bin/env bash
set -euo pipefail
source env.sh
ln -s "$JOINT/stream.py" chronological.py
mkdir pub
cd pub
"$py" -u ../profiles.py
gpu 1 "$TP/ssl_snapshot.py" a & a=$!
gpu 4 "$TP/ssl_snapshot.py" b & b=$!
wait "$a"
wait "$b"
sleep 4
gpu 1 "$TP/popular.py"
"$py" "$TP/control.py"
sleep 4
gpu 1 "$TP/shared_route.py"
sleep 4
gpu 1 "$TP/forward_window.py" route
test -s late-logged.npy
