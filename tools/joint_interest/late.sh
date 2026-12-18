#!/usr/bin/env bash
set -euo pipefail
mkdir late
cd late
for f in ../{scripts,teacher.sh,control.sh,env.sh,assets,diverse.so,stream.so,*.pt,*.lgb,frozen.json,text.npy,cover.npy,pop.npy,key-?.npy,scale.npz}; do
    ln -s "$f" .
done
for f in "$REPLAY"/public{.npz,-exact.npz,-cold.npz,-past.npy,-query.npz,-seq-mask.npy,-seq-content.npy,-seq-stream.npy}; do
    ln -s "$f" .
done
export WORK="$PWD" PYTHONPATH="$PWD:$PYTHONPATH"
"$py" -u scripts/late.py public
"$py" -u scripts/late.py public-control
bash teacher.sh public 1 &
pid=$!
bash control.sh public 4
wait "$pid"
"$py" -u scripts/fusion.py public
"$py" -u scripts/late.py report
