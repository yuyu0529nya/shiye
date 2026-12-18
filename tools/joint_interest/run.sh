#!/usr/bin/env bash
# Run from an empty directory on the archive host. No service changes.
set -euo pipefail
: "${REPLAY:?absolute path to the frozen sequence replay}"
: "${ASSETS:?absolute path to the frozen realtime semantic index}"
[[ "$REPLAY" == /* && "$ASSETS" == /* && -f "$ASSETS/catalog.faiss" ]]
if [[ -n "$(ls -A)" ]]; then echo "Use an empty run directory" >&2; exit 1; fi
export REPLAY
src=$(cd "$(dirname "$0")" && pwd)
mkdir scripts
cp "$src"/*.py "$src"/late.sh scripts/
cp "$src"/replay/* .
cp "$REPLAY"/{env.sh,pool.sh,deep.sh,follow.sh,collect.py,active.py,write210.py,original.py,score.py} .
source env.sh
export py
ln -s "$ASSETS" assets
ln -s "$REPLAY/diverse.so" .
ln -s "$REPLAY/policy.py" .
bash retrieve.sh
bash inputs.sh
bash pool.sh
bash follow.sh
bash deep.sh
export PYTHONPATH="$PWD:$RANKPATH" MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ln -s "$JOINT/evening-past.npy" .
"$py" - <<'PY'
import numpy as np
z = dict(np.load("public.npz"))
z["pool"] = np.load("mid/pool.npy")
np.savez("public.npz",**z)
np.save("public-top.npy",np.load("mid/front.npy"))
PY
sleep 4
gpu 1 original.py
for stage in fit dev evening evening-control; do
    "$py" -u scripts/candidates.py "$stage"
done
"$py" -u scripts/network.py
bash teacher.sh evening 4
"$py" -u scripts/fusion.py evening
bash control.sh evening 4
"$py" -u scripts/decision.py
for stage in public public-control; do
    "$py" -u scripts/candidates.py "$stage"
done
bash teacher.sh public 1
"$py" -u scripts/fusion.py public
bash control.sh public 4
"$py" -u scripts/report.py
bash scripts/late.sh
"$py" -u scripts/audit.py
