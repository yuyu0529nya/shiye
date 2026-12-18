#!/usr/bin/env bash
# Build in an empty run directory containing code/ and the prior archive at SOURCE.
set -euo pipefail
: "${SOURCE:?joint interest replay archive}" "${REPLAY:?sequence replay archive}"
source "$REPLAY/env.sh"
export WORK="$PWD"
export PYTHONPATH="$WORK:$WORK/code:$SOURCE/scripts:$RANKPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ln -s "$REPLAY/policy.py" .
ln -s "$SOURCE"/{stream.so,assets,diverse.so,*.pt,key-?.npy,scale.npz,text.npy,cover.npy,pop.npy,weighted.lgb} .
ln -s "$REPLAY/last.npz" public.npz
ln -s "$REPLAY/last-exact.npz" public-exact.npz
ln -s "$JOINT/last-fallback.npz" public-cold.npz
for k in seq-stream.npy seq-mask.npy seq-content.npy past.npy query.npz;do
    ln -s "$JOINT/last-$k" "public-$k"
done
for k in public public-control; do
    "$py" -u "$SOURCE/scripts/candidates.py" "$k"
done
"$py" -u "$SOURCE/scripts/admit.py" public
"$py" -u "$JOINT/stream.py" public:fresh
gpu 1 "$JOINT/embed.py" content public:fresh
