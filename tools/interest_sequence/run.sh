#!/usr/bin/env bash
# Use a fresh output directory and the frozen archives of previous stages.
set -euo pipefail
: "${REPLAY:?sequence replay}" "${SOURCE:?joint interest}" "${ADAPT:?adaptive pool}" "${HARD:?hard ranking}"
for p in "$REPLAY" "$SOURCE" "$ADAPT" "$HARD";do
    [[ "$p" == /* && -d "$p" ]] || exit 1
done
[[ -z "$(ls -A)" ]] || exit 1
export REPLAY SOURCE ADAPT HARD
src=$(cd "$(dirname "$0")" && pwd)
mkdir code
cp "$src"/*.py code/
source "$REPLAY/env.sh"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/code:$HARD/code:$ADAPT/code:$ADAPT:$SOURCE/scripts:$RANKPATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ln -s "$ADAPT/diverse.so" .
"$py" -u code/examples_seq.py
for seed in 182 473 901; do
    gpu 1 code/sequence.py seq "$seed" >"seq$seed.log" 2>&1 &
    p=$!
    gpu 4 code/sequence.py set "$seed" >"set$seed.log" 2>&1 &
    q=$!
    fail=0
    wait "$p" || fail=1
    wait "$q" || fail=1
    [[ $fail == 0 ]] || exit 1
    sleep 4
done
"$py" -u code/compare_seq.py
"$py" -u code/sequence_replay.py
"$py" -u code/measure_seq.py
"$py" -u code/isolate.py
