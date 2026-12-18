#!/usr/bin/env bash
# Invoke from an empty directory with the frozen experiment paths exported.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
for p in "$REPLAY" "$SOURCE" "$ADAPT" "$HARD" "$KD" "$LONGSEQ"; do
    [[ "$p" == /* && -d "$p" ]] || exit 1
done
[[ -z "$(ls -A)" ]] || exit 1
src=$(cd "$(dirname "$0")" && pwd)
source "$REPLAY/env.sh"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$src:$HARD/code:$ADAPT/code:$ADAPT:$SOURCE/scripts:$RANKPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ln -s "$ADAPT/diverse.so" .
"$py" "$src/external.py"
"$py" "$src/ablation.py"
"$py" "$src/bench.py"
