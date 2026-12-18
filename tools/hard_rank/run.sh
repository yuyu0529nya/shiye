#!/usr/bin/env bash
# Isolated offline CPU run. No service and no writes to any archive.
set -euo pipefail
: "${REPLAY:?sequence snapshot}" "${SOURCE:?joint interest snapshot}" "${ADAPT:?adaptive pool snapshot}"
[[ "$REPLAY" == /* && "$SOURCE" == /* && "$ADAPT" == /* && -z "$(ls -A)" ]] || exit 1
export REPLAY SOURCE ADAPT
src=$(cd "$(dirname "$0")" && pwd)
mkdir code
cp "$src"/*.py "$src/profile.cpp" code/
source "$REPLAY/env.sh"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/code:$ADAPT/code:$ADAPT:$SOURCE/scripts:$RANKPATH"
ln -s "$ADAPT/diverse.so" .
g++ -O3 -march=native -fopenmp-simd -std=c++17 -fPIC -shared code/profile.cpp -o profile.so
"$py" -u code/profiles.py
"$py" -u code/mine.py
"$py" -u code/preference.py evening early later extra
"$py" -u code/exposure.py evening early later extra
"$py" -u code/pairs.py
"$py" -u code/policy_fit.py
"$py" -u code/predict.py
"$py" -u code/evaluate.py
"$py" -u code/attribution.py
"$py" -u code/boundary.py
