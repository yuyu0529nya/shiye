#!/usr/bin/env bash
# Start in a new empty directory on the archive host. Only the approved device 1.
set -euo pipefail
: "${SOURCE:?Set SOURCE to the joint interest replay}" "${REPLAY:?Set REPLAY to the sequence replay}"
[[ "$SOURCE" == /* && "$REPLAY" == /* && -z "$(ls -A)" ]] || exit 1
export SOURCE REPLAY
src=$(cd "$(dirname "$0")" && pwd)
mkdir code
cp "$src"/*.py "$src/setup.sh" code/
source code/setup.sh
gpu 1 code/heads.py gate evening early later extra
"$py" -u code/admission.py fit evening early later extra
gpu 1 code/heads.py rank evening early later extra
"$py" -u code/scoring.py fit evening
gpu 1 "$SOURCE/scripts/rerank.py" public
"$py" -u code/lock_policy.py
"$py" -u code/scoring.py predict early later extra
"$py" -u code/pages.py
"$py" -u code/verify.py
"$py" -u code/routing.py
"$py" -u code/route_eval.py
"$py" -u code/trace_hits.py
