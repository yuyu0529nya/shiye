#!/usr/bin/env bash
# Build only in a fresh private directory, with the frozen models mounted read-only.
set -euo pipefail
umask 077
scripts=$(cd "$(dirname "$0")" && pwd)
mkdir "${1:?Specify a new working directory}"
cd "$1"
cp "$scripts"/{env.sh,retrieve.sh,candidates.sh,features.py,export.py,profiles.py} .
source env.sh
bash retrieve.sh
bash candidates.sh
export PYTHONPATH="$RANKPATH:$REPLAY"
sleep 4
gpu 4 features.py
sleep 4
gpu 1 export.py
sha256sum release.npz >release.sha256
