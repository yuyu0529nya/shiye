#!/usr/bin/env bash
: "${REPLAY:?Set REPLAY to the absolute path to the frozen replay bundle}"
: "${INDEX:?Set INDEX to the absolute path to the serving SQLite index}"
[[ "$REPLAY" == /* && "$INDEX" == /* && -f "$INDEX" && "$PWD" != "$REPLAY" ]] || exit 1
export REPLAY INDEX
source "$REPLAY/env.sh"
unset PUBLIC
export WORK="$PWD"
export OMP_NUM_THREADS=6
