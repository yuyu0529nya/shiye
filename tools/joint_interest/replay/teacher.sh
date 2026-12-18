set -euo pipefail
source env.sh
export PYTHONPATH=$PWD:$RANKPATH
"$py" -u scripts/admit.py "$1"
"$py" -u "$JOINT/stream.py" "$1:fresh"
gpu "$2" scripts/rerank.py "$1"
