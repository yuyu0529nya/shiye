set -euo pipefail
source env.sh
export PYTHONPATH=$PWD:$RANKPATH
"$py" -u scripts/admit.py "$1-control"
gpu "$2" scripts/rerank.py "$1-control"
"$py" -u scripts/fusion.py "$1-control"
