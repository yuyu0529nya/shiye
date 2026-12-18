set -euo pipefail
source env.sh
for i in {1..180};do test ! -s pub/late-logged.npy || break;sleep 2;done
test -s pub/late-logged.npy
sleep 4
export PYTHONPATH=$RANKPATH
"$py" -u prepare_fold.py
"$py" -u "$JOINT/stream.py" public:seq
gpu 1 bank.py
