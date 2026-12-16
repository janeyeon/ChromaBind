#!/usr/bin/env bash
# Run the four benchmarks x seeds behind Table 4 (ChromaBind row), one job per GPU at a time.
#
#   scripts/run_all.sh [--gpus "0 1 2 3"] [--seeds "123 999 777 555 1313 1515 1616"] [--benches "..."]
#   then: python3 scripts/score.py runs
#
# Each job needs one GPU with roughly 70 GB free (policy server + 16 Isaac Sim environments).
# Jobs whose run directory already holds a complete episode log are skipped, so the script can be re-run.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GPUS="0 1 2 3"; SEEDS="123 999 777 555 1313 1515 1616"
BENCHES="order_placement goal_image relation change_restoration"
while [ $# -gt 0 ]; do case $1 in
  --gpus) GPUS=$2; shift 2;; --seeds) SEEDS=$2; shift 2;; --benches) BENCHES=$2; shift 2;;
  *) echo "unknown option $1"; exit 1;; esac; done
# shellcheck disable=SC1091
source "$ROOT/chromabind.env"
OUT=${CB_OUT:-$ROOT/runs}; mkdir -p "$OUT"

complete(){ python3 -c "import json,sys;sys.exit(0 if json.loads(open('$1').read().strip().splitlines()[-1])['step']>=1300 else 1)" 2>/dev/null; }

JOBS=(); for s in $SEEDS; do for b in $BENCHES; do
  complete "$OUT/${b}_s$s/logs/phase.jsonl" && { echo "skip ${b}_s$s (done)"; continue; }
  JOBS+=("$b $s"); done; done
echo "${#JOBS[@]} jobs on GPUs [$GPUS]"

lane(){ local g=$1 i
  for ((i = $2; i < ${#JOBS[@]}; i += $3)); do
    set -- ${JOBS[$i]}
    "$ROOT/scripts/run_bench.sh" "$1" "$2" "$g" $((40000 + g * 20)) || echo "job $1 s$2 failed on GPU $g"
  done; }
G=($GPUS); for k in "${!G[@]}"; do lane "${G[$k]}" "$k" "${#G[@]}" & sleep 30; done
wait
python3 "$ROOT/scripts/score.py" "$OUT" --seeds "$(echo $SEEDS | tr ' ' ',')"
