#!/usr/bin/env bash
# Run one ChromaBind benchmark for one seed (16 parallel environments) on one GPU.
#
#   scripts/run_bench.sh <benchmark> <seed> [gpu] [port]
#
#   benchmark: order_placement | goal_image | relation | change_restoration
#   output   : $CB_OUT/<benchmark>_s<seed>/   (logs/phase.jsonl, logs/bench.jsonl, logs/{server,client}.log, view/)
#
# Starts the Cosmos3 policy server (frozen Cosmos3-Edge-Policy-DROID; it also serves the reasoner,
# the digit locator and SAM), then the Isaac Sim client that plans, locates, paints and acts.
# Paths come from chromabind.env (copy chromabind.env.example). Score with scripts/score.py.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BENCH=${1:?benchmark}; SEED=${2:?seed}; GPU=${3:-0}; PORT=${4:-$((40000 + GPU * 20))}
[ -f "$ROOT/chromabind.env" ] || { echo "missing $ROOT/chromabind.env (copy chromabind.env.example)"; exit 1; }
# shellcheck disable=SC1091
source "$ROOT/chromabind.env"
CFG="$ROOT/configs/$BENCH.sh"
[ -f "$CFG" ] || { echo "unknown benchmark '$BENCH' (configs/*.sh)"; exit 1; }

RUN="${CB_OUT:-$ROOT/runs}/${BENCH}_s${SEED}"
mkdir -p "$RUN/logs" "$RUN/view"
LOG="$RUN/logs/run.log"; say(){ echo "$(date +'%F %T') [$BENCH s$SEED] $*" | tee -a "$LOG"; }

SAM_SNAPSHOT=$(ls -d "${HF_HOME}"/hub/models--facebook--sam-vit-base/snapshots/* 2>/dev/null | head -1)
[ -n "$SAM_SNAPSHOT" ] || { echo "facebook/sam-vit-base not found under HF_HOME=$HF_HOME"; exit 1; }

# benchmark settings: TASK, TIMEOUT, CLIENT_ENV=(...), SERVER_ENV=(...)
# shellcheck disable=SC1090
source "$CFG"

# CPU threads per process, as in the reported runs (server and simulator share the node's CPUs)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

# ---------------------------------------------------------------- policy server
DPORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1]);s.close()")
say "server: GPU $GPU, port $PORT"
( cd "$ROOT/cosmos-framework" && env "${SERVER_ENV[@]}" \
    CUDA_VISIBLE_DEVICES="$GPU" HF_HOME="$HF_HOME" HF_HUB_OFFLINE=1 PYTHONPATH="$ROOT/cosmos-framework" \
    WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT="$DPORT" \
    "$SERVER_PYTHON" "$ROOT/server/serve.py" \
      --checkpoint-path "$CKPT" --port "$PORT" --no-guardrails --domain-name droid_lerobot \
      --action-space joint_pos --action-chunk-size 32 --resolution 480 --format-prompt-as-json True \
      --guidance 3.0 --num-steps 4 --shift 5.0 \
      --experiment-overrides model.config.lora_enabled=True model.config.lora_rank=16 model.config.lora_alpha=32 \
        model.config.lora_target_modules=q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen,k_proj,v_proj \
      --stochastic-sampler --sampler-deterministic \
      > "$RUN/logs/server.log" 2>&1 < /dev/null ) &
SRV=$!
cleanup(){ kill "$SRV" 2>/dev/null || true; pkill -P "$SRV" 2>/dev/null || true; }
trap cleanup EXIT
w=0
until python3 -c "import socket,sys;s=socket.socket();sys.exit(s.connect_ex(('127.0.0.1',$PORT)))" 2>/dev/null; do
  kill -0 "$SRV" 2>/dev/null || { say "server died, see $RUN/logs/server.log"; exit 1; }
  sleep 5; w=$((w + 5)); [ $w -gt 600 ] && { say "server did not come up in 600 s"; exit 1; }
done
say "server up after ${w}s"

# ---------------------------------------------------------------- simulation client
say "client: task $TASK, 16 envs, timeout ${TIMEOUT}s"
( cd "$ROOT/robolab" && env "${CLIENT_ENV[@]}" \
    CUDA_VISIBLE_DEVICES="$GPU" HF_HOME="$HF_HOME" PYTHONPATH="$ROOT/robolab" PYTHONUNBUFFERED=1 \
    OMNI_KIT_ACCEPT_EULA=YES PYTORCH_JIT=0 \
    timeout "$TIMEOUT" "$SIM_PYTHON" policies/cosmos3/run.py \
      --task "$TASK" --num-envs 16 --headless --remote-port "$PORT" \
      --instruction-type default --rendering-type balanced --video-mode none \
      --output-folder-name "${BENCH}_s${SEED}" --device cuda:0 \
      > "$RUN/logs/client.log" 2>&1 < /dev/null ) && rc=0 || rc=$?
say "client exit code $rc"
python3 - "$RUN" <<'EOF'
import json, sys
p = sys.argv[1] + "/logs/phase.jsonl"
try:
    step = json.loads(open(p).read().strip().splitlines()[-1])["step"]
except Exception:
    step = -1
print(f"[run_bench] last logged step {step} ({'complete' if step >= 1300 else 'INCOMPLETE'})")
EOF
