# Change restoration (1 stage): put back the one block that moved after the reference photo.
# Settings of the ChromaBind row of Table 4 (captured from the original runs; do not edit to reproduce).
# Sourced by scripts/run_bench.sh with BENCH, SEED, RUN, ROOT, SAM_SNAPSHOT set.

TASK=BenchRestoreGSpotsTask
TIMEOUT=16000

# Reasoner plans of the original runs (paired comparison). Without a file the reasoner plans live.
PLAN="$ROOT/plans/change_restoration/s$SEED.jsonl"

CLIENT_ENV=(
  "OPSD_BENCH=b2"
  "OPSD_BENCH_COLORS=red,white,green,yellow"
  "OPSD_BENCH_NMOVE=1"
  "OPSD_BENCH_OBJS=num1a,num2a,num3a"
  "OPSD_BENCH_PARK=num4a,num1b,num2b,num3b,num4b"
  "OPSD_BENCH_REF=32"
  "OPSD_BENCH_SPOTS=1"
  "OPSD_BENCH_TP=40"
  "OPSD_DIGIT_ATTN_CONTRAST=diff"
  "OPSD_DIGIT_ATTN_SRC=word"
  "OPSD_DIGIT_LOC=attn"
  "OPSD_EVAL_PERTURB="
  "OPSD_EVAL_SEED=$SEED"
  "OPSD_HYB_FALLBACK=2000"
  "OPSD_HYB_REACQ_M=0.15"
  "OPSD_HYB_REF_FOLLOW=1"
  "OPSD_NC_AMAX=0.25"
  "OPSD_NOCOLOR=1"
  "OPSD_PHASE_LOG=$RUN/logs/phase.jsonl"
  "OPSD_PHASE_POS=num1a,num2a,num3a"
  "OPSD_PHASE_SPEC=num1a,num2a,num3a:none"
  "OPSD_PLAN_EP_TAG=${BENCH}_s${SEED}"
  "OPSD_POSE_CENTER_XY=0.03"
  "OPSD_POSE_OBJECTS=num1a,num2a,num3a"
  "OPSD_POSE_SEED=$SEED"
  "OPSD_POSE_XY=0.03"
  "OPSD_REDFILL_FRAMES=$RUN/view/redfill"
  "OPSD_TXT_TOK=1800"
  "OPSD_VIEW_DIR=$RUN/view"
  "OPSD_WARMUP=64"
  "ROBOLAB_CAM_DZ=0"
  "ROBOLAB_SEG_MATCH=num1a,num2a,num3a"
)
[ -s "$PLAN" ] && CLIENT_ENV+=("OPSD_BENCH_SELCACHE=$PLAN")

SERVER_ENV=(
)
