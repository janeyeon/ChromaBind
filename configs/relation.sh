# Relation awareness (2 stages): block 1 / block 2 onto the spots next to the named coloured pillars.
# Settings of the ChromaBind row of Table 4 (captured from the original runs; do not edit to reproduce).
# Sourced by scripts/run_bench.sh with BENCH, SEED, RUN, ROOT, SAM_SNAPSHOT set.

# Per-seed scene variant (pillar colour order) and instruction, as in the original runs.
B4K=$(python3 -c "import random;print(random.Random($SEED*13+7).randrange(6))")
B4_PERM=$(python3 -c "import itertools;print(','.join(list(itertools.permutations(['red','blue','green']))[$B4K]))")
B4_COLS=$(python3 -c "import random;print(','.join(random.Random($SEED*31+4).sample(['red','blue','green'],2)))")
TASK=BenchRelP${B4K}Task
TIMEOUT=16000

# Reasoner plans of the original runs (paired comparison). Without a file the reasoner plans live.
PLAN="$ROOT/plans/relation/s$SEED.jsonl"

CLIENT_ENV=(
  "OPSD_B4_COLS=$B4_COLS"
  "OPSD_B4_INSTR=Put block 1 on the spot next to the ${B4_COLS%%,*} cube and block 2 on the spot next to the ${B4_COLS##*,} cube."
  "OPSD_B4_PERM=$B4_PERM"
  "OPSD_BENCH=b4"
  "OPSD_BENCH_COLORS=red,blue,green"
  "OPSD_BENCH_OBJS=num1a,num2a,num3a,num4a,num1b,num2b,num3b,num4b"
  "OPSD_BENCH_REF=32"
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
  "OPSD_PHASE_POS=num1a,num2a,num3a,num4a,num1b,num2b,num3b,num4b"
  "OPSD_PHASE_SPEC=num1a,num2a,num3a,num4a,num1b,num2b,num3b,num4b:none"
  "OPSD_PLAN_EP_TAG=${BENCH}_s${SEED}"
  "OPSD_POSE_CENTER_XY=0.03"
  "OPSD_POSE_OBJECTS=num1a,num2a,num3a,num4a,num1b,num2b,num3b,num4b"
  "OPSD_POSE_SEED=$SEED"
  "OPSD_POSE_XY=0.03"
  "OPSD_REDFILL_FRAMES=$RUN/view/redfill"
  "OPSD_TXT_TOK=1800"
  "OPSD_VIEW_DIR=$RUN/view"
  "OPSD_WARMUP=64"
  "ROBOLAB_CAM_DZ=0"
  "ROBOLAB_SEG_MATCH=num1a,num2a,num3a,num4a,num1b,num2b,num3b,num4b"
)
[ -s "$PLAN" ] && CLIENT_ENV+=("OPSD_BENCH_SELCACHE=$PLAN")

SERVER_ENV=(
)
