# Order placement (3 stages): blocks 1, 2, 3 onto the three grey spots in order; block 4 is a distractor.
# Settings of the ChromaBind row of Table 4 (captured from the original runs; do not edit to reproduce).
# Sourced by scripts/run_bench.sh with BENCH, SEED, RUN, ROOT, SAM_SNAPSHOT set.

TASK=NumBlockSpotGTask
TIMEOUT=9000

CLIENT_ENV=(
  "OPSD_ATTN_ASSIGN=seq"
  "OPSD_ATTN_CONTRAST=diff"
  "OPSD_ATTN_SRC=word"
  "OPSD_EVAL_PERTURB=clutter5"
  "OPSD_EVAL_SEED=$SEED"
  "OPSD_HYB_FALLBACK=96"
  "OPSD_HYB_GMAX=0.55"
  "OPSD_HYB_LIFT=0.025"
  "OPSD_HYB_ZREF=all"
  "OPSD_PHASE_LOG=$RUN/logs/phase.jsonl"
  "OPSD_PHASE_POS=red_block,blue_block,green_block,yellow_block"
  "OPSD_PHASE_SPEC=red_block,blue_block,green_block,yellow_block:none"
  "OPSD_PLAN_EP_TAG=${BENCH}_s${SEED}"
  "OPSD_POSE_OBJECTS=red_block,blue_block,green_block,yellow_block"
  "OPSD_POSE_SEED=$SEED"
  "OPSD_POSE_XY=0.070"
  "OPSD_REDFILL_FRAMES=$RUN/view/redfill"
  "OPSD_SPOT_GREY=1"
  "OPSD_VIEW_DIR=$RUN/view"
  "OPSD_WARMUP=32"
  "ROBOLAB_SEG_MATCH=red_block,blue_block,green_block,yellow_block,spot_left,spot_mid,spot_right"
)

SERVER_ENV=(
  "OPSD_ATTN_HEADS=15:4,21:0,27:11,11:5"
  "OPSD_ATTN_LAYERS=0-27"
)
