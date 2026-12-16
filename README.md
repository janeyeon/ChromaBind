# ChromaBind

Code for the **ChromaBind** interface on the frozen Cosmos3-Edge-Policy-DROID policy and the four
long-horizon benchmarks of Table 4 (*order placement, goal-image rearrangement, relation awareness,
change restoration*).

Only the final method (the "ChromaBind (ours)" row) is included. Every setting is fixed to the values
used for the reported runs; the experiment switches that were explored during development have been
removed from the code.

| | Stage success (%) reported in Table 4, 112 episodes each (7 seeds x 16 envs) |
|---|---|
| Order placement | 80.4 → 56.2 → 35.7 |
| Goal-image rearrangement | 82.1 → 47.3 |
| Relation awareness | 63.4 → 34.8 |
| Change restoration | 51.8 |

`scripts/score.py` reproduces exactly these numbers from the logs of the original runs.

## How it works (Fig. 7)

![ChromaBind overview (Fig. 7)](docs/fig7_overview.png)

Every two seconds (one 32-step action chunk) the client:

1. **Plan** – once per episode the reasoner (the VLM path of the same Cosmos3 model) turns the task
   (and, for restoration tasks, the reference photo) into an ordered list of *block → spot* subtasks.
2. **Locate** – finds the current block. At decisive moments (new block, track lost, gripper first
   within 15 cm, every 4th call) it asks the reasoner *"Where is the yellow block with the number d
   on it?"* for the target digit and three other digits, takes the digit-token attention of four
   heads (`15:4, 21:0, 27:11, 11:5`, layer:head), subtracts the other digits and picks the SAM
   candidate with the highest mean contrast (Eq. 4). In between, a light tracker follows the block
   (narrow gate for the first block); after two consecutive misses it re-detects with SAM.
3. **Paint** – before the grasp a purple ball is drawn over the block in every camera view; after the
   grasp the destination spot is segmented with SAM and filled red (gripper and block excluded).
   From the second block on, the ball is hidden within 12 cm of the block.
4. **Act** – the frozen policy receives the painted views and a sentence that names only colours
   ("Pick up the block with the purple ball and put it on the red spot", "Pick up the yellow
   block" when close, "... put it on the red spot" while carrying) and executes the chunk.

Only the policy's input images and sentence are edited; the simulator scene is never changed.

## Layout

```
configs/            one file per benchmark: task, timeout and the environment the client/server read
scripts/run_bench.sh  run one benchmark x seed (policy server + 16 Isaac Sim envs) on one GPU
scripts/run_all.sh    all 4 benchmarks x 7 seeds over several GPUs, then score
scripts/score.py      cumulative stage success, as in Table 4
plans/              reasoner plans of the original runs (goal-image, relation, restoration; 7 seeds)
server/serve.py     policy-server entry point
cosmos-framework/   Cosmos3 framework with the ChromaBind server endpoints
                    (cosmos_framework/scripts/action_policy_server_robolab.py)
robolab/            RoboLab with the ChromaBind client and the benchmarks
  policies/cosmos3/client.py     plan / locate / paint / act loop
  robolab/eval/opsd_planner.py   stage bookkeeping, phase logging, reference photo, scene randomisation
  robolab/eval/redfill.py        red fill of the destination spot
  robolab/tasks/benchmark/       the four benchmark tasks (relation has 6 pillar-order variants)
  assets/scenes, assets/objects/numblock   benchmark scenes and the digit blocks
```

Environment variables keep their development names (`OPSD_*`), so logs and configs can be matched
to the original runs.

## Setup

1. **Simulator** – Isaac Sim 5.1 / Isaac Lab 2.3 environment for RoboLab:
   `cd robolab && uv sync --extra isaac51`.
2. **Policy server** – the Cosmos3 environment (Python 3.13, PyTorch 2.10 + CUDA 13.0 were used):
   `cd cosmos-framework && uv sync`.
3. **Models** – download `nvidia/Cosmos3-Edge-Policy-DROID` (Hugging Face layout) and
   `facebook/sam-vit-base` into your Hugging Face cache (both are used offline).
4. **RoboLab assets** – the benchmark scenes reference RoboLab's standard robot, fixture and material
   assets. Link them from an upstream RoboLab checkout:
   `scripts/link_assets.sh /path/to/RoboLab/assets`
5. `cp chromabind.env.example chromabind.env` and fill in the paths.

## Running

```bash
scripts/run_bench.sh order_placement 123 0        # one benchmark, seed 123, GPU 0
scripts/run_all.sh --gpus "0 1 2 3"               # Table 4: 4 benchmarks x 7 seeds
python3 scripts/score.py runs                     # score whatever has finished
```

One job takes one GPU with about 70 GB free (server + 16 environments) and roughly 1.5–4 hours.
Runs write `runs/<benchmark>_s<seed>/logs/{phase,bench}.jsonl` (used for scoring),
`server.log`, `client.log`, and per-frame debug views under `view/` (several GB per run);
RoboLab's own episode summary goes to `robolab/output/<benchmark>_s<seed>/`.

Seeds `123 999 777 555 1313 1515 1616` were used. For goal-image, relation and restoration the
client loads the reasoner plans in `plans/` so the episodes are paired with the other rows of
Table 4; for any other seed the reasoner plans live.

## Relation to the development code

This tree was produced from the development repository (`cosmos_opsd_b300`) by fixing every
setting to the values of the runs behind Table 4 and deleting what those settings never execute:

* the client (`policies/cosmos3/client.py`) went from 4,709 to about 1,900 lines and the stage
  logic (`robolab/eval/opsd_planner.py`) from 1,849 to about 1,380; experiment switches, other
  benchmarks (incl. the dropped pattern benchmark), other policies and analysis tools are gone;
* the settings that still differ between benchmarks are listed explicitly in `configs/*.sh`;
* `scripts/score.py` reproduces the ChromaBind row of Table 4 from the original run logs.

The reported runs were made on B300 nodes with the simulator and the server sharing one GPU and
CPU cores 0–63; the server pins CPUs only when `CPUSET` is set (e.g. `CPUSET=0-63`).
