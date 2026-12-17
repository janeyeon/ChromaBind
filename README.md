# ChromaBind

**ChromaBind** lets a frozen robot policy (Cosmos3-Edge-Policy-DROID) solve long-horizon tasks over
identical-looking objects. Each subtask is expressed as **color cues painted on the policy's input
images** together with a short sentence that names only those colors.
The policy weights and the simulator scene are never changed.

## Motivation: the policy already understands color

A frozen VLA policy fails at "put block 1 on the right spot" among identical blocks. The usual
diagnosis is that the instruction is unclear. In fact, the instruction is clear but the policy
does not **bind** the word to the right object. Color is the exception.

<p align="center"><img src="docs/fig1_seen_not_bound.png" width="560" alt="Seen but not bound"></p>

Naming the block by its **digit** picks the correct block only **2–12%** of the time. Naming it by
a **color** painted on it raises this to **49–90%**, with the same policy and no training.

We traced where binding breaks by splitting it into three links, **perceive → bind → act**:

- **Seen, but not bound.** Color, digit, pattern, texture and shape can all be decoded from a single
  visual token. Only color is carried into action.
- **A few heads do the binding.** Heads in layers 8–12 select the colored target and act as a
  causal switch. Whether the cue is present matters, not how strong it is.
- **Why color.** The video VAE compresses each 32×32-pixel cell into one token. Color survives as a
  first-order cell statistic with a large, stable direction aligned with the color words.
  Digits and patterns exist only *within* a cell and have no such direction.
- **How it reaches the arm.** The bound decision drives the action mainly through the policy's
  imagined future frames.

**ChromaBind** uses this existing color understanding instead of retraining the policy.
The model's own reasoner decides *which* block and *which* spot. Each decision is passed to the policy as a
color cue on the image, named by its color word in the instruction.

## Method

![ChromaBind overview](docs/fig7_overview.png)

| Step | What happens |
|---|---|
| **Plan** | The model's own reasoner turns the task into ordered *block → spot* subtasks, once per episode. |
| **Locate** | The reasoner is asked *"Where is block d?"*. Its digit-token attention, minus the attention to the other digits, picks the right block among the SAM candidates. A light tracker follows the block in between. |
| **Paint** | Before the grasp, a **purple ball** marks the block. After the grasp, the destination spot is **filled red**. Both are drawn on the policy input only. |
| **Act** | The frozen policy gets the painted views and a sentence like *"Pick up the block with the purple ball and put it on the red spot"*, then executes a 32-step action chunk. |

## Results

Without any weight update, final success rises from **at most 3.8%** (task sentence or plain-language
steps) to **34.8–51.8%**.

Cumulative stage success (%, higher is better) over 112 episodes per benchmark (7 seeds × 16 environments):

| Benchmark | Stage 1 | Stage 2 | Stage 3 |
|---|:-:|:-:|:-:|
| Order placement | 80.4 | 56.2 | 35.7 |
| Goal-image rearrangement | 82.1 | 47.3 | – |
| Relation awareness | 63.4 | 34.8 | – |
| Change restoration | 51.8 | – | – |

## Setup

```bash
# 1. Simulator: Isaac Sim 5.1 / Isaac Lab 2.3
cd robolab && uv sync --extra isaac51 && cd ..

# 2. Policy server: Python 3.13, PyTorch 2.10 + CUDA 13.0
cd cosmos-framework && uv sync && cd ..

# 3. Link RoboLab's standard assets (robot, fixtures, materials)
scripts/link_assets.sh /path/to/RoboLab/assets

# 4. Set paths: SIM_PYTHON, SERVER_PYTHON, CKPT, HF_HOME
cp chromabind.env.example chromabind.env
```

Download these models into your Hugging Face cache:
`nvidia/Cosmos3-Edge-Policy-DROID` and `facebook/sam-vit-base`.

## Usage

```bash
scripts/run_bench.sh order_placement 123 0     # one benchmark, one seed, on GPU 0
scripts/run_all.sh --gpus "0 1 2 3"            # all 4 benchmarks × 7 seeds
python3 scripts/score.py runs                  # print the results table
```

- **Benchmarks:** `order_placement`, `goal_image`, `relation`, `change_restoration`.
- **Seeds:** `123 999 777 555 1313 1515 1616`.
- **Resources:** each job needs one GPU with about 70 GB free and takes 1.5–4 hours.
- **Output:** logs go to `runs/<benchmark>_s<seed>/`.
- **Reproducing the reported runs:** add `CPUSET=0-63` to pin the server to the same CPUs.

## Repository structure

```
configs/             per-benchmark task, timeout and settings
plans/               reasoner plans used for the reported runs
scripts/             run_bench.sh · run_all.sh · score.py · link_assets.sh
server/serve.py      policy-server entry point
cosmos-framework/    Cosmos3 framework with the ChromaBind server endpoints
robolab/             RoboLab with the ChromaBind client and benchmarks
  policies/cosmos3/client.py       plan → locate → paint → act loop
  robolab/eval/opsd_planner.py     stage tracking and logging
  robolab/eval/redfill.py          red fill of the destination spot
  robolab/tasks/benchmark/         benchmark task definitions
```
