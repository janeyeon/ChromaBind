#!/usr/bin/env python3
"""Cumulative stage success for the four ChromaBind benchmarks (Table 4).

usage: python scripts/score.py RUNS_DIR [--seeds 123,999,...]

RUNS_DIR holds one directory per (benchmark, seed) run, as written by scripts/run_bench.sh:
    <bench>_s<seed>/logs/phase.jsonl   object positions logged every 8 steps (last row = end of episode)
    <bench>_s<seed>/logs/bench.jsonl   per-env targets (goal_image / relation / change_restoration)

A stage k counts as reached when blocks 1..k are on their spots (see the per-benchmark rules
below, unchanged from the runs behind Table 4).
"""
import argparse
import glob
import json
import math
import os

BENCHES = ["order_placement", "goal_image", "relation", "change_restoration"]
TITLES = {"order_placement": "Order placement", "goal_image": "Goal-image rearrangement",
          "relation": "Relation awareness", "change_restoration": "Change restoration"}
# Order placement: blocks 1, 2, 3 (red/blue/green prim names) onto the left, middle and right spot.
ORDER_SPOTS = [("red_block", (0.62, -0.15)), ("blue_block", (0.62, 0.0)), ("green_block", (0.62, 0.15))]
EPISODE_STEPS = 1300          # a run counts only if its log reaches the end of the 90 s episode
R_OK = 0.05                   # goal-image / restoration: block within 5 cm of its reference spot
R_REL = 0.06                  # order placement / relation: block within 6 cm of its spot


def last_row(run):
    with open(os.path.join(run, "logs", "phase.jsonl")) as f:
        lines = f.read().strip().splitlines()
    row = json.loads(lines[-1])
    return row if row["step"] >= EPISODE_STEPS else None


def bench_info(run):
    with open(os.path.join(run, "logs", "bench.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def xy(row, obj, env):
    return row[f"pos_{obj}"][env][:2]


def score_order(run):
    row = last_row(run)
    if row is None:
        return None
    out = {}
    for e in range(len(row["pos_red_block"])):
        ok = [math.dist(xy(row, o, e), p) <= R_REL for o, p in ORDER_SPOTS]
        k = 0
        while k < 3 and ok[k]:
            k += 1
        out[e] = (k, 3)
    return out


def score_relation(run):
    row = last_row(run)
    if row is None:
        return None
    out = {}
    for x in bench_info(run):
        e = x["env"]
        ok = [math.dist(xy(row, o, e), x["tgt"][o]) <= R_REL for o in ("num1a", "num2a")]
        k = 0
        while k < 2 and ok[k]:
            k += 1
        out[e] = (k, 2)
    return out


def score_goal_or_restore(run):
    """Success = every target block within 5 cm of its spot and no other block pushed > 5 cm.
    On failure the stage count is the number of target blocks placed."""
    row = last_row(run)
    if row is None:
        return None
    out = {}
    for x in bench_info(run):
        e, tgt = x["env"], x["tgt"]
        placed = [o for o, t in tgt.items() if math.dist(xy(row, o, e), t) <= R_OK]
        fixed = [o for o in x["ref"] if o not in tgt]
        disturbed = [o for o in fixed if math.dist(xy(row, o, e), x["ref"][o]) > R_OK]
        need = len(tgt)
        success = len(placed) == need and not disturbed
        out[e] = (need if success else len(placed), need)
    return out


SCORERS = {"order_placement": score_order, "relation": score_relation,
           "goal_image": score_goal_or_restore, "change_restoration": score_goal_or_restore}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--seeds", default="123,999,777,555,1313,1515,1616")
    ap.add_argument("--json", help="also write per-episode results here")
    a = ap.parse_args()
    seeds = a.seeds.split(",")
    table, per_ep = {}, {}
    for b in BENCHES:
        eps = {}
        for s in seeds:
            for run in sorted(glob.glob(os.path.join(a.runs, f"{b}_s{s}"))):
                r = SCORERS[b](run)
                if r is None:
                    print(f"  [skip] {run}: episode log incomplete")
                    continue
                for e, v in r.items():
                    eps[(s, e)] = v
        per_ep[b] = {f"{s}/{e}": v for (s, e), v in eps.items()}
        if not eps:
            continue
        need = max(v[1] for v in eps.values())
        n = len(eps)
        table[b] = (n, [100.0 * sum(v[0] >= k for v in eps.values()) / n for k in range(1, need + 1)])
    print(f"{'benchmark':28s} {'episodes':>8s}  cumulative stage success (%)")
    for b in BENCHES:
        if b in table:
            n, st = table[b]
            print(f"{TITLES[b]:28s} {n:8d}  " + " -> ".join(f"{x:.1f}" for x in st))
        else:
            print(f"{TITLES[b]:28s} {'-':>8s}  (no finished runs)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"table": table, "episodes": per_ep}, f, indent=1)


if __name__ == "__main__":
    main()
