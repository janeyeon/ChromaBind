# `cosmos_framework/rl/` — hj's divergence from jeeit18's clone

Ported wholesale from `jeeit18/cosmos-framework-rc365` on 2026-08-22 23:40. Two files have since
been changed here; everything else is byte-identical (verified file by file).

## 1. `sde_sampler.py` + `sde_sampler_test.py` — the σ≈1 guard (ported FROM jeeit18)

jeeit18 fixed `flow_sde_moments`'s guard at 2026-08-23 03:40, four hours after this port was
taken, so hj carried the broken `sigma_cur >= 1.0` form. Pulled their fix and its regression test.

## 2. `sde_sampler.py` — the guard's SCOPE (hj only; NOT in jeeit18's clone)

**This is the one place hj's `rl/` now differs from theirs.**

jeeit18's fix reads `sig_s = min(sigma_cur, sigma_guard)`, then
`s = nl * sqrt(sig_s / (1 - sig_s))` — clamping the whole ratio. RLinf clamps only the singular
denominator:

    sigmas = noise_level * sqrt((1 - timesteps) / where(timesteps == 0, timesteps[1], timesteps))
                                └ true sigma ─┘   └──── the divergent factor, guarded ────┘

Only `1 - sigma` is singular. Clamping the numerator too is a different kernel at the top of the
schedule, understating the first transition by `sqrt(sigma_guard / sigma_cur)`:

| grid | first transition | jeeit18 | RLinf / hj now |
|---|---|---|---|
| UniPC shift 5.0, N=8 | 0.99996 → 0.972 | 0.067769 | 0.068704 (**+1.4%**) |
| uniform shift 1.0, N=4 (**the reference grid**) | 1.0 → 0.75 | 0.433013 | 0.500000 (**+15.5%**) |

Every later transition has `sigma_cur <= sigma_guard`, so both forms agree there — only k=0 moves.

hj now reads:

    denom = max(1.0 - sigma_cur, 1.0 - sigma_guard)
    s     = noise_level * math.sqrt(sigma_cur / denom)

### Consequences to keep in mind

* **jeeit18's measured f1r curve stands.** Their grid is shift 5.0 / N=8, where this changes one of
  eight transitions by 1.4% — far inside their ±3–5 episode run-to-run variance. No re-measurement.
* **Traces do not cross clones.** A chain collected under one form and re-scored under the other
  has a wrong density on k=0 only. Within one clone, collection and re-scoring both call
  `flow_sde_moments`, so `ratio == 1` still holds — which is what `--check-only` verifies. hj has
  collected nothing yet, so there is nothing to invalidate here.
* **It matters most exactly where we are going.** The reference grid is uniform and N=4, which is
  the 15.5% case, and its first sigma is *exactly* 1.0 — the singularity the guard exists for.

Pinned by `robolab_cosmos_ppo/tests/test_flow_sde_reference.py` (62 assertions), which transcribes
RLinf's `flow_sde_mean_std` and compares term by term rather than against golden numbers — golden
numbers would have been generated from the buggy code and caught neither guard bug.
