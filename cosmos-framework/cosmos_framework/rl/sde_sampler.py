# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Chain-tracing SDE sampler: a GRPO-ready behaviour policy for action generation.

``FixedStepSampler`` is already stochastic -- each step predicts ``x0`` and
re-noises it to ``sigma_next`` with fresh Gaussian noise:

    x0_pred   = x_k - sigma_k * v(x_k, t_k)
    x_{k+1}   ~ N((1 - sigma_next) * x0_pred, sigma_next**2 * I)

so the density of the realized transition is available in closed form.  This
module subclasses it to record the chain and those log-densities, which is
exactly what a policy-gradient ratio ``pi(x_{k+1}|x_k) / pi_old(x_{k+1}|x_k)``
consumes.  Nothing here depends on *how* the velocity was produced, so
classifier-free guidance may stay enabled: the recorded log-prob is the density
of the guided sampler that actually acted.

Subclassing ``FixedStepSampler`` also means
``OmniMoTModel.generate_samples_from_batch`` keeps routing
``condition_reference`` / ``condition_mask`` to us and keeps deriving
``num_steps`` from ``t_list``, so the sampler drops in via its ``sampler=``
argument with no model changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from cosmos_framework.model.generator.diffusion.samplers.fixed_step import FixedStepSampler
from cosmos_framework.model.generator.diffusion.samplers.utils import run_multiseed

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


@dataclass
class ChainTrace:
    """One sample's sampling chain and its per-step log-densities.

    Attributes:
        chain: Latents visited, including the initial noise. ``[K+1, ...D]``
            where ``K == len(sigmas) - 1`` is the number of sampler steps.
        log_probs: Element-wise Gaussian log-density of each realized
            transition, ``[K, ...D]``.  Deterministic steps (``sigma_next == 0``)
            and entries pinned by ``condition_mask`` hold ``0.0``; use
            ``logprob_mask`` rather than testing for zero.
        logprob_mask: ``1.0`` where the matching ``log_probs`` entry is a real
            stochastic transition, ``0.0`` elsewhere. ``[K, ...D]``
        sigmas: The sigma schedule actually walked, ``[K+1]``.
        noise_scale: Temperature the chain was sampled at. Re-scoring **must**
            use the same value or every ratio is silently biased.
        denoise_idx: The single transition that carried noise, when the sampler
            was built with ``stochastic_step_index``. ``None`` means every
            transition with ``sigma_next > 0`` is stochastic, which is the
            original behaviour.
    """

    chain: torch.Tensor
    log_probs: torch.Tensor
    logprob_mask: torch.Tensor
    sigmas: torch.Tensor
    noise_scale: float = 1.0
    denoise_idx: int | None = None
    flow_sde_real_action_dim: int | None = None
    """Real action width when the noise was narrowed past the padding, else ``None``.

    Part of the kernel identity, like ``flow_sde_action_only``: a chain sampled with the
    padding columns held deterministic must be re-scored the same way, or the ratio covers
    elements no decision was made on. ``None`` is every pre-2026-08-30 chain.
    """
    flow_sde_action_pad_dim: int | None = None
    """Padded action width (64 here); the column stride the narrowing slices along."""
    flow_sde_action_only: bool = False
    """Whether the flow-SDE noise was confined to the action block.

    When set, the video latents walked the deterministic flow ODE and only the 2,048 action
    elements carry a density -- the contract RLinf and pi_RL follow. Part of the kernel identity:
    re-scoring must confine the density the same way or the ratio covers elements no decision was
    made on.
    """
    flow_sde_renorm: bool = False
    flow_sde_terminal_std_floor: float = 0.0
    """Floor applied to the terminal transition's std, when one was used.

    Part of the kernel identity: re-scoring must apply the same floor or it scores a different
    distribution. ``0.0`` -- every hj collection, and jeeit18's fs1/fsr1 -- means no floor.
    """
    flow_sde_guard: str = "clamp_both"
    """Which sigma~1 guard form generated the data. See :func:`flow_sde_moments`."""
    """Whether the flow-SDE step was projected back onto the flow-matching marginal.

    Part of the kernel identity, not a detail: the projected and unprojected steps are different
    distributions over the same chain, so re-scoring must use the one that acted.
    """
    flow_sde_noise_level: float | None = None
    """Temperature of the Euler-Maruyama flow SDE, when that kernel produced the chain.

    ``None`` -- every collection before 2026-08-22 -- means the chain came from DDIM-eta or full
    re-noise, whose moments do not read it. Carried on the trace rather than passed to the trainer
    separately for the same reason ``noise_scale`` is: re-scoring with the wrong kernel returns
    densities of a different distribution while ``ratio`` still reads 1.0000 at iteration 0, so a
    CLI flag that can disagree with the data is a silent-corruption path.
    """
    flow_sde_dim_scale: tuple[float, ...] | None = None
    """Per-action-column multiplier on the flow-SDE std, when one was used.

    Part of the kernel identity, and for the same reason as every field above it: the noise a
    chain was drawn with fixes the density it must be re-scored under, so a scale configured
    beside the data instead of carried on it is a silent-corruption path -- the on-policy ratio
    still reads 1.0000 while the gradient is of a different distribution.

    ``None`` -- every chain before 2026-09-05 -- means ONE scalar std served all
    ``real_action_dim`` columns. That is correct when the action space is homogeneous, which is
    what RLinf's reference configs assume: openpi/pi05 runs the same flow-SDE kernel *inside*
    its ``Normalize(norm_stats)`` stage, so its columns are comparable by construction. This
    embodiment's action block is raw joint positions (``action_normalizer=None``), where the
    state-driven spread runs 0.123 rad on joint 3 to 0.597 on joint 7 -- 4.9x. Measured
    2026-09-05 on 16 states x 6 noise draws: the noise/signal ratio per column then spans
    0.04 to 0.18, and the damage a round does to each column ranks with it at Spearman +0.93.
    """

    @property
    def num_steps(self) -> int:
        """Number of sampler steps (one fewer than the chain length)."""
        return int(self.chain.shape[0]) - 1

    @property
    def action(self) -> torch.Tensor:
        """The final denoised latent."""
        return self.chain[-1]

    def step_log_prob(self, step_idx: int) -> torch.Tensor:
        """Summed log-density of the transition into ``chain[step_idx + 1]``."""
        masked = self.log_probs[step_idx] * self.logprob_mask[step_idx]
        return masked.sum()


GUARD_FORMS = ("clamp_both", "clamp_denominator")


def flow_sde_moments(
    sigma_cur: float, sigma_next: float, noise_level: float, sigma_guard: float,
    renorm: bool = False, terminal_std_floor: float = 0.0,
    guard: str = "clamp_both",
) -> tuple[float, float, float]:
    """Euler-Maruyama coefficients for the reverse-time flow SDE, in the ``(x0, eps)`` basis.

    Returns ``(x0_coeff, eps_coeff, std)`` for

        x_next = x0_coeff * x0_pred + eps_coeff * eps_implied + std * eps_fresh

    with ``s = noise_level * sqrt(sigma / (1 - sigma))`` and ``delta = sigma - sigma_next``::

        x0_coeff  = 1 - sigma_next
        eps_coeff = sigma_next - s^2 delta / (2 sigma)
        std       = s sqrt(delta)

    This is one Euler-Maruyama step on ``dx = [v + (s^2/2) grad log p] dsigma + s dW`` with the
    score written through the velocity, which is where the ``s^2/(2 sigma)`` drift correction comes
    from. It is the sampler RLinf (``rl_sampler.py``), Flow-GRPO (``sd3_sde_with_logprob.py``) and
    pi_RL use; both references were checked to reduce to these same coefficients.

    Two properties decide why this kernel exists here, and neither belongs to the alternatives:

    * ``noise_level -> 0`` collapses it to the Euler flow ODE exactly (checked to 3.6e-19 on the
      shift=5.0 / 8-step schedule), so the noise is a genuine perturbation of the deterministic
      path. The full re-noise kernel does not: its coefficients stay 0.97 away from the ODE no
      matter how small the noise, because it discards the implied noise and jumps to the marginal.
    * ``std`` is built from the CURRENT sigma, so it stays positive when ``sigma_next == 0``. Both
      DDIM-eta (``std = eta * sigma_next``) and full re-noise (``std = sigma_next``) go to zero
      there, which is why the last transition of the schedule -- 0.4166 -> 0, i.e. 41.7% of the
      sigma range at shift=5.0 num_steps=8, and 62.5% at num_steps=4 -- carries no density under
      them and cannot be trained on.

    The price is that this walks off the flow-matching marginal by O(delta^2): ``eps_coeff^2 +
    std^2`` overshoots ``sigma_next^2`` (+0.035 mid-schedule, +0.176 on the final transition at
    noise_level=0.7), where DDIM-eta and full re-noise are exact by construction. That residual is
    on the sampled action, so it costs rollout success rate; evaluation is unaffected because it
    runs the deterministic ODE (``--sampler-deterministic``).

    Args:
        sigma_cur: Sigma the transition starts at.
        sigma_next: Sigma it lands on. May be ``0.0`` -- that is the point.
        noise_level: The SDE temperature. This is the EM analogue of ``eta`` and is likewise NOT
            multiplied by ``noise_scale``.
        renorm: Project the step back onto the flow-matching marginal by scaling ``eps_coeff`` and
            ``std`` together so ``eps_coeff**2 + std**2 == sigma_next**2`` exactly, the identity
            DDIM-eta satisfies by construction for any eta. Off by default: every chain collected
            before 2026-08-23 used the unprojected step and must keep re-scoring against it.

            Why it is worth a switch. The O(delta^2) drift is a discretisation artifact, and its
            cost scales with latent dimension in a way the references never had to pay. The
            Gaussian typical set is a shell of relative width ``1/sqrt(2d)``: 0.0991% for this
            model's 508,928-element denoising latent against 2.61% for pi05's ~736-element action
            latent, so the same relative norm error is 26.3x more significant here. Measured on
            CubeThen at shift=5.0/N=8, collection success falls monotonically with that error --
            14/24 at 0.06 shell-sigma (nl=0.05), 5/24 at 0.15, 3/24 at 0.27, 0/24 from 0.67
            (nl=0.15) upward, while RLinf's own nl=0.5 lands at 19.99 shell-sigma here versus 0.76
            on pi05. DDIM-eta, whose error is algebraically zero at any eta and any dimension,
            scores 19/24 at eta=0.1.

            ``sigma_next == 0`` is left untouched: there the marginal is a point mass, so a
            stochastic terminal transition cannot also be marginal-exact. Projecting it would force
            ``std`` to 0 and reinstate exactly the blind spot this kernel exists to remove.
        sigma_guard: Value substituted for ``sigma_cur`` inside ``sqrt(sigma / (1 - sigma))`` when
            ``sigma_cur >= 1``. The schedule starts at exactly 1.0 and the factor diverges there;
            both references dodge it the same way with different substitutes (Flow-GRPO takes
            ``sigma_max``, RLinf takes ``timesteps[1]``). Only that one factor is guarded --
            ``delta`` and the ``2 sigma`` denominator use the true ``sigma_cur``, since neither is
            singular and substituting there would silently change the step size.
    """
    # min(), not `>= 1.0`. RLinf guards with `torch.where(timesteps == 1, timesteps[1], timesteps)`
    # -- an exact equality -- and that is sound for its grid, linspace(1, 1/N, N), which starts at
    # exactly 1.0. Cosmos3's UniPC scheduler starts at 999/1000 = 0.9999599, so an equality (or a
    # `>= 1.0`) test never fires and sigma/(1-sigma) evaluates to 24965 instead of ~35. At
    # noise_level=0.07 that made s = 11.06 and, after the marginal projection, an effective eta of
    # 0.930 on the first transition instead of 0.071: 93% of the latent replaced with fresh noise on
    # 1/7 of all chunks. Measured -- the std recovered from recorded log-probs was 0.904 where 0.069
    # was intended. Taking the minimum clamps the factor at the top of the schedule regardless of
    # how close to 1 the first sigma happens to be, and is a no-op for every later transition, where
    # sigma_cur <= t_list[1] already.
    # Guard the DENOMINATOR ONLY -- the numerator keeps the true sigma_cur. This is what RLinf
    # does, transcribed: `sqrt((1 - timesteps) / where(timesteps == 0, timesteps[1], timesteps))`
    # regularises the divergent factor `timesteps` (= 1 - sigma) and leaves `1 - timesteps`
    # (= sigma) alone. Only `1 - sigma` is singular, so only it needs clamping.
    #
    # Clamping the whole ratio -- `min(sigma_cur, sigma_guard)` applied to both -- is a DIFFERENT
    # kernel at the top of the schedule, understating the first transition's noise by
    # sqrt(sigma_guard / sigma_cur). It is invisible on Cosmos3's UniPC grid (shift 5.0 / N=8:
    # sigma_cur 0.99996, sigma_guard 0.972 -> 1.4% low) and material on the REFERENCE grid
    # (uniform, N=4: 1.0 vs 0.75 -> std 0.433 where RLinf gives 0.500, 13.4% low), which is the
    # grid this arm runs. Every later transition has sigma_cur <= sigma_guard, so both forms agree
    # there and only k=0 is affected.
    # WHICH FORM TO USE IS NOT A CORRECTNESS QUESTION -- IT IS A REPRODUCIBILITY ONE.
    #
    #   clamp_both        s = nl * sqrt(min(s,g) / (1 - min(s,g)))     jeeit18, and every collection
    #                                                                  in their tree (fs1, fsr1, ...)
    #   clamp_denominator s = nl * sqrt(s / max(1-s, 1-g))             RLinf transcribed literally;
    #                                                                  hj's own ppo_r1g8
    #
    # RLinf regularises only the singular factor: `sqrt((1 - timesteps) / where(timesteps == 0,
    # timesteps[1], timesteps))` leaves `1 - timesteps` (= sigma) alone, so `clamp_denominator` is
    # the faithful transcription. But re-scoring must reproduce the kernel that GENERATED the data,
    # not a better one: scoring a jeeit18 trace with `clamp_denominator` biases k=0's std by
    # sqrt(sigma_guard/sigma_cur) (2.4% on their shift=3.0/N=8 grid) and every log-ratio with it.
    # The two agree exactly for every transition with sigma_cur <= sigma_guard, i.e. everywhere
    # except k=0.
    if guard not in GUARD_FORMS:
        raise ValueError(f"guard must be one of {GUARD_FORMS}, got {guard!r}")
    if guard == "clamp_both":
        sig_s = min(sigma_cur, sigma_guard)
        if not (0.0 < sig_s < 1.0):
            raise ValueError(f"sigma for the noise factor must be in (0,1), got {sig_s}")
        num, den = sig_s, 1.0 - sig_s
    else:
        den = max(1.0 - sigma_cur, 1.0 - sigma_guard)
        if not (0.0 < den <= 1.0) or not (0.0 < sigma_cur <= 1.0):
            raise ValueError(
                f"flow-SDE noise factor needs sigma in (0,1] and a positive guarded denominator; "
                f"got sigma_cur={sigma_cur}, sigma_guard={sigma_guard}"
            )
        num = sigma_cur
    delta = sigma_cur - sigma_next
    s = noise_level * math.sqrt(num / den)
    x0_coeff = 1.0 - sigma_next
    eps_coeff = sigma_next - (s * s * delta) / (2.0 * sigma_cur)
    std = s * math.sqrt(max(delta, 0.0))
    # Only the transition landing on sigma_next == 0, which is exactly where `renorm` does not
    # apply (that marginal is a point mass), so the projection below cannot undo the floor.
    # NOT RECORDED IN THE TRACE -- re-scoring must be told the same value out of band or it scores
    # a different distribution. jeeit18's fs1/fsr1 used no floor (0.0); .w3fa.sh used 0.0645.
    if sigma_next <= 0.0 and terminal_std_floor > 0.0:
        std = max(std, terminal_std_floor)
    if renorm and sigma_next > 0.0:
        scale = math.hypot(eps_coeff, std)
        if scale > 0.0:
            f = sigma_next / scale
            eps_coeff *= f
            std *= f
    return x0_coeff, eps_coeff, std


def action_block_selector(condition_mask: torch.Tensor, dtype: torch.dtype,
                          real_action_dim: int | None = None,
                          pad_dim: int | None = None) -> torch.Tensor:
    """``1.0`` on the action latents, ``0.0`` on the video latents and on pinned entries.

    A Cosmos3 chain's un-pinned entries arrive as video-latent blocks followed by one action
    block, and the action block is last. Measured on today's traces, every transition:

        49 contiguous runs, 508,928 un-pinned elements of 572,352, split as
          48 runs x 10,560 = 506,880   99.60%   video latents
           1 run  x  2,048 =   2,048    0.40%   actions (32 chunk steps x 64 padded dims)

    Same rule as ``train_grpo_rollout.action_block_mask``, which derives it from the recorded
    ``logprob_mask``; here it comes from ``condition_mask`` because the sampler needs it *before*
    the mask exists. The boundary is recomputed per call rather than hardcoded, so a change in
    video resolution, chunk length or action padding moves the slice instead of silently
    selecting the wrong elements.

    Why the sampler cares. The flow SDE's cost scales with the dimension it perturbs: the
    Gaussian typical set is a shell of relative width ``1/sqrt(2d)``, which is 0.0991% over all
    508,928 un-pinned elements and 1.5625% over the 2,048 action elements -- 15.8x more room, and
    the same neighbourhood as pi05's ~736-element action latent (2.61%). RLinf and pi_RL noise an
    action latent; noising the whole Cosmos3 chain puts 99.6% of the perturbation into a video
    prediction the action head is conditioned on.
    """
    flat = condition_mask.reshape(-1)
    unpinned = flat < 0.5
    idx = unpinned.nonzero().flatten()
    if idx.numel() == 0:
        raise ValueError("condition_mask pins every entry -- no action block to select")
    breaks = (idx[1:] - idx[:-1] != 1).nonzero().flatten()
    start = int(idx[breaks[-1] + 1]) if breaks.numel() else int(idx[0])
    sel = torch.zeros_like(flat, dtype=dtype)
    sel[start:] = unpinned[start:].to(dtype)
    if real_action_dim is not None:
        # Narrow the action block from T x pad_dim to its first ``real_action_dim`` columns.
        #
        # WHY. The block is 32 x 64 but this embodiment's action is 8 wide; columns
        # 8..63 are padding. The MODEL keeps them at exactly zero and says so in five
        # places -- ``_prepare_inference_data`` zeroes the initial noise (:1886) and x0
        # (:1957), ``_get_velocity`` zeroes the velocity on every forward (:2280),
        # ``_add_noise_to_input`` zeroes the noised state (:1618), and the flow-matching
        # loss slices them off (flow_matching.py:71). Measured on traces_ppo_r3posBg8,
        # 40 chunks, every denoise_idx: the latent's padding is 0.000000 EXACTLY on the
        # step before this sampler runs. The invariant holds until we break it.
        #
        # Leaving them in costs two things and buys none:
        #   1. the SDE injects 0.056-0.092 there (measured), and because v[pad] == 0 the
        #      remaining deterministic steps PRESERVE it -- nothing cleans it up, so the
        #      model is fed off-distribution input for every step after the stochastic
        #      one (denoise_idx 0..2, ~70% of chunks).
        #   2. under ``reduction="mean"`` they add 1,792 to the denominator and exactly
        #      0 to the numerator -- mean[pad] is pinned to 0 under BOTH policies, so
        #      lp_new - lp_old is identically zero there. The chunk ratio is therefore
        #      divided by 8, which is why the PPO clip has never once engaged: measured
        #      0.000% of chunks outside [log 0.8, log 1.2] on every action-scope arm.
        #
        # ``pad_dim`` is derived from the block, never hardcoded, so a change in action
        # padding moves the slice instead of silently selecting the wrong columns.
        blk = idx[idx >= start]
        n = int(blk.numel())
        if pad_dim is None:
            raise ValueError("real_action_dim needs pad_dim to locate the columns")
        if n % pad_dim:
            raise ValueError(
                f"action block has {n} elements, not a multiple of pad_dim={pad_dim} -- "
                f"the row-major T x pad_dim layout this slice assumes does not hold")
        if not (0 < real_action_dim <= pad_dim):
            raise ValueError(f"real_action_dim must be in (0, {pad_dim}], got {real_action_dim}")
        keep = blk.reshape(n // pad_dim, pad_dim)[:, :real_action_dim].reshape(-1)
        sel = torch.zeros_like(flat, dtype=dtype)
        sel[keep] = 1
    return sel.reshape(condition_mask.shape)



def action_dim_scale_weights(condition_mask: torch.Tensor, dtype: torch.dtype,
                             real_action_dim: int | None, pad_dim: int | None,
                             dim_scale: "tuple[float, ...] | list[float] | None") -> torch.Tensor:
    """``dim_scale[d]`` on action column ``d``, ``1.0`` everywhere else.

    Multiplying the flow-SDE ``std`` by this gives a per-column noise scale while leaving the
    video latents and the padding exactly as they were. ``None`` returns ``None`` so callers can
    skip the multiply entirely and reproduce a pre-2026-09-05 chain byte-for-byte.

    ⚠ The block layout here MUST stay identical to :func:`action_block_selector` -- the last
    contiguous run of un-pinned entries, read row-major as ``T x pad_dim``. Two copies of that
    rule is exactly the shape of bug this module's history is made of, so this function derives
    ``keep`` with the same three lines rather than a second interpretation of the layout.
    """
    if dim_scale is None:
        return None
    if real_action_dim is None or pad_dim is None:
        raise ValueError("flow_sde_dim_scale needs real_action_dim and pad_dim: without the "
                         "column stride there is no way to say which entries a scale applies to")
    scale = tuple(float(x) for x in dim_scale)
    if len(scale) != int(real_action_dim):
        raise ValueError(f"flow_sde_dim_scale has {len(scale)} entries, "
                         f"real_action_dim is {real_action_dim}")
    if min(scale) <= 0.0:
        raise ValueError(f"flow_sde_dim_scale must be positive (a zero column has no density "
                         f"to score, and the log-prob would be -inf): {scale}")
    flat = condition_mask.reshape(-1)
    unpinned = flat < 0.5
    idx = unpinned.nonzero().flatten()
    if idx.numel() == 0:
        raise ValueError("condition_mask pins every entry -- no action block to scale")
    breaks = (idx[1:] - idx[:-1] != 1).nonzero().flatten()
    start = int(idx[breaks[-1] + 1]) if breaks.numel() else int(idx[0])
    blk = idx[idx >= start]
    n = int(blk.numel())
    if n % pad_dim:
        raise ValueError(
            f"action block has {n} elements, not a multiple of pad_dim={pad_dim} -- "
            f"the row-major T x pad_dim layout this scale assumes does not hold")
    w = torch.ones_like(flat, dtype=dtype)
    rows = blk.reshape(n // pad_dim, pad_dim)
    for d, s in enumerate(scale):
        w[rows[:, d]] = s
    return w.reshape(condition_mask.shape)


def padding_exclusion_selector(condition_mask: torch.Tensor, dtype: torch.dtype,
                               real_action_dim: int, pad_dim: int) -> torch.Tensor:
    """``1.0`` on every un-pinned element EXCEPT the action block's padding columns.

    This is FULL-scope noise minus the 1,792 elements the robot cannot see -- the video latents
    keep their perturbation, so the only difference from the historical ``noise_scope: full`` is
    that columns ``real_action_dim..pad_dim-1`` of each action row are held deterministic, exactly
    as the model itself holds them (``_get_velocity`` zeroes the velocity there on every forward,
    ``_prepare_inference_data`` zeroes the initial noise and x0, and the flow-matching loss slices
    them off, so they never received a pretraining signal).

    Deliberately a NOISE mask only. The recorded ``logprob_mask`` is left at full scope, so the
    action block stays one contiguous 2,048-element run and ``action_block_mask`` /
    ``real_action_mask`` narrow it the same way they always have. The padding then carries
    ``latent_next == mean`` exactly, so its log-density is the peak under BOTH policies and
    contributes nothing to the ratio -- and ``logprob_scope: action_real`` drops it anyway.
    """
    flat = condition_mask.reshape(-1)
    unpinned = flat < 0.5
    idx = unpinned.nonzero().flatten()
    if idx.numel() == 0:
        raise ValueError("condition_mask pins every entry -- no action block to locate")
    breaks = (idx[1:] - idx[:-1] != 1).nonzero().flatten()
    start = int(idx[breaks[-1] + 1]) if breaks.numel() else int(idx[0])
    blk = idx[idx >= start]
    n = int(blk.numel())
    if n % pad_dim:
        raise ValueError(
            f"action block has {n} elements, not a multiple of pad_dim={pad_dim} -- the "
            f"row-major T x pad_dim layout this slice assumes does not hold")
    if not (0 < real_action_dim <= pad_dim):
        raise ValueError(f"real_action_dim must be in (0, {pad_dim}], got {real_action_dim}")
    sel = unpinned.to(dtype).clone()
    drop = blk.reshape(n // pad_dim, pad_dim)[:, real_action_dim:].reshape(-1)
    sel[drop] = 0
    return sel.reshape(condition_mask.shape)

def gaussian_log_prob(value: torch.Tensor, mean: torch.Tensor, std: float | torch.Tensor) -> torch.Tensor:
    """Element-wise ``log N(value; mean, std**2)``, computed in float32.

    Args:
        value: Realized sample. ``[...]``
        mean: Distribution mean, broadcastable to ``value``. ``[...]``
        std: Scalar or broadcastable standard deviation. Must be > 0.

    Returns:
        Element-wise log-density with ``value``'s shape, dtype float32.
    """
    value_f = value.float()
    mean_f = mean.float()
    std_t = torch.as_tensor(std, dtype=torch.float32, device=value_f.device)
    z = (value_f - mean_f) / std_t
    return -0.5 * z * z - torch.log(std_t) - _LOG_SQRT_2PI


class TracingSDESampler(FixedStepSampler):
    """``FixedStepSampler`` that records each sample's chain and log-densities.

    Traces are captured only for the first call after :meth:`begin_capture`.
    ``generate_samples_from_batch`` may issue a second, throwaway sampler call to
    pad FSDP all-gathers on ranks with a short schedule; arming the capture
    explicitly keeps that dummy run from overwriting the real trace.

    Example:
        >>> sampler = TracingSDESampler(t_list=[1.0, 0.75, 0.5, 0.25])
        >>> sampler.begin_capture()
        >>> samples = model.generate_samples_from_batch(batch, sampler=sampler, guidance=3.0)
        >>> traces = sampler.take_traces()   # one ChainTrace per sample
    """

    def __init__(
        self,
        t_list: list[float],
        num_train_timesteps: float = 1000.0,
        noise_scale: float = 1.0,
        stochastic_last_k: int | None = None,
        eta: float | None = None,
        stochastic_step_index: int | None = None,
        flow_sde_noise_level: float | None = None,
        flow_sde_renorm: bool = False,
        flow_sde_action_only: bool = False,
        flow_sde_real_action_dim: int | None = None,
        flow_sde_action_pad_dim: int | None = None,
        flow_sde_dim_scale: tuple[float, ...] | None = None,
        flow_sde_terminal_std_floor: float = 0.0,
        flow_sde_guard: str = "clamp_both",
        sigma_guard: float | None = None,
    ) -> None:
        """
        Args:
            t_list: Sigma schedule to walk. ``0.0`` is appended if absent.
            num_train_timesteps: Scale converting sigma into a model timestep.
            noise_scale: Multiplier on the re-noising standard deviation.
                **Leave this at 1.0.** It reads like a temperature knob and is
                not one: the update ``x_next = (1-s)x0 + s*eps`` only lands on
                the flow-matching marginal ``x_t = (1-t)x0 + t*eps`` at full
                variance, so shrinking ``eps`` walks the latent off-distribution
                and the next velocity prediction degrades. Measured on
                ``Cosmos3-Nano-Policy-DROID`` (``_sampler_compare.py``), distance
                to a 35-step UniPC reference *rose* from 69% of action scale at
                ``1.0`` to ~110% at ``0.5`` and below. Exposed because rollouts
                and their re-scoring must agree on it, not as a tuning dial.
            stochastic_last_k: Inject fresh noise only on the final ``k`` transitions and
                follow the deterministic flow ODE before that. ``None`` (default) is the
                original all-stochastic behaviour.

                ``0`` makes every transition deterministic -- a pure fixed-step Euler walk
                down the flow ODE. That chain carries **no density at all**, so it cannot
                supply a policy gradient and ``take_traces()`` returns an all-zero
                ``logprob_mask``. It exists for *evaluation*: measuring a policy without
                the exploration noise its rollouts were sampled with, which is what pi's
                ``eval_action_model._predict_eval`` does. Combining it with ``eta`` is
                rejected, since ``eta`` would re-introduce noise on every step.

                This exists because all-stochastic is unusable on
                ``Cosmos3-Nano-Policy-DROID``: every step re-noises, so error accumulates
                with step count instead of shrinking -- distance to a 35-step UniPC
                reference is 76% of action scale at 4 steps, bottoms at 69% at 8, and
                *rises* again to 80% at 35. Closed loop that reads as 5/45 = 11% task
                success against 29/30 = 97% for the deployed UniPC(4) sampler. Restricting
                noise to the tail keeps the trajectory on the accurate deterministic path
                and still leaves ``k`` transitions carrying a density, which is all a
                policy gradient needs.
            stochastic_step_index: Make *exactly one* transition stochastic -- the one at
                this index -- and walk the deterministic flow ODE for every other. The
                chain then carries a density at a single step, so that step's density
                **is** the chunk's density and a rollout-level importance ratio is exact
                rather than a per-transition stand-in.

                This is the pi/RLinf contract (``rl_action_model.default_forward``: one
                ``chosen`` index per rollout, ``flow_ode`` elsewhere), and it is what
                ``train_grpo_rollout.py`` expects. Mutually exclusive with
                ``stochastic_last_k``; combine with ``eta`` to control how much noise that
                one step injects.
            flow_sde_noise_level: Serve the Euler-Maruyama flow SDE instead of DDIM-eta or full
                re-noise, at this temperature. See :func:`flow_sde_moments` for the kernel and for
                what it buys: it is the only one of the three whose noise is scaled by the CURRENT
                sigma, so it is the only one under which the schedule's final transition
                (``sigma_next == 0``) carries a density. Combined with ``stochastic_step_index``
                that final transition becomes a legal choice, which is the whole point -- under the
                other two kernels 41.7% of the denoising path at shift=5.0/num_steps=8 is invisible
                to the policy gradient.

                Mutually exclusive with ``eta``: they are different kernels, not different
                strengths of one, and full re-noise is not a member of the EM family at any
                temperature (its ``eps_coeff`` is 0, which would need ``sigma_next = 2 sigma``).
                Like ``eta`` it is NOT multiplied by ``noise_scale`` -- it is itself the
                temperature.
            sigma_guard: Substitute for ``sigma_cur`` in the noise factor when the schedule starts
                at exactly 1.0, where ``sqrt(sigma/(1-sigma))`` diverges. Defaults to
                ``t_list[1]``, which is RLinf's choice (Flow-GRPO takes ``sigma_max`` instead --
                different substitute, same purpose). Only read when ``flow_sde_noise_level`` is set.

        Raises:
            ValueError: If ``noise_scale`` is not positive -- a zero-temperature
                chain has no density and cannot supply a policy gradient -- or if
                ``stochastic_step_index`` is negative or set together with
                ``stochastic_last_k``.
        """
        if noise_scale <= 0.0:
            raise ValueError(f"noise_scale must be > 0, got {noise_scale}")
        if stochastic_step_index is not None:
            if stochastic_step_index < 0:
                raise ValueError(f"stochastic_step_index must be >= 0, got {stochastic_step_index}")
            if stochastic_last_k is not None:
                raise ValueError(
                    "stochastic_step_index and stochastic_last_k both select which transitions "
                    "carry noise; pass at most one"
                )
        if stochastic_last_k is not None and stochastic_last_k < 0:
            raise ValueError(f"stochastic_last_k must be >= 0 or None, got {stochastic_last_k}")
        if stochastic_last_k == 0 and eta is not None:
            raise ValueError(
                "stochastic_last_k=0 asks for a fully deterministic chain but eta re-noises every "
                "transition; pass eta=None for the deterministic evaluation sampler"
            )
        if eta is not None and not (0.0 < eta <= 1.0):
            raise ValueError(
                f"eta must be in (0, 1] or None, got {eta}; eta=0 is deterministic DDIM and "
                "has no density to differentiate"
            )
        if flow_sde_noise_level is not None:
            if eta is not None:
                raise ValueError(
                    "eta and flow_sde_noise_level select different kernels (DDIM-eta vs "
                    "Euler-Maruyama flow SDE), not different strengths of one; pass at most one"
                )
            if flow_sde_noise_level <= 0.0:
                raise ValueError(
                    f"flow_sde_noise_level must be > 0, got {flow_sde_noise_level}; at 0 the "
                    "kernel is the deterministic Euler flow ODE and carries no density"
                )
            if stochastic_last_k == 0:
                raise ValueError(
                    "stochastic_last_k=0 asks for a fully deterministic chain but "
                    "flow_sde_noise_level re-noises; pass one or the other"
                )
        super().__init__(t_list=t_list, sample_type="sde", num_train_timesteps=num_train_timesteps)
        self.noise_scale = noise_scale
        self.stochastic_last_k = stochastic_last_k
        self.eta = eta
        self.stochastic_step_index = stochastic_step_index
        self.flow_sde_noise_level = flow_sde_noise_level
        self.flow_sde_terminal_std_floor = float(flow_sde_terminal_std_floor)
        self.flow_sde_guard = str(flow_sde_guard)
        self.flow_sde_renorm = bool(flow_sde_renorm)
        self.flow_sde_action_only = bool(flow_sde_action_only)
        # None (default) reproduces every pre-2026-08-30 chain byte-for-byte: the noise and
        # the scored mask cover the full T x pad_dim action block, padding included.
        self.flow_sde_real_action_dim = (
            int(flow_sde_real_action_dim) if flow_sde_real_action_dim is not None else None)
        self.flow_sde_action_pad_dim = (
            int(flow_sde_action_pad_dim) if flow_sde_action_pad_dim is not None else None)
        if self.flow_sde_real_action_dim is not None and self.flow_sde_action_pad_dim is None:
            raise ValueError("flow_sde_real_action_dim needs flow_sde_action_pad_dim")
        # Validated here, not at first use: a bad vector must fail before the 90-second model
        # build and the collection it would silently mis-score.
        self.flow_sde_dim_scale = (
            tuple(float(x) for x in flow_sde_dim_scale) if flow_sde_dim_scale is not None else None)
        if self.flow_sde_dim_scale is not None:
            if self.flow_sde_real_action_dim is None:
                raise ValueError("flow_sde_dim_scale needs flow_sde_real_action_dim")
            if len(self.flow_sde_dim_scale) != self.flow_sde_real_action_dim:
                raise ValueError(
                    f"flow_sde_dim_scale has {len(self.flow_sde_dim_scale)} entries, "
                    f"flow_sde_real_action_dim is {self.flow_sde_real_action_dim}")
        # t_list[1] is RLinf's substitute. Taken after super().__init__ because that is what
        # appends the terminal 0.0 and fixes the schedule this sampler actually walks.
        self._sigma_guard = float(sigma_guard) if sigma_guard is not None else float(self.t_list[1])
        if stochastic_step_index is not None:
            num_transitions = len(self.t_list) - 1
            if stochastic_step_index >= num_transitions:
                raise ValueError(
                    f"stochastic_step_index {stochastic_step_index} out of range for "
                    f"{num_transitions} transitions"
                )
            if self.t_list[stochastic_step_index + 1] <= 0.0 and flow_sde_noise_level is None:
                raise ValueError(
                    f"stochastic_step_index {stochastic_step_index} lands on sigma=0: that "
                    "transition is a deterministic hand-off and carries no density, so the "
                    "chain would have no density at all. Under flow_sde_noise_level it IS legal "
                    "-- that kernel's std comes from the current sigma, not the next one"
                )
        self._traces: list[ChainTrace] | None = None
        self._armed = False

    def begin_capture(self) -> None:
        """Arm tracing for the next call and drop any previously held trace."""
        self._traces = None
        self._armed = True

    def take_traces(self) -> list[ChainTrace]:
        """Return the captured traces and disarm.

        Returns:
            One :class:`ChainTrace` per sample, in the order the samples were
            passed in.

        Raises:
            RuntimeError: If no trace was captured since :meth:`begin_capture`.
        """
        if self._traces is None:
            raise RuntimeError("No chain captured -- call begin_capture() before sampling.")
        traces = self._traces
        self._traces = None
        self._armed = False
        return traces

    def __call__(
        self,
        velocity_fn,
        noise: torch.Tensor | list[torch.Tensor],
        num_steps: int | None = None,
        shift: float | None = None,
        seed: int | list[int] | None = None,
        condition_reference: torch.Tensor | list[torch.Tensor] | None = None,
        condition_mask: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Run the fixed-step SDE loop, recording the chain when armed.

        The sampling math is identical to :class:`FixedStepSampler` -- including
        the ``torch.manual_seed(seed + step_idx)`` convention -- so for a given
        ``t_list`` and ``seed`` this returns bit-identical latents.

        Args as in :class:`FixedStepSampler`; ``num_steps`` and ``shift`` are
        ignored because ``t_list`` defines the schedule.

        Returns:
            Denoised sample(s), matching ``noise``'s container type.
        """
        assert (condition_reference is None) == (condition_mask is None), (
            "condition_reference and condition_mask must be both set or both None"
        )
        is_batched = isinstance(noise, list)
        if is_batched:
            if seed is None:
                seed = [None] * len(noise)
            assert isinstance(seed, list), "seed must be a list when noise is a list"
            if condition_reference is None:
                condition_reference = [None] * len(noise)
                condition_mask = [None] * len(noise)
            else:
                assert isinstance(condition_reference, list), "condition_reference must be a list when noise is a list"
                assert isinstance(condition_mask, list), "condition_mask must be a list when noise is a list"
        else:
            assert not isinstance(seed, list), "seed must not be a list when noise is a tensor"
            assert not isinstance(condition_reference, list), (
                "condition_reference must not be a list when noise is a tensor"
            )
            assert not isinstance(condition_mask, list), "condition_mask must not be a list when noise is a tensor"

        capturing = self._armed
        device = noise[0].device if is_batched else noise.device
        t_list = self.t_list
        # Chains are recorded per sample; each entry collects that sample's
        # latents (chain) and realized transition densities (log_probs).
        num_samples = len(noise) if is_batched else 1
        chains: list[list[torch.Tensor]] = [[] for _ in range(num_samples)]
        log_probs: list[list[torch.Tensor]] = [[] for _ in range(num_samples)]
        masks: list[list[torch.Tensor]] = [[] for _ in range(num_samples)]

        if capturing:
            initial = noise if is_batched else [noise]
            for sample_idx, latent_0 in enumerate(initial):
                chains[sample_idx].append(latent_0.detach().clone())

        latent = noise

        num_transitions = len(t_list) - 1
        for step_idx, (sigma_cur, sigma_next) in enumerate(zip(t_list[:-1], t_list[1:])):
            timestep = torch.tensor(sigma_cur * self.num_train_timesteps, device=device)
            v_pred = velocity_fn(latent, timestep.reshape(1, 1))
            # Only the final ``stochastic_last_k`` transitions inject fresh noise; the rest
            # follow the deterministic ODE. ``None`` keeps every step stochastic (the
            # original behaviour).
            stochastic_here = (
                self.stochastic_last_k is None or step_idx >= num_transitions - self.stochastic_last_k
            )
            # pi/RLinf mode: exactly one transition carries noise and every other follows the
            # flow ODE. Kept as a separate flag rather than folded into ``stochastic_here``
            # because ``eta`` currently overrides ``stochastic_last_k`` (the eta branch is
            # tested first below), and that precedence must not change for existing runs --
            # every collection so far passes eta with stochastic_last_k unset.
            deterministic_here = self.stochastic_step_index is not None and step_idx != self.stochastic_step_index
            # Whether the EM flow-SDE kernel owns this transition. Kept as one expression because
            # the update branch and the capture gate must agree exactly: a transition that is
            # stepped stochastically but not captured silently drops its density, and one captured
            # but stepped deterministically records a density that no draw produced.
            em_here = (
                self.flow_sde_noise_level is not None and not deterministic_here and stochastic_here
            )

            def _sde_step(
                seed: int | None,
                latent: torch.Tensor,
                v_pred: torch.Tensor,
                condition_reference: torch.Tensor | None,
                condition_mask: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
                x0_pred = latent - sigma_cur * v_pred  # [...,D]

                # The stochastic branch is a Gaussian with these moments; the
                # sigma_next == 0 branch is a deterministic hand-off.
                mean = (1.0 - sigma_next) * x0_pred  # [...,D]
                std = sigma_next * self.noise_scale
                em_sel = None   # set by the EM branch when the noise is confined to the actions
                dim_w = None    # per-column noise weights; set with em_sel, used by BOTH the
                                # draw and the recorded log-prob -- see below
                # Euler-Maruyama flow SDE. FIRST in the chain on purpose: every branch below is
                # gated on sigma_next > 0, and this kernel's std is built from the CURRENT sigma,
                # so the terminal transition is exactly the one it exists to make trainable.
                # Everything else about the walk -- which transition is stochastic, how it is
                # drawn, the seeding -- is unchanged.
                if em_here:
                    x0_c, eps_c, em_std = flow_sde_moments(
                        sigma_cur, sigma_next, self.flow_sde_noise_level, self._sigma_guard,
                        renorm=self.flow_sde_renorm,
                        terminal_std_floor=self.flow_sde_terminal_std_floor,
                        guard=self.flow_sde_guard,
                    )
                    # Same implied-noise identity the eta branch uses: eps_implied = x + (1-s) v.
                    eps_implied = (latent - (1.0 - sigma_cur) * x0_pred) / max(sigma_cur, 1e-8)
                    mean = x0_c * x0_pred + eps_c * eps_implied  # [...,D]
                    std = em_std
                    if self.flow_sde_action_only:
                        # Confine the SDE to the action latents; the video latents take the
                        # deterministic Euler step, byte-identical to the flow_ode branches below.
                        # This is RLinf's and pi_RL's actual contract -- they noise an action
                        # latent -- and on this model it is the difference between perturbing 2,048
                        # dimensions and 508,928, of which 99.6% is a video prediction the action
                        # head is conditioned on. See action_block_selector.
                        if condition_mask is None:
                            raise ValueError(
                                "flow_sde_action_only needs condition_mask to locate the action "
                                "block; without it the noise would cover the whole chain"
                            )
                        em_sel = action_block_selector(
                            condition_mask.to(device=x0_pred.device), x0_pred.dtype,
                            real_action_dim=self.flow_sde_real_action_dim,
                            pad_dim=self.flow_sde_action_pad_dim,
                        )  # [...,D]
                        ode_next = latent + (sigma_next - sigma_cur) * v_pred  # [...,D]
                        mean = em_sel * mean + (1.0 - em_sel) * ode_next  # [...,D]
                    # FULL-scope noise with the action padding held out. em_sel stays None --
                    # the video latents take the SDE step exactly as before and the recorded
                    # logprob_mask stays full, so the action block remains ONE contiguous 2,048
                    # run for action_block_mask / real_action_mask to narrow. Only the noise
                    # changes: columns raw..pad-1 get eps == 0, so latent_next == mean there,
                    # which is what the model has always assumed (it zeroes the velocity on those
                    # columns on every forward and never trained them).
                    eps_sel = em_sel
                    if eps_sel is None and self.flow_sde_real_action_dim is not None:
                        eps_sel = padding_exclusion_selector(
                            condition_mask.to(device=x0_pred.device), x0_pred.dtype,
                            self.flow_sde_real_action_dim, self.flow_sde_action_pad_dim)
                    if std > 0:
                        if seed is not None:
                            torch.manual_seed(seed + step_idx)
                        eps_em = torch.randn_like(x0_pred)  # [...,D]
                        # Draw the full tensor and mask, rather than drawing only the block: the
                        # RNG stream then depends on the shape alone, so a chain stays reproducible
                        # from (seed, step_idx) whether or not the noise is confined.
                        if eps_sel is not None:
                            eps_em = eps_em * eps_sel
                        # Per-column noise scale. Applied to eps rather than to std so the
                        # scalar std stays exactly what flow_sde_moments returned -- the scorer
                        # multiplies the same weights into its std and the two agree by
                        # construction, which is what the ratio==1 gate checks.
                        if self.flow_sde_dim_scale is not None:
                            dim_w = action_dim_scale_weights(
                                condition_mask.to(device=x0_pred.device), x0_pred.dtype,
                                self.flow_sde_real_action_dim, self.flow_sde_action_pad_dim,
                                self.flow_sde_dim_scale)
                            eps_em = eps_em * dim_w
                        latent_next = mean + std * eps_em  # [...,D]
                    else:
                        latent_next = mean  # [...,D]
                elif sigma_next <= 0:
                    latent_next = x0_pred  # [...,D]
                elif deterministic_here:
                    # Same Euler-on-the-flow-ODE update as the ``not stochastic_here`` branch
                    # below; see its comment for why this is not ``mean``.
                    latent_next = latent + (sigma_next - sigma_cur) * v_pred  # [...,D]
                elif self.eta is not None:
                    # DDIM-eta step. The base FixedStepSampler re-noises with a COMPLETELY
                    # fresh eps every step, discarding the noise realization the current
                    # latent already carries. Its own docstring says it is built for
                    # "DMD2-distilled student models" and is "incompatible with multi-step
                    # solvers (UniPC, EDM)" -- which is exactly what this policy is served
                    # with, and it shows: full re-noise measured 11% task success against
                    # 97% for the deployed UniPC(4).
                    #
                    # Keeping the implied noise and swapping only a fraction stays on the
                    # flow-matching marginal x_s = (1-s) x0 + s eps for ANY sigma_a:
                    #     eps_implied = (x_cur - (1-s_cur) x0_pred) / s_cur
                    #     sigma_a     = eta * s_next
                    #     x_next      = (1-s_next) x0 + sqrt(s_next^2 - sigma_a^2) eps_implied
                    #                   + sigma_a * eps_fresh
                    # eta=1 reproduces the full re-noise; eta=0 is deterministic DDIM. A
                    # small eta gives every transition a density while barely moving the
                    # trajectory, which is what a policy gradient needs.
                    sigma_a = self.eta * sigma_next
                    eps_implied = (latent - (1.0 - sigma_cur) * x0_pred) / max(sigma_cur, 1e-8)  # [...,D]
                    keep = math.sqrt(max(sigma_next**2 - sigma_a**2, 0.0))
                    mean = (1.0 - sigma_next) * x0_pred + keep * eps_implied  # [...,D]
                    std = sigma_a
                    if std > 0:
                        if seed is not None:
                            torch.manual_seed(seed + step_idx)
                        latent_next = mean + std * torch.randn_like(x0_pred)  # [...,D]
                    else:
                        latent_next = mean  # [...,D]
                elif not stochastic_here:
                    # Deterministic ODE step, used for every step outside the last
                    # ``stochastic_last_k``. This is Euler on the flow ODE and keeps the
                    # noise direction the current latent already implies, so the latent
                    # stays on the flow-matching marginal:
                    #     x_next = x + (s_next - s_cur) v = (1-s_next) x0 + s_next eps
                    # Note this is NOT ``mean``: dropping the noise term entirely (what
                    # ``noise_scale -> 0`` does) walks off that marginal, which is why
                    # shrinking noise_scale measured *worse*, not more deterministic
                    # (MAE 0.635 at 1.0 vs ~1.01 at 0.5, _sampler_compare.py).
                    latent_next = latent + (sigma_next - sigma_cur) * v_pred  # [...,D]
                else:
                    if seed is not None:
                        torch.manual_seed(seed + step_idx)
                    eps_fresh = torch.randn_like(x0_pred)  # [...,D]
                    latent_next = mean + std * eps_fresh  # [...,D]

                step_log_prob: torch.Tensor | None = None
                step_mask: torch.Tensor | None = None
                if capturing:
                    # `em_here and std > 0` rather than `sigma_next > 0`: under the EM kernel the
                    # terminal transition is exactly the one that must be scored.
                    if (em_here and std > 0) or (
                        not em_here
                        and sigma_next > 0
                        and not deterministic_here
                        and (self.eta is not None or stochastic_here)
                    ):
                        # The RECORDED density must be the one the sample came from. With a
                        # per-column scale the draw is N(mean, (std*w)^2), so scoring it here at
                        # N(mean, std^2) writes old_log_probs of a distribution nothing sampled --
                        # measured 2026-09-05: the ratio==1 gate read worst 2.890e-01 against a
                        # 4.0e-02 tolerance, which is exactly this and nothing else.
                        step_log_prob = gaussian_log_prob(
                            latent_next, mean, std if dim_w is None else std * dim_w)  # [...,D]
                        # Confined noise means the video entries took a deterministic step, so they
                        # carry no policy decision and must not enter the ratio -- the same reason
                        # pinned entries are dropped below.
                        step_mask = (
                            em_sel.to(step_log_prob.dtype)
                            if (em_here and self.flow_sde_action_only and em_sel is not None)
                            else torch.ones_like(step_log_prob)
                        )  # [...,D]
                    else:
                        step_log_prob = torch.zeros_like(latent_next, dtype=torch.float32)  # [...,D]
                        step_mask = torch.zeros_like(step_log_prob)  # [...,D]

                if condition_reference is not None:
                    assert condition_mask is not None, "condition_mask is required when condition_reference is set"
                    condition_reference = condition_reference.to(
                        dtype=latent_next.dtype, device=latent_next.device
                    )  # [...,D]
                    condition_mask = condition_mask.to(dtype=latent_next.dtype, device=latent_next.device)  # [...,D]
                    latent_next = condition_mask * condition_reference + (1.0 - condition_mask) * latent_next
                    if step_mask is not None:
                        # Pinned entries are overwritten, so their transition
                        # carries no policy decision and must not enter the ratio.
                        step_mask = step_mask * (1.0 - condition_mask.float())
                return latent_next, step_log_prob, step_mask

            stepped = run_multiseed(
                _sde_step,
                seed=seed,
                latent=latent,
                v_pred=v_pred,
                condition_reference=condition_reference,
                condition_mask=condition_mask,
            )
            if is_batched:
                latent, step_log_probs, step_masks = stepped
            else:
                latent_single, log_prob_single, mask_single = stepped
                latent = latent_single
                step_log_probs = [log_prob_single]
                step_masks = [mask_single]

            if capturing:
                latents_now = latent if is_batched else [latent]
                for sample_idx in range(num_samples):
                    chains[sample_idx].append(latents_now[sample_idx].detach().clone())
                    log_probs[sample_idx].append(step_log_probs[sample_idx].detach())
                    masks[sample_idx].append(step_masks[sample_idx].detach())

        if capturing:
            sigmas = torch.tensor(t_list, dtype=torch.float32)
            self._traces = [
                ChainTrace(
                    chain=torch.stack(chains[sample_idx], dim=0),
                    log_probs=torch.stack(log_probs[sample_idx], dim=0),
                    logprob_mask=torch.stack(masks[sample_idx], dim=0),
                    sigmas=sigmas,
                    noise_scale=self.noise_scale,
                    denoise_idx=self.stochastic_step_index,
                    flow_sde_noise_level=self.flow_sde_noise_level,
                    flow_sde_renorm=self.flow_sde_renorm,
                    flow_sde_action_only=self.flow_sde_action_only,
                    flow_sde_real_action_dim=self.flow_sde_real_action_dim,
                    flow_sde_action_pad_dim=self.flow_sde_action_pad_dim,
                    flow_sde_dim_scale=self.flow_sde_dim_scale,
                )
                for sample_idx in range(num_samples)
            ]
            self._armed = False

        return latent
