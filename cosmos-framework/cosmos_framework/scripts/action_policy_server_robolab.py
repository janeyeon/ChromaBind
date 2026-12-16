# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""WebSocket inference server for RoboLab/openpi-style Action policy serving.

The server uses OpenPI's WebsocketPolicyServer and speaks its msgpack+NumPy protocol:

- on connection, it sends an empty metadata dict;
- each client message is an observation dict;
- each response is a dict with ``action`` and, when enabled, ``video``.

Example:

  PYTHONPATH=. python -m cosmos_framework.scripts.action_policy_server_robolab \
    --checkpoint-path nvidia/Cosmos3-Nano-Policy-DROID \
    --port 8000
"""

# Initialize the script runtime before any cosmos-framework imports, mirroring
# the LIBERO server.  The shared helpers below (single-rank distributed init,
# local IP discovery, frozen-config EMA disable) live in
# ``action_policy_server_utils`` so this module doesn't have to import from
# the sibling LIBERO server just to share runtime utilities.
from cosmos_framework.inference.common.init import init_script

init_script()

import atexit
import json
import os as _os
import os
import queue
import random
import re
import signal
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pydantic
import torch
import torch.nn.functional as F
import tyro

from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import (
    build_abs_pose_from_components,
    convert_rotation,
    pose_abs_to_rel,
    pose_rel_to_abs,
)
from cosmos_framework.data.generator.action.transforms import ActionTransformPipeline
from cosmos_framework.data.generator.joint_dataloader import IterativeJointDataLoader
from cosmos_framework.inference.args import OmniSetupArgs, OmniSetupOverrides
from cosmos_framework.inference.common.args import ConfigFileType, ConfigOverrides, tyro_cli
from cosmos_framework.inference.common.config import deserialize_config, deserialize_config_dict, load_config
from cosmos_framework.inference.common.init import init_output_dir
from cosmos_framework.inference.inference import OmniInference
from cosmos_framework.scripts.action_policy_server_utils import (
    DEFAULT_FALLBACK_OUTPUT_DIR,
    disable_runtime_ema_for_frozen_config,
    get_local_ip,
    maybe_init_distributed,
)
from cosmos_framework.utils import log
from cosmos_framework.utils.checkpoint_db import CheckpointDirHf
from cosmos_framework.utils.lazy_config import instantiate

_DEFAULT_DROID_POLICY_CHECKPOINT = "nvidia/Cosmos3-Nano-Policy-DROID"
_DEFAULT_CONDITIONING_FPS = 15.0
_DEFAULT_ACTION_CHUNK_SIZE = 32
_DEFAULT_IMAGE_HEIGHT = 540
_DEFAULT_IMAGE_WIDTH = 640
_DEFAULT_ACTION_DIM = 8
_DEFAULT_ROBOLAB_OUTPUT_DIR = DEFAULT_FALLBACK_OUTPUT_DIR / "robolab"
_CONCAT_VIEW_DESCRIPTION = (
    "The top row is from the wrist-mounted camera. "
    "The bottom row contains two horizontally concatenated third-person perspective views of the scene from opposite "
    "sides, with the robot visible."
)
_DEFAULT_HF_REVISION = "main"
_ROBOLAB_POLICY_HF_REPOSITORIES = {
    "Cosmos3-Nano-Policy-DROID": "nvidia/Cosmos3-Nano-Policy-DROID",
    "nvidia/Cosmos3-Nano-Policy-DROID": "nvidia/Cosmos3-Nano-Policy-DROID",
    "Cosmos3-Edge-Policy-DROID": "nvidia/Cosmos3-Edge-Policy-DROID",
    "nvidia/Cosmos3-Edge-Policy-DROID": "nvidia/Cosmos3-Edge-Policy-DROID",
}

ActionSpace = Literal["joint_pos", "midtrain"]


def _load_checkpoint_metadata(checkpoint_path: str) -> dict[str, Any] | None:
    if "://" in checkpoint_path:
        return None
    checkpoint_dir = Path(checkpoint_path).expanduser().absolute()
    if (checkpoint_dir / "model").is_dir():
        checkpoint_dir = checkpoint_dir / "model"
    metadata_path = checkpoint_dir / "checkpoint.json"
    if not metadata_path.exists():
        return None
    return deserialize_config_dict(metadata_path)


def _load_training_config_from_metadata(metadata: dict[str, Any]) -> Any | None:
    config_file = metadata.get("config_file")
    if not isinstance(config_file, str) or not config_file:
        return None
    config_overrides = ConfigOverrides(
        config_file=config_file,
        experiment=str(metadata.get("experiment", "")),
        experiment_overrides=list(metadata.get("experiment_overrides", [])),
    )
    config_args = config_overrides.build_config()
    if config_args.config_file_type == ConfigFileType.MODULE:
        return load_config(config_args.config_file, config_args.experiment, overrides=config_args.experiment_overrides)
    return deserialize_config(Path(config_args.config_file))


def _load_training_config(setup_args: OmniSetupArgs, checkpoint_path: str) -> Any | None:
    metadata = _load_checkpoint_metadata(checkpoint_path)
    if metadata is not None:
        try:
            config = _load_training_config_from_metadata(metadata)
        except Exception as exc:
            log.warning(f"[robolab-policy-server] could not load checkpoint metadata config for transforms: {exc}")
            config = None
        if config is not None:
            return config

    if setup_args.config_file_type == ConfigFileType.MODULE and not setup_args.experiment:
        return None

    try:
        return setup_args.load_config()
    except Exception as exc:
        log.warning(f"[robolab-policy-server] could not load training config for transforms: {exc}")
        return None


def _resolve_checkpoint_path(checkpoint_path: str, *, hf_revision: str) -> str:
    if Path(checkpoint_path).expanduser().exists():
        return checkpoint_path

    repository = _ROBOLAB_POLICY_HF_REPOSITORIES.get(checkpoint_path)
    if repository is None:
        return checkpoint_path

    log.info(
        f"[robolab-policy-server] downloading consolidated checkpoint from Hugging Face: "
        f"repository={repository!r} revision={hf_revision!r}"
    )
    return CheckpointDirHf(repository=repository, revision=hf_revision).download()


def _validate_checkpoint(checkpoint_path: str, *, allow_dcp_checkpoint: bool) -> None:
    if checkpoint_path in OmniSetupOverrides.CHECKPOINTS:
        return
    if "://" in checkpoint_path:
        if allow_dcp_checkpoint:
            return
        raise ValueError(
            "RoboLab OSS serving expects a consolidated local safetensors checkpoint directory, not a DCP path. "
            "Run cosmos_framework.scripts.export_model first and pass the exported model directory, or pass "
            "--allow-dcp-checkpoint to opt into direct DCP loading."
        )

    checkpoint_dir = Path(checkpoint_path).expanduser().absolute()
    if (checkpoint_dir / "model").is_dir():
        checkpoint_dir = checkpoint_dir / "model"
    if any(checkpoint_dir.glob("*.distcp")):
        if allow_dcp_checkpoint:
            return
        raise ValueError(
            "RoboLab OSS serving expects a consolidated safetensors checkpoint, but found a DCP checkpoint. "
            "Run cosmos_framework.scripts.export_model first and pass the exported model directory, or pass "
            "--allow-dcp-checkpoint to opt into direct DCP loading."
        )
    has_config = (checkpoint_dir / "config.json").exists()
    has_consolidated_safetensors = any(checkpoint_dir.glob("*.safetensors"))
    has_diffusers_safetensors_index = (checkpoint_dir / "model.safetensors.index.json").exists()
    if (
        not checkpoint_dir.is_dir()
        or not has_config
        or not (has_consolidated_safetensors or has_diffusers_safetensors_index)
    ):
        raise ValueError(f"Invalid safetensors checkpoint directory: {checkpoint_dir}")


def _ensure_rgb_uint8_image(value: Any, key: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{key!r} must have shape [H,W,3], got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _ensure_2d_float_array(value: Any, key: str, width: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"{key!r} must have shape [T,D] or [D], got {array.shape}")
    if width is not None and array.shape[-1] != width:
        raise ValueError(f"{key!r} must have width {width}, got {array.shape[-1]}")
    return np.ascontiguousarray(array)


def _ensure_gripper_array(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[-1] != 1:
        raise ValueError(f"'observation/gripper_position' must have shape [T,1], [T], or scalar, got {array.shape}")
    return np.ascontiguousarray(array)


def _resize_rgb_uint8(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()  # [1,3,H,W]
    resized = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)  # [1,3,H2,W2]
    return resized.squeeze(0).permute(1, 2, 0).numpy().astype(np.uint8)  # [H2,W2,3]


def _compose_roboarena_views(obs: dict[str, Any]) -> np.ndarray | None:
    if not all(key in obs for key in ('observation/wrist_image_left', 'observation/exterior_image_1_left', 'observation/exterior_image_2_left')):
        return None
    wrist = _ensure_rgb_uint8_image(obs["observation/wrist_image_left"], "observation/wrist_image_left")
    left_raw = _ensure_rgb_uint8_image(obs["observation/exterior_image_1_left"], "observation/exterior_image_1_left")
    right_raw = _ensure_rgb_uint8_image(obs["observation/exterior_image_2_left"], "observation/exterior_image_2_left")
    half_h, half_w = wrist.shape[0] // 2, wrist.shape[1] // 2
    left = _resize_rgb_uint8(left_raw, (half_h, half_w))
    right = _resize_rgb_uint8(right_raw, (half_h, half_w))
    return np.concatenate([wrist, np.concatenate([left, right], axis=1)], axis=0)


def _extract_observation_image(obs: dict[str, Any]) -> np.ndarray:
    if "observation/image" in obs:
        return _ensure_rgb_uint8_image(obs["observation/image"], "observation/image")
    image = _compose_roboarena_views(obs)
    if image is not None:
        return image
    raise ValueError("Observation must contain 'observation/image' or RoBoArena wrist/exterior image keys")


def _build_data_batch_from_sample(sample: dict[str, Any]) -> dict[str, Any]:
    data_batch: dict[str, Any] = {}
    for key, value in sample.items():
        if key in IterativeJointDataLoader._MULTI_ITEM_KEYS:
            data_batch[key] = [[value]]
        elif isinstance(value, torch.Tensor):
            data_batch[key] = [value.unsqueeze(0)]  # value: [...], batch item: [1,...]
        else:
            data_batch[key] = [value]
    return data_batch


def _build_data_batch_from_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """B개 샘플을 배치 1개로 쌓는다 — _build_data_batch_from_sample 의 B>1 판.

    khy5630 2026-10-14: 클라이언트(policies/cosmos3/client.py)는 재계획이 겹친 env 들을
    {"opsd_batch": [req, ...]} 로 묶어 보내는데 **서버에 수신 코드가 없어** 조용히 직렬로
    되돌아가고 있었다. env 24개면 청크마다 추론 24회(4디노이즈 x CFG2 = VLM 전방 8회씩)라
    평가 벽시계를 지배한다. 모델은 B>1 을 네이티브로 받으므로(seed 가 "one per sample")
    여기서 쌓아 한 번에 돌린다.
    """
    out: dict[str, Any] = {}
    for key in samples[0]:
        vals = [sm[key] for sm in samples]
        if key in IterativeJointDataLoader._MULTI_ITEM_KEYS:
            out[key] = [[v] for v in vals]
        elif isinstance(vals[0], torch.Tensor):
            out[key] = [v.unsqueeze(0) for v in vals]
        else:
            out[key] = list(vals)
    return out


def _load_openpi_websocket_policy_server() -> type[Any]:
    try:
        from openpi_server.websocket_policy_server import WebsocketPolicyServer
    except ModuleNotFoundError:
        try:
            from openpi.serving.websocket_policy_server import WebsocketPolicyServer
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "RoboLab WebSocket serving uses OpenPI's WebsocketPolicyServer. Install it with "
                "`uv sync --all-extras --group=cu130-train --group=policy-server`, "
                "or install the full Physical-Intelligence/openpi package."
            ) from exc
    return WebsocketPolicyServer


class _DummyDataset(torch.utils.data.IterableDataset):
    def __iter__(self) -> Any:
        return iter(())


@dataclass(frozen=True)
class RobolabPolicyConfig:
    checkpoint_path: str
    domain_name: str
    decode_video: bool
    seed: int
    deterministic_seed: bool
    guidance: float
    num_steps: int
    shift: float
    conditioning_fps: float
    resolution: str | None
    action_chunk_size: int
    action_dim: int
    image_height: int = 540
    image_width: int = 640
    action_space: ActionSpace = "joint_pos"
    use_state: bool = True
    history_length: int = 1
    stochastic_sampler: bool = False
    sampler_noise_scale: float = 1.0
    stochastic_last_k: int | None = None
    sampler_eta: float | None = None
    param_overlay: str | None = None
    rollout_dump_dir: str | None = None
    rollout_dump_stride: int = 1
    sampler_single_stochastic_step: bool = False
    sampler_deterministic: bool = False
    sampler_flow_sde: float | None = None
    sampler_flow_sde_renorm: bool = False
    sampler_flow_sde_action_only: bool = False
    sampler_flow_sde_real_action_only: bool = False
    sampler_flow_sde_dim_scale: tuple[float, ...] | None = None
    """Per-action-column multiplier on the flow-SDE noise, parsed from the CLI string.

    One entry per real action column. ``None`` keeps one scalar std for all of them, which is
    every collection before 2026-09-05 and what RLinf's configs assume -- correct there because
    openpi/pi05 runs the same kernel inside its ``Normalize(norm_stats)`` stage. This
    embodiment's action block is raw joint positions with no normalizer, where the state-driven
    spread runs 4.9x across columns, so one scalar explores some joints 4.5x harder than others
    relative to their range (measured 2026-09-05: noise/signal 0.04 to 0.18 per column, and the
    per-column damage a round does ranks with it at Spearman +0.93).
    """
    sampler_flow_sde_skip_terminal: bool = False
    sampler_sde_high_t_k: int = 0


class RobolabServerArgs(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", use_attribute_docstrings=True)

    checkpoint_path: str = 'nvidia/Cosmos3-Nano-Policy-DROID'
    """Consolidated local safetensors checkpoint directory, registered checkpoint name, or DCP path with --allow-dcp-checkpoint."""
    hf_revision: str = 'main'
    """Hugging Face revision used when --checkpoint-path is a supported public RoboLab policy repository."""
    allow_dcp_checkpoint: bool = False
    """If set, allow direct DCP/S3 checkpoint loading instead of requiring a consolidated safetensors export."""
    experiment: str | None = None
    """Experiment name for DCP checkpoints using module configs, e.g. droid_lerobot_8b_policy."""
    experiment_overrides: list[str] = pydantic.Field(default_factory=list)
    """Hydra experiment overrides forwarded to OmniSetup for DCP checkpoint loading."""
    credential_path: str | None = None
    """Optional checkpoint object-store credential path for DCP/S3 loading."""

    port: int = 8000
    """WebSocket port to bind."""
    host: str = "0.0.0.0"
    """WebSocket host to bind."""
    domain_name: str = "droid_lerobot"
    """Action domain name passed to get_domain_id()."""
    decode_video: bool = False
    """If set, decode and return the predicted rollout video as a uint8 NumPy array."""

    guardrails: bool = True
    """Load the nvidia/Cosmos-Guardrail1 content-safety models at startup.

    Default True to match the upstream `SetupArgs` default, so an unflagged boot behaves exactly
    as before. Pass --no-guardrails to skip them.

    Skipping is safe for THIS server and the sibling
    `action_policy_server_robocasa365.py` already defaults it off, with the reasoning stated
    inline there: the guardrails are a content-safety filter over text prompts and GENERATED
    VIDEO, while this server emits action tensors. Verified here: nothing on this server's
    inference path calls `OmniInference.generate()`, `_run_text_guardrail` or
    `_run_video_guardrail` -- it holds `pipe.model` directly -- so the runners are constructed at
    boot and never invoked. Both helpers are also no-ops when `guardrails is None`.

    Skipping also removes a hard dependency on a GATED 6.68 GiB download: Cosmos-Guardrail1 is
    `gated: auto`, so a boot with HF_HUB_OFFLINE=1 and no local copy fails outright with
    "Local entry not found ... offline mode is enabled", which is what it did on
    usr201-gpumngc-001 on 2026-08-23. Re-enable with --guardrails to match upstream exactly.
    """

    output_dir: Path | None = None
    """Output directory for OmniInference. Defaults to /tmp/cosmos3_action_server/robolab."""
    sampler: Literal["unipc", "edm"] = "unipc"
    """Diffusion sampler used by OmniInference."""

    seed: int = 0
    """Base generation seed used to initialize the request RNG."""
    deterministic_seed: bool = False
    """Use the same seed for every request. If false, advance a NumPy RNG seeded by --seed."""
    guidance: float = 3.0
    """Guidance scale for denoising."""
    num_steps: int = 4
    """Number of denoising steps."""
    shift: float = 5.0
    """UniPC sampler shift."""

    resolution: str | None = "480"
    """Action transform resolution. The default matches the released DROID RoboLab policy."""
    conditioning_fps: float | None = 15.0
    """Conditioning FPS. The default matches the released DROID RoboLab policy."""
    action_chunk_size: int | None = 32
    """Number of action steps to predict. The default matches the released DROID RoboLab policy."""
    action_dim: int | None = 8
    """Raw action dimension. The default matches the released DROID RoboLab policy."""
    image_height: int = 540
    """Input observation image height. The default matches the released DROID RoboLab policy."""
    image_width: int = 640
    """Input observation image width. The default matches the released DROID RoboLab policy."""
    action_space: ActionSpace = "joint_pos"
    """RoboLab action representation to serve."""
    use_state: bool = True
    """Whether the first action row contains the current state."""
    history_length: int = 1
    """State/history action rows to trim from the generated action output."""
    format_prompt_as_json: bool | None = None
    """Serve prompts as structured JSON (matching training ``format_prompt_as_json``)."""
    sampler_eta: float | None = None
    """DDIM-eta: fraction of each transition's noise that is resampled.

    Preferred over --stochastic-last-k. The base sampler always draws a completely fresh
    eps, which walks off the policy's trajectory (11% task success vs 97% for UniPC(4)),
    and the tail-only workaround has no usable setting -- k=1 has zero stochastic
    transitions (the last one has sigma_next=0, so no density at all) while k=2, which
    injects a single sigma=0.417 noise, already scores 0/15. eta keeps the implied noise
    and swaps only eta of it, staying on the flow-matching marginal at any value, so a
    small eta gives every transition a density cheaply. eta=1 reproduces the old behaviour.
    """
    stochastic_last_k: int | None = None
    """Inject sampler noise only on the final k denoising transitions.

    None keeps every transition stochastic, which is unusable here: measured 5/45 = 11%
    task success against 29/30 = 97% for the deployed UniPC(4). Restricting noise to the
    tail keeps the deterministic flow-ODE accuracy for the rest of the chain -- open-loop
    distance to a 35-step UniPC reference is 0.192 (k=1), 0.301 (k=2), 0.357 (k=3), all
    BELOW UniPC(4)'s own 0.390 -- while still leaving k transitions with a density for the
    policy gradient.
    """
    sampler_noise_scale: float = 1.0
    """Temperature of the stochastic sampler's re-noising step (``noise_scale``).

    Multiplies the std of ``x_{k+1} ~ N((1-sigma_next)*x0_pred, (sigma_next*s)**2 I)``.
    1.0 is the sampler's own default. Lower values interpolate toward the deterministic
    trajectory: RL needs this > 0 to have a density to differentiate, but too much noise
    destroys the policy (measured: BananaInBowlTask 4/4 under UniPC vs 1/15 at
    noise_scale=1.0 with num_steps=4), which leaves every rollout group uniformly failing
    and the group advantage at 0.
    """
    param_overlay: str | None = None
    """A ``{param_name: tensor}`` file loaded over the base checkpoint after it is built.

    RL only updates the action expert and its adapters (410 of 809 tensors), so serving a
    trained policy does not need a fresh 29GB checkpoint plus a DCP->safetensors export per
    arm; writing just the trained tensors and overlaying them here is far cheaper and keeps
    every arm byte-identical to the base outside the parameters it actually changed.
    Missing or extra keys are reported and skipped rather than silently ignored.
    """
    rollout_dump_dir: str | None = None
    """Directory to drop RL rollout traces into (one .pt per request).

    Only active together with ``--stochastic-sampler`` and only for requests that carry a
    ``rollout_id``; plain evaluation traffic through the same server is unaffected. The
    reward is not known yet at this point, so the collector joins it from the sim client's
    ``episode_results.jsonl`` afterwards.
    """
    rollout_dump_stride: int = 1
    """Keep only every Nth chunk of each episode.

    An episode is ~900 sim steps over 15 parallel environments, so dumping every chunk
    writes far more than GRPO consumes -- the trainer re-scores 4-6 chunks per optimizer
    step, and chunks from the same episode share a reward anyway, so the marginal one adds
    almost nothing. Full-rate dumping measured 109 MB/s of NFS traffic, two thirds of what
    already killed a round mid-flight; a stride spreads the kept chunks over the whole
    episode instead of thinning the data that matters.
    """
    sampler_deterministic: bool = False
    """Serve the fixed-step Euler flow-ODE with no noise at all: an *evaluation* sampler.

    Same solver, same sigma schedule and same ``--num-steps`` as the RL behaviour policy, with
    every transition deterministic. That makes it the common yardstick for policies whose
    rollouts were sampled at different noise settings -- ``eta x 7``, ``eta x 1``, whatever --
    because none of the exploration noise enters the measurement. It is the analogue of pi's
    ``eval_action_model._predict_eval`` ("Deterministic Euler ODE sampler shared by eval and
    the RL eval path").

    NOT the deployed sampler: that is UniPC at ``--num-steps`` (the default when
    ``--stochastic-sampler`` is off), a higher-order multistep solver. This one keeps the RL
    solver and removes only the noise, which is what makes it comparable to the rollouts.

    Requires ``--stochastic-sampler`` (it selects the fixed-step solver). Carries no
    log-density, so rollout dumping is refused -- there is nothing for a trainer to score.
    Mutually exclusive with ``--sampler-single-stochastic-step`` and ``--sampler-eta``.
    """
    sampler_single_stochastic_step: bool = False
    """Make exactly one denoising transition stochastic per chunk, the rest flow-ODE.

    The pi/RLinf rollout contract (``rl_action_model.default_forward`` picks one
    ``chosen`` index and uses ``flow_ode`` everywhere else). It matters for a
    rollout-level importance ratio: with every transition stochastic, the density of one
    scored transition is not the density of the chunk, so a per-chunk ratio built from it
    is a stand-in. With a single stochastic transition it is the chunk's density exactly.

    The index is drawn uniformly per request from the transitions that have
    ``sigma_next > 0``, using the request's own seed, and recorded in the dumped trace as
    ``denoise_idx``. Only meaningful with ``--stochastic-sampler``; ignored otherwise.
    Off by default -- every collection before 2026-08-14 was all-stochastic and stays
    reproducible.
    """
    sampler_flow_sde_skip_terminal: bool = False
    sampler_sde_high_t_k: int = 0
    """Exclude the terminal transition from selection, as DDIM-eta does by construction.

    The flow SDE's whole appeal is that its std comes from the CURRENT sigma, so the transition
    landing on sigma=0 carries a density and the 41.7% of the path DDIM-eta cannot see becomes
    trainable. This flag gives that up on purpose, to test whether it is also what breaks the
    policy: at sigma_next=0 there is no denoising step left, and no projection is possible (the
    marginal is a point mass), so the noise lands on the emitted action raw.

    The suspicion is quantitative. With --sampler-flow-sde-renorm the EM step is algebraically
    DDIM-eta with a per-transition eta, h = s*sqrt(delta)/sigma_next. At nl=0.1 that is
    [0.101 0.117 0.092 0.084 0.086 0.098 0.141] over transitions 0-6 -- essentially eta=0.1, which
    DDIM-eta scores 19/24 with on this task -- yet the same run scored 8/24. The terminal transition
    is the only structural difference left, and its std tracks the measurements monotonically:
    0.0000 -> 19/24, 0.0273 -> 14/24, 0.0545 -> 8/24, 0.0818 -> 0/24, 0.2727 -> 0/24.

    An earlier attempt to test this observationally (comparing how often successes and failures drew
    the terminal transition) had almost no power: with ~29 chunks per episode and a 1/8 draw rate,
    (7/8)^29 = 2% of episodes never draw it, so both groups sit at ~1/8 by construction. This flag
    is the interventional form.
    """
    sampler_flow_sde_real_action_only: bool = False
    sampler_flow_sde_dim_scale: str | None = None
    """Comma-separated per-action-column multiplier on the flow-SDE noise, e.g. "0.43,1.08,...".

    One entry per real action column. ``None`` keeps one scalar std for all of them, which is
    every collection before 2026-09-05 and what RLinf's configs assume -- correct there because
    openpi/pi05 runs the same kernel inside its ``Normalize(norm_stats)`` stage. This
    embodiment's action block is raw joint positions with no normalizer, where the state-driven
    spread runs 4.9x across columns, so one scalar explores some joints 4.5x harder than others
    relative to their range (measured 2026-09-05: noise/signal 0.04 to 0.18 per column, and the
    per-column damage a round does ranks with it at Spearman +0.93).
    """
    """Narrow the flow-SDE noise past the action padding, to the columns the robot reads.

    Requires ``--sampler-flow-sde-action-only``. The action block is ``T x max_action_dim``
    (32 x 64 here) but this embodiment's action is ``raw_action_dim`` wide (8); columns
    8..63 are padding that the normaliser slices off. The MODEL holds them at exactly zero
    and says so in five places -- ``_prepare_inference_data`` zeroes the initial noise and
    x0, ``_get_velocity`` zeroes the velocity on every forward, ``_add_noise_to_input``
    zeroes the noised state, and the flow-matching loss slices them off. Measured on
    traces_ppo_r3posBg8 (40 chunks, every denoise_idx) the latent's padding is 0.000000
    EXACTLY on the step before the SDE runs: the invariant holds until this sampler
    breaks it.

    Leaving the padding in costs two things and buys none. (1) The SDE injects 0.056-0.092
    there, and because ``v[pad] == 0`` every remaining deterministic step PRESERVES it --
    nothing cleans it up, so the model is fed off-distribution input for every step after
    the stochastic one (denoise_idx 0..2, ~70% of chunks). (2) Under ``reduction="mean"``
    the padding adds 1,792 to the denominator and exactly 0 to the numerator, because
    ``mean[pad]`` is pinned to 0 under BOTH policies. The chunk ratio is divided by 8,
    which is why the PPO clip has never once engaged: 0.000% of chunks outside
    [log 0.8, log 1.2] on every action-scope arm measured to 2026-08-30.

    The widths are read off the request's data_batch, never hardcoded, so a change of
    embodiment or action padding moves the slice instead of silently noising the wrong
    columns. Default off: every pre-2026-08-30 chain is reproduced byte-for-byte.
    """
    sampler_flow_sde_action_only: bool = False
    """Confine the flow-SDE noise to the action latents; video latents take the Euler ODE step.

    This is the contract RLinf and pi_RL actually run: they noise an action latent. A Cosmos3 chain
    is 572,352 elements per transition, of which 508,928 are un-pinned and split 506,880 video
    (99.60%) / 2,048 action (0.40%) -- so noising the whole chain puts 99.6% of the perturbation
    into a video prediction the action head is conditioned on.

    It also changes the dimension the perturbation is judged against. The Gaussian typical set is a
    shell of relative width 1/sqrt(2d): 0.0991% over all 508,928 elements, 1.5625% over the 2,048
    action elements, against 2.61% for pi05's ~736. RLinf's nl=0.5 lands at 19.99 shell-sigma on the
    full chain and 1.27 on the action block. Only the action entries then carry a density, which is
    also what RLinf's chunk-level reduction scores.
    """
    sampler_flow_sde_renorm: bool = False
    """Project each flow-SDE step back onto the flow-matching marginal.

    Scales ``eps_coeff`` and ``std`` together so ``eps_coeff^2 + std^2 == sigma_next^2``, the
    identity DDIM-eta satisfies for any eta. Only meaningful with ``--sampler-flow-sde``.

    The unprojected step overshoots by O(delta^2), which is negligible for a small action latent and
    is not for this model's 508,928-element one: the Gaussian shell is 0.0991% thick here against
    2.61% for pi05, so the same relative norm error is 26.3x more significant. Measured on CubeThen,
    collection success tracks that error monotonically -- 14/24 at 0.06 shell-sigma, 0/24 from 0.67
    upward, with RLinf's nl=0.5 landing at 19.99 here versus 0.76 on pi05. See scratch/flowsde.md.

    The terminal transition (``sigma_next == 0``) is left unprojected: there the marginal is a point
    mass, so projecting would zero its std and reinstate the blind spot the kernel removes.
    """
    sampler_flow_sde: float | None = None
    """Serve the Euler-Maruyama flow SDE at this noise level instead of DDIM-eta.

    The kernel RLinf, Flow-GRPO and pi_RL use. ``x_next = x0(1-s') + eps_imp(s' - s^2 d/(2s)) +
    s*sqrt(d) * eps_fresh`` -- see ``cosmos_framework.rl.sde_sampler.flow_sde_moments``.

    Why it exists here. ``--sampler-eta`` scales its noise by the NEXT sigma, which the schedule
    drives to zero, so the terminal transition carries no density and cannot be scored. At
    shift=5.0 num_steps=8 that transition is 0.4166 -> 0, i.e. 41.7% of the sigma range invisible
    to the policy gradient (62.5% at num_steps=4). This kernel scales by the CURRENT sigma, so the
    terminal transition is trainable and ``--sampler-single-stochastic-step`` may select it.

    Mutually exclusive with ``--sampler-eta`` -- different kernels, not different strengths.
    Recorded on every dumped trace, so the trainer picks the matching moments off the data.
    """
    stochastic_sampler: bool = False
    """Serve with the RL behaviour policy (stochastic SDE sampler) instead of UniPC.

    GRPO rollouts must be sampled this way so each transition has a log-density.
    The sigma schedule is taken from the UniPC scheduler at the same
    ``--num-steps`` and ``--shift``, so only the update rule changes. Use this to
    measure the closed-loop success rate of the configuration RL will actually
    train on -- the published baseline was measured with UniPC.
    """



# ==== eunie2 + chaeeun1 -- write traces off the request path. gate: OPT_E2_ASYNC_TRACE ========
# Ported from euniejeon/opt_merged 2026-08-26. Body is eunie2; the shutdown half is chaeeun1 and
# IS NOT OPTIONAL -- see _E2_install_drain.
#
# openpi's handler calls `self._policy.infer(obs)` synchronously inside its async loop, so the
# torch.save + NFS write blocked the whole server for its duration. This moves it to one daemon
# thread behind a bounded queue.
#
# SAFE TO DEFER because the payload is already a private snapshot: every tensor in it goes through
# `.detach().to(dtype).cpu()` (chain/log_probs/logprob_mask/sigmas) or `_shrink`'s `.detach().cpu()`
# plus a dtype cast, each of which allocates fresh storage. Nothing the sampler reuses is aliased,
# so the writer cannot serialise a mutated buffer. Verified by reading the payload construction --
# if that ever changes to hand over a live view, this must clone at enqueue.
#
# Four things this must not get wrong (euniejeon's list, all still true here):
#  1. BOUNDED queue. ~19.5 MB per item at N=4; unbounded eats host RAM. A full queue BLOCKS the
#     producer and that back-pressure is deliberate -- see 4.
#  2. FLUSH ON EXIT. A missing trace makes the trainer silently drop that chunk, hours later.
#  3. FAILURES MUST SURFACE. The sync path already swallowed them into a log line; in a background
#     thread they would be easier still to miss, so they are counted and re-reported at drain.
#  4. NFS. Async writing pushes bytes at the filesystem FASTER, so the queue depth doubles as the
#     ceiling on how far ahead of the disk we may run.
_E2_ASYNC = True
_E2_QUEUE = 4


class _TraceWriter:
    """One daemon thread draining a bounded queue of (rollout_id, payload, out_dir)."""

    _STOP = object()

    def __init__(self, depth: int) -> None:
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.fails = 0
        self.written = 0
        self.blocked_s = 0.0
        self.blocked_n = 0
        self._drained = False
        self._lock = threading.Lock()
        self.t = threading.Thread(target=self._loop, name="trace-writer", daemon=True)
        self.t.start()

    def _loop(self) -> None:
        while True:
            item = self.q.get()
            try:
                if item is self._STOP:
                    return
                rollout_id, payload, out = item
                _write_payload_now(rollout_id, payload, out)
                self.written += 1
            except Exception as e:  # noqa: BLE001 -- a writer death would lose every later trace
                self.fails += 1
                log.warning(f"[robolab-policy-server] OPT_E2 write failed: {e}")
            finally:
                self.q.task_done()

    def put(self, rollout_id, payload, out) -> None:
        t0 = time.perf_counter()
        self.q.put((rollout_id, payload, out))      # blocks when full -- intended back-pressure
        dt = time.perf_counter() - t0
        if dt > 0.01:
            self.blocked_s += dt
            self.blocked_n += 1

    def drain(self, reason: str = "exit") -> None:
        """Block until every queued trace is on disk. Idempotent and safe from a signal handler."""
        with self._lock:
            if self._drained:
                return
            self._drained = True
        try:
            self.q.join()
            self.q.put(self._STOP)
            self.t.join(timeout=120)
        except Exception as e:  # noqa: BLE001
            log.warning(f"[robolab-policy-server] OPT_E2 drain error: {e}")
        msg = (f"[robolab-policy-server] OPT_E2 drain ({reason}): wrote {self.written}, "
               f"failed {self.fails}, queue-full stalls {self.blocked_n} "
               f"({self.blocked_s:.1f}s cumulative, depth {4})")
        (log.warning if self.fails else log.info)(msg)


_TRACE_WRITER: "_TraceWriter | None" = None
_TRACE_WRITER_LOCK = threading.Lock()


def _write_payload_now(rollout_id: str, payload: dict, out: "Path") -> None:
    # Write-then-rename so the collector never reads a half-written file.
    tmp = out / f".{rollout_id}.tmp"
    torch.save(payload, tmp)
    tmp.rename(out / f"{rollout_id}.pt")


def _write_payload(rollout_id: str, payload: dict, out: "Path") -> None:
    global _TRACE_WRITER
    if _TRACE_WRITER is None:
        with _TRACE_WRITER_LOCK:
            if _TRACE_WRITER is None:
                _TRACE_WRITER = _TraceWriter(4)
                log.info(f"[robolab-policy-server] OPT_E2 on: async trace writer, depth {4}")
    _TRACE_WRITER.put(rollout_id, payload, out)


def _e2_drain(reason: str = "exit") -> None:
    if _TRACE_WRITER is not None:
        _TRACE_WRITER.drain(reason)


def _E2_install_drain() -> None:
    """chaeeun1 -- the half without which OPT_E2 LOSES DATA.

    Shutdown here was `atexit` only, and **SIGTERM's default action terminates the process without
    running atexit** -- Python installs a handler for SIGINT and not for SIGTERM. eval_ab_task.sh
    tears servers down through safe_kill.sh, which sends **TERM first, by design**. So with async
    writing and no handler, every task teardown would silently drop whatever was still queued, and
    the trainer would find the chunk missing hours later.

    Both are installed: atexit for a clean return, explicit handlers for TERM/INT. signal.signal
    raises ValueError off the main thread; atexit still covers that case.
    """
    atexit.register(_e2_drain, "atexit")

    def _drain_and_exit(signum, _frame):
        _e2_drain(f"signal {signal.Signals(signum).name}")
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _drain_and_exit)
        except (ValueError, OSError) as e:  # not the main thread
            log.warning(f"[robolab-policy-server] OPT_E2 could not install {_sig!r} handler: {e} "
                        f"-- atexit still covers a clean exit")
# ==== /eunie2 + chaeeun1 =====================================================================



# ==== eunie12 -- store only the rows the trainer reads. gate: OPT_E12_SLIM_TRACE =============
# Ported from euniejeon/opt_merged 2026-08-26. DEFAULT ON.
#
# Under a single-stochastic-step chain exactly ONE transition carries a density and `denoise_idx`
# names it. train_ppo.py reads, for k = denoise_idx:
#     chain[k], chain[k+1]      (rescore_chain_step scores transition k)
#     log_probs[k]              (log_ratio)
#     logprob_mask[k]           (log_ratio)
# Every other row is written to NFS, transferred, and never read. At our N=4 that is
# ~19.5 MiB -> ~7.5 MiB per trace.
#
# `.clone()`, NOT `.contiguous()`: a slice of a contiguous tensor is itself contiguous, so
# .contiguous() returns the SAME view and torch.save writes the view's ENTIRE underlying storage --
# euniejeon measured 33.96 MiB -> 33.96 MiB with every correctness check still passing. .clone()
# allocates fresh storage holding only the kept rows.
#
# Whole-tensor summaries are computed HERE, before slimming, so any future finite/explosion filter
# can use them instead of re-reading rows that no longer exist. Absence of `slim_idx` is what marks
# a trace as old -- the same convention `video_frames`/`video_pad` already use.
_E12_SLIM = True
# ==== /eunie12 ==============================================================================


class RobolabPolicyService:
    def __init__(self, args: RobolabServerArgs) -> None:
        # Sampler-flag validation runs before anything expensive. It used to sit next to the
        # RobolabPolicyConfig assignment further down, which is after the 90-second checkpoint load
        # and model build -- so a mistyped combination cost a minute and a half to report, in a
        # collection script that boots four of these per wave.
        if args.sampler_deterministic:
            if args.sampler_single_stochastic_step:
                raise ValueError(
                    "--sampler-deterministic and --sampler-single-stochastic-step both decide which "
                    "transitions carry noise; pass at most one"
                )
            if args.sampler_eta is not None:
                raise ValueError(
                    "--sampler-deterministic removes all noise; --sampler-eta would put it back on "
                    "every transition. Drop one."
                )
            if not args.stochastic_sampler:
                raise ValueError(
                    "--sampler-deterministic needs --stochastic-sampler: it selects the fixed-step "
                    "solver whose noise is then switched off. Without it the server serves UniPC, "
                    "which is a different (higher-order) solver."
                )
        if args.sampler_flow_sde is not None:
            if args.sampler_eta is not None:
                raise ValueError(
                    "--sampler-flow-sde and --sampler-eta are different noise kernels (Euler-"
                    "Maruyama flow SDE vs DDIM-eta), not different strengths of one; pass at most one"
                )
            if args.sampler_deterministic:
                raise ValueError("--sampler-deterministic removes all noise; --sampler-flow-sde adds it")
            if not args.stochastic_sampler:
                raise ValueError(
                    "--sampler-flow-sde needs --stochastic-sampler: it selects the fixed-step solver "
                    "whose update rule this then replaces. Without it the server serves UniPC."
                )
            if args.sampler_flow_sde <= 0.0:
                raise ValueError(f"--sampler-flow-sde must be > 0, got {args.sampler_flow_sde}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for OmniMoTModel inference in this repo.")
        resolved_checkpoint_path = _resolve_checkpoint_path(args.checkpoint_path, hf_revision=args.hf_revision)
        args = args.model_copy(update={"checkpoint_path": resolved_checkpoint_path})
        _validate_checkpoint(args.checkpoint_path, allow_dcp_checkpoint=args.allow_dcp_checkpoint)
        maybe_init_distributed()

        setup_args = self._build_setup_args(args)
        log.info(
            f"[robolab-policy-server] loading model: checkpoint_path={setup_args.checkpoint_path!r} "
            f"config_file={setup_args.config_file!r} experiment={setup_args.experiment!r}"
        )
        pipe = OmniInference.create(setup_args)
        self.pipe: OmniInference = pipe
        self.model = pipe.model
        self.model.eval()
        assert isinstance(pipe.setup_args, OmniSetupArgs)
        self.setup_args: OmniSetupArgs = pipe.setup_args

        training_config = _load_training_config(self.setup_args, args.checkpoint_path)
        self._transform, inferred = self._build_transform(training_config, args)
        self.cfg = RobolabPolicyConfig(
            checkpoint_path=self.setup_args.checkpoint_path,
            domain_name=args.domain_name,
            decode_video=bool(args.decode_video),
            seed=int(args.seed),
            deterministic_seed=bool(args.deterministic_seed),
            guidance=float(args.guidance),
            num_steps=int(args.num_steps),
            shift=float(args.shift),
            conditioning_fps=float(
                args.conditioning_fps or inferred.get("conditioning_fps") or 15.0
            ),
            resolution=args.resolution or inferred.get("resolution"),
            action_chunk_size=int(
                args.action_chunk_size or inferred.get("action_chunk_size") or 32
            ),
            action_dim=int(args.action_dim or (8 if args.action_space == "joint_pos" else 10)),
            image_height=int(args.image_height),
            image_width=int(args.image_width),
            action_space=args.action_space,
            use_state=bool(args.use_state),
            history_length=int(args.history_length),
            stochastic_sampler=bool(args.stochastic_sampler),
            sampler_noise_scale=float(args.sampler_noise_scale),
            stochastic_last_k=args.stochastic_last_k,
            sampler_eta=args.sampler_eta,
            # Was omitted here while every neighbouring field was copied, so self.cfg.param_overlay
            # fell back to the dataclass default of None and _apply_param_overlay() returned at its
            # `if not path` guard -- no overlay, no log line, no error. The CLI accepted
            # --param-overlay and the server reported healthy, so every run that passed a trained
            # checkpoint silently served the base policy instead. It cost round 2 of the iterative
            # experiment (three 3-hour collections that all measured base) and makes the first
            # experiment's held-out eval uninterpretable for the same reason.
            param_overlay=args.param_overlay,
            rollout_dump_dir=args.rollout_dump_dir,
            rollout_dump_stride=int(args.rollout_dump_stride),
            sampler_single_stochastic_step=bool(args.sampler_single_stochastic_step),
            sampler_flow_sde=args.sampler_flow_sde,
            sampler_flow_sde_renorm=bool(args.sampler_flow_sde_renorm),
            sampler_flow_sde_action_only=bool(args.sampler_flow_sde_action_only),
            sampler_flow_sde_real_action_only=bool(args.sampler_flow_sde_real_action_only),
            # Parsed here so a malformed vector fails before the 90-second model build rather
            # than on the first inference of a collection.
            sampler_flow_sde_dim_scale=(
                tuple(float(x) for x in str(args.sampler_flow_sde_dim_scale).split(","))
                if args.sampler_flow_sde_dim_scale else None),
            sampler_flow_sde_skip_terminal=bool(args.sampler_flow_sde_skip_terminal),
            sampler_sde_high_t_k=int(args.sampler_sde_high_t_k),
            sampler_deterministic=bool(args.sampler_deterministic),
        )
        if self.cfg.history_length < (1 if self.cfg.use_state else 0):
            raise ValueError("--history-length must be >= 1 when --use-state is true")
        if self.cfg.image_height <= 0 or self.cfg.image_width <= 0:
            raise ValueError("--image-height and --image-width must be positive")

        self._lock = threading.Lock()
        self._rng = np.random.default_rng(self.cfg.seed)
        self._apply_param_overlay()
        log.info(
            f"[robolab-policy-server] ready domain={self.cfg.domain_name!r} resolution={self.cfg.resolution!r} "
            f"action_space={self.cfg.action_space} action_dim={self.cfg.action_dim} "
            f"chunk={self.cfg.action_chunk_size} history={self.cfg.history_length} use_state={self.cfg.use_state} "
            f"image={self.cfg.image_height}x{self.cfg.image_width} fps={self.cfg.conditioning_fps} "
            f"guidance={self.cfg.guidance} num_steps={self.cfg.num_steps} shift={self.cfg.shift} "
            f"seed={self.cfg.seed} deterministic_seed={self.cfg.deterministic_seed}"
        )

    def _build_setup_args(self, args: RobolabServerArgs) -> OmniSetupArgs:
        setup_overrides: dict[str, Any] = {
            "checkpoint_path": args.checkpoint_path,
            "output_dir": args.output_dir or _DEFAULT_ROBOLAB_OUTPUT_DIR,
            "sampler": args.sampler,
        }
        if args.experiment is not None:
            setup_overrides["experiment"] = args.experiment
        if args.experiment_overrides:
            setup_overrides["experiment_overrides"] = list(args.experiment_overrides)
        if args.credential_path is not None:
            setup_overrides["credential_path"] = args.credential_path
        # Explicit, always: OmniSetupArgs.guardrails has no default of its own, and leaving the key
        # out inherits SetupArgs' True -- which is a 6.68 GiB gated download at boot. See the field
        # docstring on RobolabServerArgs.guardrails.
        setup_overrides["guardrails"] = bool(args.guardrails)
        overrides = OmniSetupOverrides.model_validate(setup_overrides)
        setup_args = overrides.build_setup()
        init_output_dir(setup_args.output_dir)
        return disable_runtime_ema_for_frozen_config(setup_args)

    def _build_transform(self, training_config: Any | None, args: RobolabServerArgs) -> tuple[Any, dict[str, Any]]:
        inferred: dict[str, Any] = {}
        model_max_action_dim = getattr(getattr(self.model, "config", None), "max_action_dim", None)
        max_action_dim = int(model_max_action_dim) if isinstance(model_max_action_dim, int) else 64

        try:
            dataset_config = (
                training_config.dataloader_train.dataloaders.action_data.dataloader.dataset
                if training_config is not None
                else None
            )
            dataset_entry = dataset_config.list_of_datasets[0] if dataset_config is not None else None
            action_dataset_config = dataset_entry.dataset if dataset_entry is not None else None
        except (AttributeError, IndexError, TypeError):
            dataset_config = None
            dataset_entry = None
            action_dataset_config = None

        if dataset_config is None or dataset_entry is None:
            log.warning(
                "[robolab-policy-server] no training action dataset config found; using default "
                f"ActionTransformPipeline (format_prompt_as_json={bool(args.format_prompt_as_json)})"
            )
            return (
                ActionTransformPipeline(
                    max_action_dim=max_action_dim,
                    cfg_dropout_rate=0.0,
                    format_prompt_as_json=bool(args.format_prompt_as_json),
                ),
                inferred,
            )

        if action_dataset_config is not None:
            chunk_length = getattr(action_dataset_config, "chunk_length", None)
            if isinstance(chunk_length, int):
                inferred["action_chunk_size"] = chunk_length
            fps = getattr(action_dataset_config, "fps", None)
            if isinstance(fps, (int, float)):
                inferred["conditioning_fps"] = float(fps)

        if args.resolution is not None:
            dataset_entry.resolution = args.resolution
        else:
            inferred_resolution = dataset_entry.resolution
            if inferred_resolution is None:
                inferred_resolution = dataset_config.resolution
            if inferred_resolution is not None:
                inferred["resolution"] = str(inferred_resolution)

        if dataset_config.cfg_dropout_rate != 0.0:
            dataset_config.cfg_dropout_rate = 0.0

        dataset_entry.dataset = {"_target_": f"{__name__}._DummyDataset"}

        if args.format_prompt_as_json is not None:
            dataset_config.format_prompt_as_json = bool(args.format_prompt_as_json)

        wrapped_dataset = instantiate(dataset_config)
        return wrapped_dataset.transform, inferred

    def _next_seed(self) -> int:
        if self.cfg.deterministic_seed:
            return self.cfg.seed
        return int(self._rng.integers(0, 2147483648))

    def _build_sample(self, obs: dict[str, Any]) -> dict[str, Any]:
        prompt = obs.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("'prompt' must be a string")

        image = _extract_observation_image(obs)
        image_h = self.cfg.image_height
        image_w = self.cfg.image_width
        if image.shape[:2] != (image_h, image_w):
            image = _resize_rgb_uint8(image, (image_h, image_w))
        t_frames = self.cfg.action_chunk_size + 1
        video = torch.zeros((3, t_frames, image_h, image_w), dtype=torch.uint8)  # [3,T,H,W]
        video[:, 0] = torch.from_numpy(image.copy()).permute(2, 0, 1)  # [3,H,W]

        use_state_rows = 1 if self.cfg.use_state else 0
        action = torch.zeros(
            (self.cfg.action_chunk_size + use_state_rows, self.cfg.action_dim),
            dtype=torch.float32,
        )  # [T,D]
        history_action: torch.Tensor | None = None
        num_history_rows = self.cfg.history_length - use_state_rows
        gripper_position = 1.0 - _ensure_gripper_array(obs["observation/gripper_position"])

        if self.cfg.action_space == "joint_pos":
            joint_position = _ensure_2d_float_array(obs["observation/joint_position"], "observation/joint_position", 7)
            if self.cfg.use_state:
                action[0] = torch.from_numpy(np.concatenate((joint_position[-1], gripper_position[-1])))  # [D]
            if num_history_rows > 0:
                if len(joint_position) < num_history_rows + 1:
                    raise ValueError("Not enough joint_position rows for requested history_length")
                history_np = np.concatenate(
                    (joint_position[-num_history_rows - 1 : -1], gripper_position[-num_history_rows - 1 : -1]),
                    axis=-1,
                )
                history_action = torch.from_numpy(history_np).float()  # [H,D]

        if self.cfg.action_space == "midtrain":
            eef_pos = _ensure_2d_float_array(obs["observation/eef_pos"], "observation/eef_pos", 3)
            eef_quat = _ensure_2d_float_array(obs["observation/eef_quat"], "observation/eef_quat", 4)
            if self.cfg.use_state:
                rot6d = convert_rotation(eef_quat[-1], "quat_xyzw", "rot6d")
                action[0] = torch.from_numpy(np.concatenate((eef_pos[-1], rot6d, gripper_position[-1])))  # [D]
            if num_history_rows > 0:
                if len(eef_pos) < num_history_rows + 1 or len(eef_quat) < num_history_rows + 1:
                    raise ValueError("Not enough eef_pos/eef_quat rows for requested history_length")
                poses_abs = build_abs_pose_from_components(eef_pos, eef_quat, "quat_xyzw")
                poses_rel = pose_abs_to_rel(poses_abs, rotation_format="rot6d", pose_convention="backward_framewise")
                history_np = np.concatenate(
                    [poses_rel[-num_history_rows:], gripper_position[-num_history_rows:]],
                    axis=-1,
                )
                history_action = torch.from_numpy(history_np).float()  # [H,D]

        sample: dict[str, Any] = {
            "ai_caption": prompt,
            "video": video,
            "action": action,
            "conditioning_fps": torch.tensor(self.cfg.conditioning_fps, dtype=torch.long),  # []
            "mode": "wam",
            "domain_id": torch.tensor(get_domain_id(self.cfg.domain_name), dtype=torch.long),  # []
            "viewpoint": "concat_view",
            "additional_view_description": 'The top row is from the wrist-mounted camera. The bottom row contains two horizontally concatenated third-person perspective views of the scene from opposite sides, with the robot visible.',
        }
        if history_action is not None:
            sample["history_action"] = history_action
        sample = self._transform(sample, self.cfg.resolution)
        if isinstance(sample.get("ai_caption"), dict):
            sample["ai_caption"] = json.dumps(sample["ai_caption"])
        return sample

    def _apply_param_overlay(self) -> None:
        """Load trained tensors over the freshly built base model."""
        path = self.cfg.param_overlay
        if not path:
            return
        state = torch.load(path, map_location="cpu", weights_only=False)
        own = dict(self.model.named_parameters())

        # MATCH ON THE NORMALISED NAME. `torch.compile` inserts `_orig_mod.` into parameter names,
        # so a checkpoint's keys depend on whether dynamo was ACTIVE in the process that saved it:
        #     compiled   net.language_model.model.layers.0._orig_mod.self_attn.q_proj_moe_gen.weight
        #     eager      net.language_model.model.layers.0.self_attn.q_proj_moe_gen.weight
        # This server compiles; hj's trainer sets TORCHDYNAMO_DISABLE=1 (needed for the critic's
        # forward hook and to avoid FailOnRecompileLimitHit). The two therefore disagreed on 396 of
        # 410 names, and the loop below applied only the 14 parameters that live outside a compiled
        # submodule -- serving base weights with 14 tensors swapped in.
        #
        # MEASURED 2026-08-24: "applied 14, skipped 396 unknown, 795 untouched" on every PPO eval
        # since 2026-08-23. Nothing raised: the old `applied == 0` guard passed at 14. Round 1's
        # 4/240, D1's whole damage-vs-steps curve and E1's ppo 0/72 were all measurements of that
        # Frankenstein model, not of a trained policy.
        def _norm(k: str) -> str:
            return k.replace("._orig_mod.", ".").replace("_orig_mod.", "")

        by_norm = {}
        for k, v in own.items():
            by_norm.setdefault(_norm(k), v)

        applied = missing = renamed = 0
        unmatched: list[str] = []
        with torch.no_grad():
            for name, tensor in state.items():
                p = own.get(name)
                if p is None:
                    p = by_norm.get(_norm(name))
                    if p is not None:
                        renamed += 1
                if p is None:
                    missing += 1
                    if len(unmatched) < 5:
                        unmatched.append(name)
                    continue
                p.copy_(tensor.to(device=p.device, dtype=p.dtype))
                applied += 1
        log.info(
            f"[robolab-policy-server] param overlay {path}: applied {applied}"
            f" (of {len(state)} in file; {renamed} matched only after _orig_mod normalisation),"
            f" skipped {missing} unknown, {len(own) - applied} untouched"
        )
        # A PARTIAL overlay is the dangerous case, not an empty one: it serves a mixture of trained
        # and base weights and every downstream number looks like a plausible policy result.
        if applied < len(state):
            raise ValueError(
                f"param overlay {path}: only {applied} of {len(state)} tensors applied "
                f"({missing} unmatched, e.g. {unmatched}). Refusing to serve a mixture of trained "
                f"and base weights -- that is indistinguishable from a trained policy downstream.")

    def _build_stochastic_sampler(self, seed: int | None = None, data_batch: dict | None = None):
        """The RL behaviour policy: same sigma schedule as UniPC, stochastic updates.

        Built per request because the sampler carries per-call recording state.

        Args:
            seed: The request's generation seed. Only read under
                ``--sampler-single-stochastic-step``, where it picks which transition
                carries the noise. Deriving it from the request seed rather than a
                module-level RNG keeps the choice reproducible from the dumped trace
                (which records ``seed`` alongside ``denoise_idx``).
        """
        from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import (
            FlowUniPCMultistepScheduler,
        )
        from cosmos_framework.rl.sde_sampler import TracingSDESampler

        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=self.cfg.shift)
        scheduler.set_timesteps(self.cfg.num_steps, device="cpu", shift=self.cfg.shift)
        t_list = [float(s) for s in scheduler.sigmas]
        if self.cfg.sampler_deterministic:
            # stochastic_last_k=0 -> every transition follows the Euler flow ODE. No density, so
            # nothing is captured and _dump_trace is never reached (infer() gates on it).
            return TracingSDESampler(
                t_list=t_list, noise_scale=self.cfg.sampler_noise_scale, stochastic_last_k=0, eta=None
            )
        step_index = None
        if self.cfg.sampler_single_stochastic_step:
            # Only transitions landing on sigma > 0 have a density; the schedule ends at
            # sigma=0, so the final transition is a deterministic hand-off and is excluded
            # (the same reason RLinf's ``ignore_last`` exists).
            # Under the flow SDE every transition is eligible, terminal one included: its std is
            # s*sqrt(sigma_cur - sigma_next), built from the sigma the step STARTS at. That is the
            # 41.7% of the denoising path DDIM-eta can never see.
            if self.cfg.sampler_flow_sde is not None and not self.cfg.sampler_flow_sde_skip_terminal:
                eligible = list(range(len(t_list) - 1))
            else:
                eligible = [k for k in range(len(t_list) - 1) if t_list[k + 1] > 0.0]
            if not eligible:
                raise ValueError(f"no transition in {t_list} lands on sigma > 0")
            # sde_high_t_k -- 노이즈를 high-t(스케줄 앞쪽, sigma 가 큰) 전이로 제한한다.
            #
            # flow SDE 의 log-density 는 std = s*sqrt(sigma_cur - sigma_next) 로 나눈다. 스케줄
            # 뒤쪽은 sigma 가 작아 이 나눗셈이 폭주하고, 그 몇 개가 배치의 log-ratio 를 지배한다.
            # 실측(traces_ppo_n8r*): di 7 (sigma 0.072) 이 di 1 대비 sd 11배, kl3 154배. low-t/
            # high-t sd 비가 라운드마다 3.32 -> 3.57 -> 4.50 으로 악화됐다.
            #
            # base_ppo 는 이걸 켜고 있다: robolab_spec4_ppo_pi05.yaml:247 `sde_high_t_k: 3`
            # (num_steps 10 + ignore_last -> 추첨 {0,1,2}). chaeeun229 의 BASE_PPO_PARITY.md 는
            # 이 항목을 "#2 SDE 스텝 추첨 -- 원인 확정"으로 적었고, rollout<->actor forward 의
            # ratio_abs 불일치(#13)도 이것 하나로 해소됐다고 결론냈다.
            #
            # 합성 순서는 base_ppo 와 같다(openpi_action_model.py:1226-1229 의 hi = min(hi, k-1)):
            # 먼저 eligible 을 만들고 그 앞쪽 k 개만 남긴다. 0(기본)이면 자르지 않으므로
            # 이 줄이 없던 때와 **비트 동일**하다.
            _hk = int(getattr(self.cfg, "sampler_sde_high_t_k", 0) or 0)
            if _hk > 0:
                eligible = eligible[:_hk]
            rng = random.Random(int(seed) if seed is not None else 0)
            step_index = rng.choice(eligible)
        # Widths for the real-action narrowing, read off THIS request's batch rather than a
        # CLI number or a constant: raw_action_dim is embodiment-specific (8 for droid_lerobot)
        # and the padded width is the model's max_action_dim (64). A change in either moves the
        # slice instead of silently noising the wrong columns. Both stay None -- and the sampler
        # then behaves exactly as it did before 2026-08-30 -- unless the flag is on.
        real_dim = pad_dim = None
        if self.cfg.sampler_flow_sde_real_action_only:
            if data_batch is None:
                raise ValueError(
                    "sampler_flow_sde_real_action_only needs the request's data_batch to read "
                    "raw_action_dim and the padded action width")
            def _first(x):
                while isinstance(x, (list, tuple)):
                    x = x[0]
                return x
            raw = _first(data_batch.get("raw_action_dim"))
            act = _first(data_batch.get("action"))
            if raw is None or act is None:
                raise ValueError(
                    "sampler_flow_sde_real_action_only needs data_batch['raw_action_dim'] and "
                    "data_batch['action']; raw_action_dim is None when the dataset was built "
                    "with action_channel_masking=False, and then there is no padding to narrow")
            real_dim = int(raw)
            pad_dim = int(act.shape[-1])
        return TracingSDESampler(
            t_list=t_list,
            noise_scale=self.cfg.sampler_noise_scale,
            stochastic_last_k=self.cfg.stochastic_last_k,
            eta=self.cfg.sampler_eta,
            stochastic_step_index=step_index,
            flow_sde_noise_level=self.cfg.sampler_flow_sde,
            flow_sde_renorm=self.cfg.sampler_flow_sde_renorm,
            flow_sde_action_only=self.cfg.sampler_flow_sde_action_only,
            flow_sde_real_action_dim=real_dim,
            flow_sde_action_pad_dim=pad_dim,
            flow_sde_dim_scale=self.cfg.sampler_flow_sde_dim_scale,
        )

    def _dump_this_chunk(self, rollout_id: str) -> bool:
        """Whether this chunk is one of the strided keeps (see ``rollout_dump_stride``).

        Decided before sampling rather than at dump time so a skipped chunk costs nothing:
        no capture is armed, so the sampler does not retain the chain either.

        ``rollout_id`` is ``{tag}_env{NNN}_chunk{NNNN}`` (``Cosmos3Client._pack_request``),
        which carries the per-episode chunk index -- no server-side bookkeeping needed. An
        id in any other shape is kept, on the grounds that dropping data is the worse
        failure mode when the caller is not the one we know about.
        """
        stride = max(int(self.cfg.rollout_dump_stride), 1)
        if stride == 1:
            return True
        m = re.search(r"_chunk(\d+)$", rollout_id)
        return m is None or int(m.group(1)) % stride == 0

    def _dump_trace(self, rollout_id: str, sampler, data_batch: dict[str, Any], seed: int) -> None:
        """Persist one sampling chain so a GRPO trainer can re-score it later.

        Everything ``RolloutSample`` needs except the reward, which only exists once the
        episode terminates and therefore has to be joined in afterwards. Conditioning is
        stored alongside the chain because re-scoring must replay the *same* batch --
        ``rescore_chain_step`` recomputes the velocity under the current policy, and a
        different conditioning tensor would silently change the density it produces.

        Failures here are logged and swallowed: a rollout that cannot be captured must not
        take the episode down, since the same server is also serving plain evaluation.
        """
        try:
            traces = sampler.take_traces()
        except RuntimeError as e:  # nothing captured -- deterministic path or a dropped step
            log.warning(f"[robolab-policy-server] no trace for {rollout_id!r}: {e}")
            return
        if not traces:
            return
        try:
            out = Path(self.cfg.rollout_dump_dir)
            out.mkdir(parents=True, exist_ok=True)
            trace = traces[0]
            # Dtypes chosen to keep the file small: at float32 throughout a trace was 206MB,
            # and eight workers writing those saturated the shared NFS -- seven Isaac Sim
            # tasks died in the same second and the whole 246GB round was unusable because
            # no episode ever finished to label it.
            #   chain        bf16 : the sampler produced it in bf16, so this is lossless
            #   log_probs    f32  : gaussian_log_prob computes in f32 and the PPO ratio is
            #                       exp(current - old); rounding it would bias every update
            #   logprob_mask bool : it only ever holds 0/1
            #   data_batch   bf16 : dominated by the 33-frame video conditioning (151MB at
            #                       f32); the model runs bfloat16 anyway
            def _shrink(v):
                if not isinstance(v, torch.Tensor):
                    return v
                v = v.detach().cpu()
                return v.to(torch.bfloat16) if v.is_floating_point() else v

            # The 33-frame video slot is 70% of the file and 32 of its frames are constant
            # padding -- measured 2026-08-15 across both samplers and every chunk depth
            # (0/6/12/18, i.e. sim steps 0 to ~576 of a 600-step episode): only frame 0 ever
            # carries an image. Storing frame 0 plus the pad value takes the video from
            # 75.6 MiB to 2.3 MiB with a byte-identical reconstruction, which is what makes a
            # stride-1 collection affordable at all -- and write volume is not academic here,
            # it is what saturated the NFS and cost a 246 GB round.
            #
            # video_frames / video_pad are the reconstruction recipe. Their ABSENCE marks an
            # old-format trace, so every collection made before this stays readable.
            def _thin_video(db: dict[str, Any]) -> dict[str, Any]:
                raw = db.get("video")
                t = raw[0] if isinstance(raw, list) and raw else raw
                if not isinstance(t, torch.Tensor) or t.dim() != 5 or t.shape[2] < 2:
                    return db
                tail = t[:, :, 1:]
                pad = float(tail.min())
                if float(tail.max()) != pad:      # not constant -- keep every frame
                    return db
                head = t[:, :, :1].contiguous()
                out = dict(db)
                out["video"] = [head] if isinstance(raw, list) else head
                out["video_frames"] = int(t.shape[2])
                out["video_pad"] = pad
                return out

            payload = {
                "rollout_id": str(rollout_id),
                "seed": int(seed),
                "chain": trace.chain.detach().to(torch.bfloat16).cpu(),
                "log_probs": trace.log_probs.detach().to(torch.float32).cpu(),
                "logprob_mask": trace.logprob_mask.detach().bool().cpu(),
                "sigmas": trace.sigmas.detach().to(torch.float32).cpu(),
                "noise_scale": float(trace.noise_scale),
                # None for an all-stochastic chain (every collection before 2026-08-14);
                # an int under --sampler-single-stochastic-step, and then it is the only
                # transition the trainer may score.
                "denoise_idx": trace.denoise_idx,
                # None unless --sampler-flow-sde was passed. The trainer reads the kernel off this
                # rather than off its own CLI, so the two cannot disagree.
                "flow_sde_noise_level": trace.flow_sde_noise_level,
                "flow_sde_renorm": trace.flow_sde_renorm,
                "flow_sde_action_only": trace.flow_sde_action_only,
                "flow_sde_real_action_dim": trace.flow_sde_real_action_dim,
                "flow_sde_action_pad_dim": trace.flow_sde_action_pad_dim,
                # Kernel identity: the trainer reads the per-column scale off the data, so a
                # config that disagrees with the collection cannot silently score a different
                # distribution.
                "flow_sde_dim_scale": trace.flow_sde_dim_scale,
                "data_batch": _thin_video({
                    k: ([_shrink(x) for x in v] if isinstance(v, list) else _shrink(v))
                    for k, v in data_batch.items()
                }),
            }
            # khy5630 2026-10-11: OPSD 는 x0(=chain[-1]) 에서 임의 t 로 다시 노이즈를 입혀 학습하므로
            #   전체 체인이 필요하다. COSMOS_DUMP_FULL_CHAIN=1 이면 슬림화를 건너뛴다(청크당 ~5.7MB).
            _write_payload(str(rollout_id),
                           payload, out)
        except Exception as e:  # noqa: BLE001 -- capture must never break serving
            log.warning(f"[robolab-policy-server] failed to dump trace {rollout_id!r}: {e}")

    def _infer_opsd_batch(self, reqs: list[dict[str, Any]]) -> dict[str, Any]:
        """{"opsd_batch": [req, ...]} -> {"actions": [chunk, ...], "seeds": [...]}.

        ⚠ 수집(rollout_dump_dir)은 샘플별 체인 포획이 필요해 묶지 않는다 — 직렬로 돈다.
        ⚠ midtrain 행동공간은 요청별 eef 포즈 후처리가 있어 역시 직렬.
        둘 다 결과가 직렬과 같아야 한다: 시드를 같은 횟수만큼 전진시킨다.
        """
        if not reqs:
            return {"actions": [], "seeds": []}
        if self.cfg.rollout_dump_dir or self.cfg.action_space == "midtrain" or len(reqs) == 1:
            outs = [self.infer(o) for o in reqs]
            return {"actions": [o["action"] for o in outs], "seeds": [None] * len(outs)}

        samples = [self._build_sample(o) for o in reqs]
        data_batch = _build_data_batch_from_samples(samples)
        seeds = [self._next_seed() for _ in reqs]
        log.info(f"[batch] B={len(reqs)} seeds={seeds[0]}..{seeds[-1]}")
        sampler = (self._build_stochastic_sampler(seeds[0], data_batch)
                   if self.cfg.stochastic_sampler else None)
        with self._lock:
            with torch.inference_mode():
                samples_out = self.model.generate_samples_from_batch(
                    data_batch,
                    sampler=sampler,
                    guidance=self.cfg.guidance,
                    seed=seeds,
                    num_steps=self.cfg.num_steps,
                    shift=self.cfg.shift,
                    **{},
                )
        acts = []
        for i in range(len(reqs)):
            a = samples_out["action"][i][:, : self.cfg.action_dim]
            a = a[self.cfg.history_length :]
            a = a.detach().cpu().numpy()
            a[:, -1] = 1.0 - a[:, -1]
            acts.append(a)
        return {"actions": acts, "seeds": seeds}

    def _opsd_attn_install(self):
        """리즈너 attention 후크를 한 번 설치한다(요청이 있을 때만)."""
        if getattr(self, "_attn_installed", False):
            return
        import cosmos_framework.model.generator.mot.unified_mot as UM
        import json as _js
        lm = self.model.net.language_model
        self._attn_lm = lm
        self._attn_cap = {"ids": None, "grid": None, "pre": {}, "dec": {}, "on": False}
        cap = self._attn_cap
        _orig_gen = lm.generate_reasoner_text
        def _gen_wrap(*a, **k):
            if cap["on"]:
                cap["ids"] = k["input_ids"].detach().cpu(); cap["grid"] = None if k.get("image_grid_thw") is None else k["image_grid_thw"].detach().cpu()
                cap["pre"] = {}; cap["dec"] = {}; cap["wrd"] = {}
                cap["wpos"] = None
                if cap.get("heads") is not None and cap.get("word"):
                    cap["wpos"] = self._opsd_attn_wordpos(cap["ids"][0], cap["word"])
            return _orig_gen(*a, **k)
        lm.generate_reasoner_text = _gen_wrap
        AttnCls = type(lm.model.layers[0].self_attn)
        _orig_rf = AttnCls.reasoner_forward
        def _rf(mod, hidden_states, cos, sin, cache, layer_idx):
            if not cap["on"]:
                return _orig_rf(mod, hidden_states, cos, sin, cache, layer_idx)
            B, T, _ = hidden_states.shape; H = mod.num_attention_heads; Hk = mod.num_key_value_heads; D = mod.head_dim
            q = mod.q_proj(hidden_states).view(B, T, H, D); k = mod.k_proj(hidden_states).view(B, T, Hk, D); v = mod.v_proj(hidden_states).view(B, T, Hk, D)
            q = mod.q_norm(q); k = mod.k_norm(k)
            q, k = mod._apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            if cache is not None:
                k_full, v_full = cache.update(layer_idx, k, v)
            else:
                k_full, v_full = k, v
            if cap.get("heads") is not None and layer_idx in cap["heads"]:
                # p14 (2026-11-13): 선택한 헤드만, 헤드별 행을 따로 저장 (OPSD_ATTN_HEADS 일 때만)
                with torch.no_grad():
                    hs = cap["heads"][layer_idx]
                    kk = k_full.repeat_interleave(H // Hk, dim=2).float()[0][:, hs]       # [S, nh, D]
                    if T == 1:
                        sc = torch.einsum("hd,shd->hs", q[0, 0][hs].float(), kk) * mod.scaling
                        cap["dec"].setdefault(layer_idx, []).append(torch.softmax(sc, -1).cpu())
                    else:
                        sc = torch.einsum("hd,shd->hs", q[0, T - 1][hs].float(), kk) * mod.scaling
                        cap["pre"].setdefault(layer_idx, []).append(torch.softmax(sc, -1).cpu())
                        wp = cap.get("wpos")
                        if wp is not None:
                            sc = torch.einsum("hd,shd->hs", q[0, wp][hs].float(), kk) * mod.scaling
                            sc[:, wp + 1:] = float("-inf")
                            cap["wrd"].setdefault(layer_idx, []).append(torch.softmax(sc, -1).cpu())
            elif layer_idx in cap["layers"]:
                with torch.no_grad():
                    kk = k_full.repeat_interleave(H // Hk, dim=2).float()
                    if T == 1:
                        qq = q.float()
                        sc = torch.einsum("bthd,bshd->bhts", qq, kk) * mod.scaling
                        pr = torch.softmax(sc, dim=-1).mean(1)[0, 0].cpu()      # [Tt] (B=1 가정)
                        cap["dec"].setdefault(layer_idx, []).append(pr)
                    else:
                        qq = q[:, -1:, :, :].float()                             # 프롬프트 마지막 토큰(답 첫 토큰 예측 위치)
                        sc = torch.einsum("bthd,bshd->bhts", qq, kk) * mod.scaling
                        pr = torch.softmax(sc, dim=-1).mean(1)[0, 0].cpu()
                        cap["pre"].setdefault(layer_idx, []).append(pr)
            is_causal = T > 1 and k_full.shape[1] == T
            out = UM.imaginaire_attention(query=q, key=k_full, value=v_full, is_causal=is_causal, causal_type=UM.CausalType.DontCare if is_causal else None, scale=mod.scaling)
            return mod.o_proj(out.reshape(B, T, H * D))
        AttnCls.reasoner_forward = _rf
        cfg = _js.load(open(os.path.join(self.cfg.checkpoint_path, "config.json")))
        self._attn_img_tok = int(cfg["image_token_id"])
        self._attn_installed = True
        log.info("[attn] 리즈너 attention 후크 설치")

    def _opsd_attn_wordpos(self, ids, word):
        """p14: 질문 속 단어 토큰 위치. 숫자는 ' number' 바로 뒤(1-2 토큰 안), 그 외는 마지막 일치. 못 찾으면 None(→ last)."""
        tok = self.model.vlm_processor.tokenizer
        strs = [tok.decode([int(i)]) for i in ids.tolist()]
        w = str(word).strip().lower()
        if w.isdigit():
            for a_ in [i for i, s_ in enumerate(strs) if s_.strip().lower() in ("number", "digit")]:
                for j in range(a_ + 1, min(a_ + 3, len(strs))):
                    if strs[j].strip() == w:
                        return j
        hits = [i for i, s_ in enumerate(strs) if s_.strip().lower() == w]
        return hits[-1] if hits else None

    def _opsd_attn_maps(self, reqs: list, max_new: int) -> dict:
        self._opsd_attn_install()
        from PIL import Image as _PI
        cap = self._attn_cap
        lay = os.environ.get("OPSD_ATTN_LAYERS", "19-25"); a_, b_ = [int(x) for x in lay.split("-")]
        cap["layers"] = set(range(a_, b_ + 1))
        # p14 (2026-11-13): OPSD_ATTN_HEADS="L:h,L:h,..." (0-based 층) → 그 헤드만 쓴다. 헤드마다 이미지 토큰 평균으로 나눠 더한다.
        #   src="word" 이면 질문 속 단어(rq["words"][i], 숫자는 ' number' 뒤 토큰) 위치의 query 를 쓴다. 미설정이면 기존 동작 그대로.
        def _parse_heads(_hs):
            if not _hs:
                return None
            d_ = {}
            for tok_ in str(_hs).split(","):
                l_, h_ = tok_.strip().split(":"); d_.setdefault(int(l_), []).append(int(h_))
            return d_
        _env_heads = _parse_heads(os.environ.get("OPSD_ATTN_HEADS", "").strip())
        _env_layers = set(cap["layers"])
        out_maps = []; grid = None
        with self._lock:
            for rq in reqs:
                im = _PI.fromarray(np.asarray(rq["image"]).astype(np.uint8)); maps_q = []
                # 요청별 헤드(rq["heads"]="L:h,...") 가 있으면 그것, 없으면 OPSD_ATTN_HEADS. 헤드 모드에선 층 평균 경로를 끈다.
                cap["heads"] = _parse_heads(rq.get("heads")) if rq.get("heads") else _env_heads
                cap["layers"] = set() if cap["heads"] is not None else _env_layers
                for pi_, p in enumerate(rq["prompts"]):
                    _ws = rq.get("words") or []
                    cap["word"] = str(_ws[pi_]) if pi_ < len(_ws) and _ws[pi_] is not None else None
                    cap["on"] = True
                    try:
                        with torch.no_grad():
                            self.model.generate_reasoner_text([p], max_new_tokens=max_new, images=[im])
                    finally:
                        cap["on"] = False
                    ids = cap["ids"][0]; g = cap["grid"]
                    pos = (ids == self._attn_img_tok).nonzero().flatten()
                    gh, gw = int(g[0, 1]) // 2, int(g[0, 2]) // 2
                    grid = [gh, gw]
                    acc = None; n = 0
                    src = rq.get("src", "dec")
                    if cap["heads"] is not None:
                        store = cap["wrd"] if (src == "word" and cap["wrd"]) else (cap["pre"] if src in ("last", "word") else cap["dec"])
                        for L, rows in store.items():
                            v = torch.stack([r_[:, pos] for r_ in rows], 0).mean(0)       # [nh, n_img] (dec: 단계 평균)
                            v = v / v.mean(1, keepdim=True).clamp_min(1e-12)
                            acc = v.sum(0) if acc is None else acc + v.sum(0)
                        maps_q.append(acc.numpy().reshape(gh, gw).tolist())
                        continue
                    for L, rows in (cap["pre"] if src == "last" else cap["dec"]).items():
                        for r in rows:
                            v = r[pos]
                            acc = v if acc is None else acc + v; n += 1
                    m = (acc / max(1, n)).numpy().reshape(gh, gw)
                    maps_q.append(m.tolist())
                out_maps.append(maps_q)
        return {"maps": out_maps, "grid": grid}

    def _opsd_sam_auto(self, reqs: list) -> dict:
        from PIL import Image as _PI
        if getattr(self, "_opsd_mgen", None) is None:
            from transformers import pipeline as _pl
            self._opsd_mgen = _pl("mask-generation", model='facebook/sam-vit-base', device=torch.device("cuda:0"))
            self._opsd_mgen.model.to("cuda:0"); self._opsd_mgen.device = torch.device("cuda:0")
            log.info(f"[robolab-policy-server] SAM 자동분할 적재: {'facebook/sam-vit-base'}")
        amin, amax, fill = 0.0012, 0.03, 0.55
        out = []
        for q in reqs:
            im = _PI.fromarray(np.asarray(q["image"]).astype(np.uint8)); W, H = im.size
            with self._lock:
                with torch.no_grad():
                    ms = [np.asarray(m, bool) for m in self._opsd_mgen(im, points_per_batch=64)["masks"]]
            keep = []
            for m in sorted(ms, key=lambda m_: -int(m_.sum())):
                ar = m.sum() / float(H * W)
                if not (amin <= ar <= amax):
                    continue
                ys, xs = np.nonzero(m); bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
                if not (0.4 <= bw / bh <= 2.5) or m.sum() / float(bw * bh) < fill:
                    continue
                if any((m & k_).sum() >= 0.6 * min(m.sum(), k_.sum()) for k_ in keep):
                    continue
                keep.append(m)
            out.append([m.astype(np.uint8) for m in keep])
        return {"masks": out}

    def _opsd_sam_points(self, reqs: list) -> dict:
        from PIL import Image as _PI
        if getattr(self, "_opsd_sam", None) is None:
            from transformers import SamModel, SamProcessor
            self._opsd_sam = (SamModel.from_pretrained('facebook/sam-vit-base').to("cuda").eval(), SamProcessor.from_pretrained('facebook/sam-vit-base'))
            log.info(f"[robolab-policy-server] SAM 적재: {'facebook/sam-vit-base'}")
        sam, proc = self._opsd_sam
        out_m, out_s = [], []
        for q in reqs:
            im = _PI.fromarray(np.asarray(q["image"]).astype(np.uint8)); W, H = im.size
            pts = [[float(x), float(y)] for x, y in q["points"]]
            if not pts:
                out_m.append([]); out_s.append([]); continue
            inp = proc(im, input_points=[[[p_] for p_ in pts]], return_tensors="pt").to("cuda")
            with torch.no_grad():
                emb = sam.get_image_embeddings(inp["pixel_values"])
                o = sam(image_embeddings=emb, input_points=inp["input_points"], multimask_output=True)
            ms = proc.image_processor.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0]
            sc = o.iou_scores[0].cpu().numpy()
            mm, ss = [], []
            for i in range(len(pts)):
                # 물체 하나: 점수 0.7 이상·넓이 상한 아래·꽉참(OPSD_SAM_FILL) 이상 중 점수가 가장 높은 것(가장 큰 것을 고르면 가까이서 옆 물체까지 붙은 덩어리를 골랐다)
                def _fill(m_):
                    ys_, xs_ = np.nonzero(m_)
                    return 0.0 if len(xs_) == 0 else float(len(xs_)) / float((xs_.max() - xs_.min() + 1) * (ys_.max() - ys_.min() + 1))
                cand = [j for j in range(ms.shape[1]) if sc[i, j] >= 0.7 and int(ms[i, j].sum()) <= 0.04 * H * W and _fill(ms[i, j].numpy()) >= 0.45]
                # 점수가 최고점과 비슷한(OPSD_SAM_DSC=0.12 안) 후보 중 가장 큰 것: 아주 가까울 때 숫자 획 조각보다 큐브 전체
                if cand:
                    _best = max(float(sc[i, j_]) for j_ in cand); 
                    j = max([j_ for j_ in cand if float(sc[i, j_]) >= _best - 0.12], key=lambda j_: int(ms[i, j_].sum()))
                else:
                    j = int(np.argmax(sc[i]))
                mm.append(ms[i, j].numpy().astype(np.uint8)); ss.append(float(sc[i, j]))
            out_m.append(mm); out_s.append(ss)
        return {"masks": out_m, "scores": out_s}

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        if isinstance(obs, dict) and "opsd_batch" in obs:
            return self._infer_opsd_batch(list(obs["opsd_batch"]))
        if isinstance(obs, dict) and "opsd_attn_batch" in obs:
            # 리즈너 attention 지도: [{"image": uint8[H,W,3], "prompts": [str,...]}] → {"maps": [[grid(gh*gw) per prompt] ...], "grid": [gh, gw]}
            #   지도 = 답 생성 토큰(decode)들이 이미지 토큰에 보내는 attention의 헤드 평균을 OPSD_ATTN_LAYERS(기본 19-25) 층에서 평균한 것
            return self._opsd_attn_maps(list(obs["opsd_attn_batch"]), int(obs.get("max_new", 6)))
        if isinstance(obs, dict) and "opsd_sam_auto" in obs:
            # SAM 자동 분할 → 색 무관 모양 거르기(넓이·비율·꽉참) → 포함된 작은 조각 제거: [{"image"}] → {"masks": [[uint8[H,W] ...]]}
            return self._opsd_sam_auto(list(obs["opsd_sam_auto"]))
        if isinstance(obs, dict) and "opsd_sam_points" in obs:
            # SAM 점 프롬프트(색 규칙 대신 모양 따기): [{"image": uint8[H,W,3], "points": [[x,y],...]}] → {"masks": [[uint8[H,W] per point] ...], "scores": [[float]...]}
            return self._opsd_sam_points(list(obs["opsd_sam_points"]))
        if isinstance(obs, dict) and "opsd_reason_batch" in obs:
            # 리즈너(und 경로) 질의: [{"prompt": str, "image": uint8[H,W,3]}, ...] → {"texts": [str, ...]}
            from PIL import Image as _PI
            _rq = list(obs["opsd_reason_batch"])
            _ims = [_PI.fromarray(np.asarray(q["image"]).astype(np.uint8)) for q in _rq]
            _ps = [str(q["prompt"]) for q in _rq]
            with self._lock:
                with torch.no_grad():
                    _r = self.model.generate_reasoner_text(_ps, max_new_tokens=int(obs.get("max_new", 100)), images=_ims)
            return {"texts": [str(x) for x in _r]}
        sample = self._build_sample(obs)
        data_batch = _build_data_batch_from_sample(sample)
        seed = self._next_seed()
        log.info(f"[robolab-policy-server] prompt={data_batch['ai_caption'][0]!r} seed={seed}")

        # RL rollout capture. The openpi wire format carries one observation in and one
        # action chunk out, so the chain does NOT go back over the websocket -- it is
        # dropped on a shared filesystem instead, which is the transport
        # ``cosmos_framework.rl.rollout`` was designed for. The join key is the caller's
        # ``rollout_id``; the sim client stamps it with (task, run, env, step) and the
        # collector later attaches the episode's success from episode_results.jsonl.
        rollout_id = obs.get("rollout_id") if self.cfg.rollout_dump_dir else None
        # khy5630 2026-10-11: 우리 RoboLab 클라이언트는 `opsd_trace_tag`("{TAG}/env{NN}") 만 보낸다.
        #   서버가 태그별 청크 순번을 세어 hj 형식 "{TAG}_env{NN}_chunk{NNNN}" 으로 만든다.
        if rollout_id is None and self.cfg.rollout_dump_dir and obs.get("opsd_trace_tag"):
            _t = str(obs["opsd_trace_tag"]).replace("/", "_")
            if not hasattr(self, "_opsd_chunk_ctr"):
                self._opsd_chunk_ctr = {}
            _n = self._opsd_chunk_ctr.get(_t, 0); self._opsd_chunk_ctr[_t] = _n + 1
            rollout_id = f"{_t}_chunk{_n:04d}"
        # A deterministic chain has no density, so a dumped trace would carry an all-zero
        # logprob_mask and the trainer would drop every chunk of it -- silently, hours later.
        # Refused here instead.
        if rollout_id is not None and self.cfg.sampler_deterministic:
            rollout_id = None
        if rollout_id is not None and not self._dump_this_chunk(rollout_id):
            rollout_id = None
        sampler = (self._build_stochastic_sampler(seed, data_batch)
                   if self.cfg.stochastic_sampler else None)
        if rollout_id is not None and sampler is not None:
            sampler.begin_capture()

        with self._lock:
            with torch.inference_mode():
                samples = self.model.generate_samples_from_batch(
                    data_batch,
                    sampler=sampler,
                    guidance=self.cfg.guidance,
                    seed=[seed],
                    num_steps=self.cfg.num_steps,
                    shift=self.cfg.shift,
                )
        if rollout_id is not None and sampler is not None:
            self._dump_trace(rollout_id, sampler, data_batch, seed)

        action = samples["action"][0][:, : self.cfg.action_dim]  # [T,D]
        action = action[self.cfg.history_length :]  # [T2,D]
        action_np = action.detach().cpu().numpy()  # [T2,D]
        action_np[:, -1] = 1.0 - action_np[:, -1]

        if self.cfg.action_space == "midtrain":
            eef_pos = _ensure_2d_float_array(obs["observation/eef_pos"], "observation/eef_pos", 3)
            eef_quat = _ensure_2d_float_array(obs["observation/eef_quat"], "observation/eef_quat", 4)
            initial_pose = np.eye(4, dtype=np.float32)
            initial_pose[:3, :3] = convert_rotation(eef_quat[-1], "quat_xyzw", "matrix")
            initial_pose[:3, 3] = eef_pos[-1]
            abs_pose = pose_rel_to_abs(
                action_np[:, :9],
                rotation_format="rot6d",
                pose_convention="backward_framewise",
                initial_pose=initial_pose,
            )
            position = abs_pose[1:, :3, 3]
            quat_xyzw = convert_rotation(abs_pose[1:, :3, :3], "matrix", "quat_xyzw")
            action_np = np.concatenate([position, quat_xyzw, action_np[:, 9:]], axis=-1)

        outputs: dict[str, Any] = {"action": action_np}
        if self.cfg.decode_video:
            pred_vision_latent = samples["vision"][0]  # [C,T,H,W]
            video = self.model.decode(pred_vision_latent)  # [1,C,T,H,W]
            video = ((video[0].clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 3, 0)  # [T,H,W,3]
            outputs["video"] = video.detach().cpu().numpy()
        return outputs


def serve(args: RobolabServerArgs) -> None:
    hostname = socket.gethostname()
    log.info(f"[robolab-policy-server] starting host={hostname} bind={args.host}:{int(args.port)}")
    _E2_install_drain()
    service = RobolabPolicyService(args)
    local_ip = get_local_ip()
    log.info(f"[robolab-policy-server] Server accessible at: ws://{local_ip}:{int(args.port)}/")
    log.info(f"[robolab-policy-server] Health check: http://{local_ip}:{int(args.port)}/healthz")
    server_cls = _load_openpi_websocket_policy_server()
    server_cls(policy=service, host=args.host, port=int(args.port), metadata={}).serve_forever()


def main() -> None:
    cascade_subcommand_args = getattr(
        tyro.conf,
        "CascadeSubcommandArgs",
        tyro.conf.ConsolidateSubcommandArgs,
    )
    args = tyro_cli(
        RobolabServerArgs,
        description=__doc__,
        config=(
            tyro.conf.OmitArgPrefixes,
            cascade_subcommand_args,
            tyro.conf.OmitSubcommandPrefixes,
        ),
    )
    serve(args)


if __name__ == "__main__":
    main()
