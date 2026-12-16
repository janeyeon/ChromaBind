# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# distractors.py — 장면에 **눈에 보이는 방해 물체**를 얹는다 (2026-09-24, khy5630).
#
#   목적: 학습한 ID 과제에서 목표·용기·지시문·판정기를 **그대로 두고** 방해 물체만 더해
#         "가야 할 goal 로 여전히 가는가" 를 잰다.
#
#   기존 장면 물체는 통짜 USD 안의 prim 을 `spawn=None` 으로 참조한다. 여기서 더하는 물체는
#   장면 USD 밖이므로 **자기 spawn 을 갖는 별도 prim** 으로 띄운다(IsaacLab 표준 경로).
#   prim_path 는 장면과 겹치지 않게 `{ENV_REGEX_NS}/distractor_<i>` 로 둔다.
#
#   ⚠ 이 코드베이스에 선례가 없다. 쓰기 전에 반드시 IsaacSim 스모크로 확인할 것.
import os


# (이름, usd 상대경로) — 크기·질량이 작고 집기 쉬운 소품 3종. 네 장면에 동일하게 쓴다.
DISTRACTOR_SET = [
    ("dist_block", "assets/objects/basic/blue_block.usd"),
    ("dist_spoon", "assets/objects/handal/spoon.usd"),
    ("dist_can",   "assets/objects/hope/canned_mushrooms.usd"),
]


def _root() -> str:
    """OBJECT_DIR(= <root>/assets/objects) 에서 루트를 얻는다 (robolab/constants.py:17)."""
    from robolab.constants import OBJECT_DIR
    return os.path.dirname(os.path.dirname(OBJECT_DIR))


def add_distractors(scene_cfg, positions, z=None, names=None):
    """`import_scene` 결과에 방해 물체를 얹어 같은 configclass 를 돌려준다.

    positions: [(x, y, z), ...] — 길이가 곧 방해 물체 수. DISTRACTOR_SET 을 순환해 쓴다.
    """
    from isaaclab.assets import RigidObjectCfg
    import isaaclab.sim as sim_utils

    root = _root()
    added = []
    for i, pos in enumerate(positions):
        nm, rel = DISTRACTOR_SET[i % len(DISTRACTOR_SET)]
        nm = (names[i] if names else f"{nm}_{i}")
        usd = os.path.join(root, rel)
        cfg = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{nm}",
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False, max_depenetration_velocity=1.0),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(pos), rot=(1.0, 0.0, 0.0, 0.0),
                lin_vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0)),
        )
        setattr(scene_cfg, nm, cfg)
        added.append(nm)
    print(f"[distractors] 추가 {added}", flush=True)
    return scene_cfg
