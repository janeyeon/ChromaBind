# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
from robolab.core.isaaclab3_compat import install_quat as _il3_install_quat
_il3_install_quat()


# ── 사이드 카메라 해상도 분리 (2026-10-09, khy5630) ─────────────────────────────
#   over_shoulder_left/right 는 정책에 들어갈 때 **어차피 절반으로 줄여진다**
#   (RoboLab/policies/cosmos3/client.py:_pack_request — wrist 는 360x640 그대로,
#    left/right 는 F.interpolate 로 180x320 으로 줄여 아래에 붙인다 → 합성 540x640).
#   그래서 사이드 두 대를 처음부터 작게 렌더하면 렌더 픽셀이 691k → 346k (−50%) 가 된다.
#   ⚠ 기본값은 ROBOLAB_CAM_H/W 를 그대로 따라가므로 **아무것도 설정 안 하면 동작이 동일하다**.
#      ROBOLAB_SIDE_CAM_H / ROBOLAB_SIDE_CAM_W 를 줄 때만 갈라진다.
#   ⚠ 네이티브 저해상도 렌더와 고해상도 다운샘플은 안티앨리어싱이 달라 **픽셀이 같지 않다**.
#      관측이 바뀌므로 성공률 A/B 없이 기본값으로 바꾸지 마라.
# ── GT 분할 마스크 (2026-11-04 19:25, khy5630) ────────────────────────────────
#   HSV 로 물체를 찾던 걸 그만둔다. 시뮬레이터는 **물체별 마스크를 그냥 준다**.
#   (HSV 는 두 번 엉뚱한 걸 잡았다 — 나무 벽결, 초록 컵.)
#   ROBOLAB_SEG=1 일 때만 켜진다. 기본값에서는 data_types 가 전과 **완전히 동일**하다.
def _seg_on() -> bool:
    return True


def _dtypes() -> list:
    return ["rgb", "instance_id_segmentation_fast"] if _seg_on() else ["rgb"]


def _side_cam_h() -> int:
    return 360


def _side_cam_w() -> int:
    return 640


@configclass
class OverShoulderLeftCameraCfg:
    """Left over-shoulder camera, matching DROID exterior_image_1_left placement.

    Mounted to the left of the robot workspace at (0.05, 0.57, 0.66).
    Look direction: (0.63, -0.48, -0.62) — looking right-and-down toward workspace.
    """
    over_shoulder_left_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/over_shoulder_left_camera",
        height=_side_cam_h(),
        width=_side_cam_w(),
        data_types=_dtypes(),
        colorize_instance_id_segmentation=False,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.05, 0.57, 0.66), rot=(-0.393, -0.195, 0.399, 0.805), convention="opengl"
        ),
    )


@configclass
class OverShoulderRightCameraCfg:
    """Right over-shoulder camera, matching DROID exterior_image_2_left placement.

    Mirror of OverShoulderLeftCameraCfg across the XZ plane (Y → -Y).
    Mounted to the right of the robot workspace at (0.05, -0.57, 0.66).
    Look direction: (0.628, +0.490, -0.606) — looking left-and-down toward workspace.
    Up direction in world: (0.477, +0.372, +0.796) — Z component positive (upright image).

    Derivation: the correct XZ mirror requires det(R) = +1. The rotation matrix columns are
    the XZ-mirrored left-camera basis vectors with the right-vector sign corrected for
    right-handedness. Converting that matrix to quaternion gives (0.805, 0.399, -0.195, -0.393).
    """
    over_shoulder_right_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/over_shoulder_right_camera",
        height=_side_cam_h(),
        width=_side_cam_w(),
        data_types=_dtypes(),
        colorize_instance_id_segmentation=False,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.05, -0.57, 0.66), rot=(0.805, 0.399, -0.195, -0.393), convention="opengl"
        ),
    )


@configclass
class HeadCameraCfg:
    """Front-facing overhead camera, simulating an operator's head/eye view.

    Positioned 1.5 m in front of and 1.0 m above the robot, looking back toward
    the workspace.  Look direction: (-0.83, 0, -0.55) — straight-on frontal view.
    Rotation computed as pure Y-axis rotation mapping camera -Z to look direction:
    q = (0, sin(28.3°), 0, cos(28.3°)) = (0, 0.474, 0, 0.881).
    """
    head_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/head_camera",
        height=360,
        width=640,
        data_types=_dtypes(),
        colorize_instance_id_segmentation=False,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(1.5, 0.0, 1.0), rot=(0.0, 0.474, 0.0, 0.881), convention="opengl"
        ),
    )



################################################################################
# Egocentric cameras
################################################################################
@configclass
class EgocentricWideAngleCameraCfg:
    egocentric_wide_angle_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/egocentric_wide_angle_camera",
        height=360,
        width=640,
        data_types=_dtypes(),
        colorize_instance_id_segmentation=False,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.15, 0.0, 0.5), rot=(0.653, 0.271, -0.271, -0.653), convention="opengl"
        ),
    )


################################################################################
# Egocentric mirrored, means the camera is looking at the robot from the front,
# Assuming the robot is at origin.
################################################################################
@configclass
class EgocentricMirroredWideAngleHighCameraCfg:
   egocentric_mirrored_wide_angle_high_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/egocentric_mirrored_wide_angle_high_camera",
        height=360,
        width=640,
        data_types=_dtypes(),
        colorize_instance_id_segmentation=False,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.9, 0, 1), rot=(0.653, 0.271, 0.271, 0.653), convention="opengl"
        ),
    )

@configclass
class EgocentricMirroredWideAngleCameraCfg:
   egocentric_mirrored_wide_angle_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/egocentric_mirrored_wide_angle_camera",
        height=360,
        width=640,
        data_types=_dtypes(),
        colorize_instance_id_segmentation=False,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.9, 0, 0.5), rot=(0.653, 0.271, 0.271, 0.653), convention="opengl"
        ),
    )

@configclass
class EgocentricMirroredCameraCfg:
   egocentric_mirrored_camera = TiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/egocentric_mirrored_camera",
    # height=int(os.environ.get('ROBOLAB_CAM_H','720')),
    # width=int(os.environ.get('ROBOLAB_CAM_W','1280')),
    height = 480,
    width = 864,
    data_types=_dtypes(),
        colorize_instance_id_segmentation=False,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=24.0,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        vertical_aperture=15.29,
    ),
    offset=TiledCameraCfg.OffsetCfg(
        pos=(1.5, 0.0, 1.0),
        rot=(0.653, 0.271, 0.271, 0.653),
        convention="opengl"
    ),
)
