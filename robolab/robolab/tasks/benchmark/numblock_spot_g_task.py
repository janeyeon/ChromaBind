import os
# 2026-11-14 13:55 · 정적 회색 자리 장면(사용자 14:00: 에피소드 중 시뮬 변경 금지, 강조는 정책 화면에만 — robolab/eval/redfill.py)
# SPDX-License-Identifier: Apache-2.0
"""숫자 블록을 테이블 위 **표시된 자리**에 놓기 (2026-11-06 15:35).

벤치마크 설계(사용자):
  · 블록 넷은 **전부 같은 회색**이고 **숫자 1·2·3·4** 가 적혀 있다.
    숫자는 화면 덧칠이 아니라 **자산 텍스처**에 구워 넣었다
    (`assets/objects/numblock/textures/*_BaseColor.png`) — 조명·원근이 자연스럽다.
  · 통이 없다. 대신 테이블 위에 **빨간 표시판 세 개**(spot_left/mid/right)가
    실제 prim 으로 놓여 있다. 쌓는 게 아니라 **지정한 자리에 내려놓는** 과제다.
  · 숫자는 사람/reasoner 가 읽고, **행동 모델은 칠만 읽는다** — 지금 옮길 블록과
    지금 목표 자리는 런타임에 GT 마스크 틴트로 칠한다.

성공 판정은 바깥에서 좌표로 한다(블록 중심이 표시판 중심에서 얼마나 가까운가).
여기서는 시간 초과만 종료 조건으로 두고, 채점은 phase.jsonl 의 pos_* 로 한다.
"""
from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.task import Task

BLOCKS = ["red_block", "blue_block", "green_block", "yellow_block"]   # 겉보기는 1·2·3·4
SPOTS = ["spot_left", "spot_mid", "spot_right"]


@configclass
class NumBlockSpotGTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@dataclass
class NumBlockSpotGTask(Task):
    # ⚠ 표시판은 **넣지 않는다**. contact_object_list 에 들어가면 프레임워크가
    #   접촉 센서를 붙이려다 깨진다("could not find any bodies with contact
    #   reporter API"). 표시판은 정적이고 접촉 감지가 필요 없다 —
    #   위치는 씬 좌표로 알고 있고, 칠은 GT 분할 마스크로 따로 받는다.
    contact_object_list = BLOCKS + ["table"]
    scene = import_scene("numblock_spots_grey.usda", contact_object_list)
    terminations = NumBlockSpotGTerminations
    instruction = {
        "default": "Put the cyan block on the purple spot",
        "seq": "Place block 1, block 2 and block 3 on the three red spots in that order",
        "n1": "Put block 1 on the left spot",
        "n2": "Put block 2 on the middle spot",
        "n3": "Put block 3 on the right spot",
        "plain": "Put the block on the marked spot",
    }
    episode_length_s: int = 90   # 90s = 1344스텝
    attributes = ['placement', 'number']
