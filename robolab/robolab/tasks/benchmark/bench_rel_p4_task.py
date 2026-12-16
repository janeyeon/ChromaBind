import os
# 2026-11-14 13:55 · 정적 회색 자리 장면(사용자 14:00: 에피소드 중 시뮬 변경 금지, 강조는 정책 화면에만 — robolab/eval/redfill.py) · B4 표지 순서 정적 변형 p4
# SPDX-License-Identifier: Apache-2.0
"""B4 관계 놓기(2026-11-14 13:26, 사용자 지시): 지시문의 색 이름 → 그 색 표지 큐브 → 그 옆(로봇 쪽 반대편, +x 11cm) 자리.
장면 bench_rel.usda = 자리판(bench_spots.usda, 자리 spot_0..2 x=0.34, 18cm 간격) + 표지 큐브 lm_0..2(4.5cm, x=0.23, 고정 충돌체·강체 없음, 평색).
표지 색 순서는 env 마다 런타임에 displayColor 로 섞는다(opsd_planner OPSD_BENCH=b4). 블록 1·2·3(노란 숫자 블록) 은 집기 띠 x 0.44–0.47.
지시문 "Put block 1 on the spot next to the {c1} cube and block 2 on the spot next to the {c2} cube." (c1≠c2, 시드마다). 블록 3 은 방해물.
성공 단계 k = 블록 1..k 가 c_k 표지 옆 자리 6cm 안.
"""
from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.task import Task

BLOCKS = ['num1a', 'num1b', 'num2a', 'num2b', 'num3a', 'num3b', 'num4a', 'num4b']
SPOTS = []


@configclass
class BenchRelP4TaskTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@dataclass
class BenchRelP4Task(Task):
    # ⚠ 표시판은 **넣지 않는다**. contact_object_list 에 들어가면 프레임워크가
    #   접촉 센서를 붙이려다 깨진다("could not find any bodies with contact
    #   reporter API"). 표시판은 정적이고 접촉 감지가 필요 없다 —
    #   위치는 씬 좌표로 알고 있고, 칠은 GT 분할 마스크로 따로 받는다.
    contact_object_list = BLOCKS + ["table"]
    scene = import_scene("bench_rel_p4.usda", contact_object_list)
    terminations = BenchRelP4TaskTerminations
    instruction = {
        "default": "Put block 1 on the spot next to the red cube and block 2 on the spot next to the blue cube.",
    }
    episode_length_s: int = 90   # 90s = 1344스텝
    attributes = ['placement', 'reasoning']
