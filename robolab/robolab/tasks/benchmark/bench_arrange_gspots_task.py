import os
# 2026-11-14 13:55 · 정적 회색 자리 장면(사용자 14:00: 에피소드 중 시뮬 변경 금지, 강조는 정책 화면에만 — robolab/eval/redfill.py)
# SPDX-License-Identifier: Apache-2.0
"""B1 자리판(2026-11-12 16:50): 빨간 자리 4곳(12cm 간격, 화면 위). 참고 사진에서 숫자 블록 1·2·3 이 그중 세 곳에 무작위로 놓여 있고, 흩은 뒤 사진대로 되돌린다.
  B1/B2 원판은 목표가 맨 나무 위 한 점이라 정책이 못 놓았고(B1 정답 계획도 0%), 색 블록 비교라 판단과 실행이 섞였다.
  숫자(리즈너가 잘 읽음) + 실물 빨간 자리(정책이 잘 놓음, B0)로 바꿔 판단만 남긴다.
(바탕) B3 숫자판(2026-11-12 12:40): 노란 숫자 블록(1~4, 숫자마다 2개). 줄 = 1·2·3·4 또는 4·3·2·1 에서 한 칸 빔, 정답 = 빠진 숫자.
  색판은 리즈너가 회색 칸 위 흰 블록을 못 읽어(색 정답 28%≈찍기) 판단이 막혔다. 숫자는 B0 에서 블록 배정 98/92/89% 로 잘 읽는다.
(이전) B3 위아래 바꾼 판(2026-11-12 10:10): 패턴 줄(회색 칸)을 로봇 가까이 x=0.38 에 두어 손목 화면 위쪽에 보이게 하고, 후보 블록은 x≈0.50(화면 가운데)에 둔다.
  원래 판은 줄이 x=0.60 이라 손목 화면 아래 그리퍼 손가락 뒤에 가려 리즈너가 줄을 못 봤다(색 정답 28% ≈ 찍기).
B3 패턴 빈칸 채우기: 회색 칸 4개에 A·B·A·B 색 패턴(한 칸 빔), 옆 후보 블록 중 알맞은 것을 빈칸에.
(아래는 원본 설명) 숫자 블록을 테이블 위 **표시된 자리**에 놓기 (2026-11-06 15:35).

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

BLOCKS = ['num1a', 'num1b', 'num2a', 'num2b', 'num3a', 'num3b', 'num4a', 'num4b']
SPOTS = []


@configclass
class BenchArrangeGSpotsTaskTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@dataclass
class BenchArrangeGSpotsTask(Task):
    # ⚠ 표시판은 **넣지 않는다**. contact_object_list 에 들어가면 프레임워크가
    #   접촉 센서를 붙이려다 깨진다("could not find any bodies with contact
    #   reporter API"). 표시판은 정적이고 접촉 감지가 필요 없다 —
    #   위치는 씬 좌표로 알고 있고, 칠은 GT 분할 마스크로 따로 받는다.
    contact_object_list = BLOCKS + ["table"]
    scene = import_scene("bench_spots_grey.usda", contact_object_list)
    terminations = BenchArrangeGSpotsTaskTerminations
    instruction = {
        "default": "Put each numbered block back on the red spot where it was in the reference photo",
    }
    episode_length_s: int = 90   # 90s = 1344스텝
    attributes = ['placement', 'reasoning']
