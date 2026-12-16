# SPDX-License-Identifier: Apache-2.0
"""opsd_planner.py — best-of-K 행동 탐색 교사 (env-var 게이트, 기본 no-op).

## 왜 언어가 아니라 행동을 고르는가

2026-09-30 실측으로 이 정책의 **지시문 채널이 거의 비어 있다**는 게 확인됐다.

  · 동작 프리미티브("왼쪽으로 가")가 행동을 바꾸는 크기 = 무의미한 문장("오늘 날씨가
    좋네요")과 같음(1.2×). 반대 명령쌍의 코사인이 **+0.5~+0.9** 로 같은 방향이다.
  · 의미 수준도 약하다 — 대상을 바꿔도(bbq병→머그) 문장을 고쳐 쓴 것의 **1.6배**뿐이고,
    null 문장이 2.2배로 그보다 더 흔든다.
  · 그래서 교사(default)와 학생(vague)의 속도 차이가 2.9% 밖에 안 됐고, 증류가
    여섯 번 실패했다.

결론: **프롬프트를 바꿔 더 나은 교사를 만드는 길은 막혀 있다.** 대신 같은 프롬프트로
행동 청크를 K개 뽑고(서버 시드가 질의마다 다르다) **굴려본 뒤 제일 나은 걸 실행한다.**
언어 채널을 전혀 쓰지 않으므로 위 약점을 통째로 비껴간다.

## 어떻게

재질의 경계(청크 `open_loop_horizon` 스텝)마다:

    상태 저장 → for k in 1..K: 청크 뽑기 → H스텝 굴리기 → 채점 → 상태 복원
              → 최고점 청크를 클라이언트 캐시에 심고 정상 진행

⚠ `env.reset_to` 는 장면만 되돌린다. `env.step` 이 바꾸는 **RoboLab 부기**
(`_frozen_envs`·`_env_results`·`_env_term_step`·`_since_freeze`·`_pre_step_frozen`·
`_has_stepped`)와 IsaacLab 의 `episode_length_buf` 는 직접 저장/복원해야 한다.
안 하면 시행 중 우연히 성공한 env 가 얼어붙은 채로 남아 에피소드가 오염된다.
recorder 도 시행 동안 무력화한다 — 안 그러면 되돌린 스텝이 기록에 남는다.

⚠ 채점은 **특권 정보**(sim 의 물체·그리퍼 좌표)다. 교사 전용이다. 학생 평가에 켜면
성공률이 오염된다 — `OPSD_PLAN_K` 를 학생 평가에 절대 설정하지 마라.

사용:
    OPSD_PLAN_K=4 ./policies/cosmos3/run.py ...
"""
from __future__ import annotations

import logging
import os
import pathlib
import sys

import torch

logger = logging.getLogger(__name__)

_PREFLIGHT = None      # None=미검사 · False=못씀 · (objs, container)=사용가능
_TIES = [0, 0]         # [동점으로 선택이 무의미했던 결정 수, 전체 결정 수]


# 시행 롤아웃 동안 **기록만** 막는다. 속성을 통째로 람다로 덮으면 안 된다 —
# IsaacLab 의 step 이 `len(recorder_manager.active_terms)` 를 부르므로 데이터 속성은
# 실물이어야 한다(2026-09-30: 통째 덮었다가 TypeError 로 터졌다).
# ⚠ `reset` 을 넣으면 안 된다 — dict 를 돌려주는 메서드라 None 을 주면 IsaacLab 의
#   `_reset_idx` 가 `self.extras["log"].update(None)` 에서 터진다(2026-09-30 실측).
#   **쓰기(기록/내보내기)만** 막는다.
_MUTE = ("record_pre_step", "record_post_step", "record_pre_reset", "record_post_reset",
         "flush_buffer", "export_episodes")


class _NoRecorder:
    """기록/변경 메서드만 no-op 으로 가리는 프록시. 나머지는 실물로 통과시킨다."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        if name in ('record_pre_step', 'record_post_step', 'record_pre_reset', 'record_post_reset', 'flush_buffer', 'export_episodes'):
            return lambda *a, **k: None
        return getattr(self._real, name)


def traj_enabled() -> int:
    """궤적 단위 best-of-K. 청크 단위(`OPSD_PLAN_K`)와 배타적으로 쓴다."""
    try:
        return 0
    except ValueError:
        return 0


def enabled() -> int:
    try:
        return 0
    except ValueError:
        return 0


def _snapshot(env):
    """장면 + RoboLab 부기 + 에피소드 시계를 전부 뜬다."""
    snap = {
        "scene": env.scene.get_state(is_relative=True),
        "ep_len": env.episode_length_buf.clone(),
        "frozen": env._frozen_envs.clone(),
        "pre_frozen": env._pre_step_frozen.clone(),
        "since": env._since_freeze.clone(),
        "results": dict(env._env_results),
        "term_step": dict(env._env_term_step),
        "stepped": env._has_stepped,
    }
    return snap


class _NoResetEvents:
    """복원 동안 `mode="reset"` 이벤트만 막는 event_manager 프록시.

    ⚠ 2026-09-30, 이게 best-of-K 를 45.8% → 8.3% 로 무너뜨린 원인이었다.
      `env.reset_to` → `_reset_idx` → `event_manager.apply(mode="reset")` 가 돌고,
      `OPSD_RAND_CAM` 이 등록한 `RandomizeCameraPoseUniform` 이 **reset 모드**라
      복원할 때마다 손목 카메라가 ±2cm 다시 추첨됐다. 그런데 `scene.get_state()` 는
      articulation·rigid_object·deformable_object 만 담고 **카메라(센서)는 안 담아서**
      되돌려지지 않는다. 결정마다 복원하니 한 에피소드에 카메라가 수십 번 튀었다 —
      정상 운용에서는 에피소드 시작에 **한 번만** 무작위화되고 그 뒤 고정이다.
      우리는 새 에피소드를 시작하는 게 아니라 정확한 상태로 되돌리는 중이므로
      reset 이벤트는 돌면 안 된다.
    """

    def __init__(self, real):
        self._real = real

    def apply(self, *a, **k):
        if k.get("mode") == "reset" or (a and a[0] == "reset"):
            return None
        return self._real.apply(*a, **k)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _restore(env, snap):
    em = env.event_manager
    try:
        env.event_manager = _NoResetEvents(em)
        obs, _ = env.reset_to(snap["scene"], None, is_relative=True)
    finally:
        env.event_manager = em
    env.episode_length_buf.copy_(snap["ep_len"])
    env._frozen_envs.copy_(snap["frozen"])
    env._pre_step_frozen.copy_(snap["pre_frozen"])
    env._since_freeze.copy_(snap["since"])
    env._env_results.clear(); env._env_results.update(snap["results"])
    env._env_term_step.clear(); env._env_term_step.update(snap["term_step"])
    env._has_stepped = snap["stepped"]
    return obs


def plan(env, env_cfg, client, obs, instruction, action_dim, K=None, horizon=None):
    """재질의가 필요한 env 들에 best-of-K 청크를 심는다. 새 obs 를 돌려준다.

    청크를 **심기만** 하므로 호출 측의 기존 `client.infer_batch(...)` 는 그대로 두면 된다
    (캐시가 차 있으면 `_needs_refresh` 이 False 라 서버를 다시 부르지 않는다).
    """
    K = K or enabled()
    # K=1 은 **대조군**이다 — 후보가 하나라 선택은 무의미하지만 저장→시행→복원 주기는
    # 똑같이 돈다. K=4 가 나빴을 때 그게 채점 탓인지 복원 탓인지 이걸로 가른다.
    if K < 1:
        return obs
    import plan_score

    need = [e for e in env.active_env_ids if client._needs_refresh(e)]
    if not need:
        return obs

    # 채점기를 못 쓰면 **계획하지 않는다**. 예전엔 예외를 삼켜 전부 -1e3 동점이 됐고,
    # 그러면 늘 첫 후보가 뽑혀 "탐색이 켜진 척" 하는 런이 나왔다(2026-09-30).
    global _PREFLIGHT
    if _PREFLIGHT is None:
        try:
            _PREFLIGHT = plan_score.preflight(env, env_cfg)
        except Exception as e:                       # noqa: BLE001
            _PREFLIGHT = False
            print(f"[OPSD_PLAN] ❌ 채점기를 쓸 수 없다 — 계획을 껐다: {e}", flush=True)
    if _PREFLIGHT is False:
        return obs
    objs, container = _PREFLIGHT

    H = int(getattr(client, "open_loop_horizon", 1))
    snap = _snapshot(env)
    rec = env.recorder_manager
    best: dict[int, tuple[float, object]] = {e: (-1e+18, None) for e in need}
    scores: dict[int, list[float]] = {}

    try:
        env.recorder_manager = _NoRecorder(rec)
        for k in range(K):
            # 후보를 새로 뽑는다 — 캐시를 비워야 서버를 다시 부르고, 시드가 달라진다.
            for e in need:
                client._chunks.pop(e, None)
                client._counters.pop(e, None)
            client.infer_batch(obs, instruction, env_ids=need)
            cand = {e: client._chunks[e].copy() for e in need if e in client._chunks}
            # ⚠ infer_batch 는 청크의 0번을 이미 꺼내 카운터를 1로 올려놓는다. 그대로 H번
            #   더 꺼내면 1..H 를 읽어 청크 길이(=H)를 넘는다(2026-09-30: IndexError 32/32).
            #   시행 롤아웃은 청크를 처음부터 재생해야 하므로 카운터를 0 으로 되돌린다.
            for e in need:
                if e in client._counters:
                    client._counters[e] = 0
            if len(cand) != len(need):
                logger.warning("[OPSD_PLAN] 후보 %d: 청크 %d/%d 만 받았다", k, len(cand), len(need))

            # H 스텝 굴린다. 계획 대상이 아닌 env 는 0 행동으로 둔다(어차피 되돌린다).
            for _h in range(H):
                acts = torch.zeros(env.num_envs, action_dim, device=env.device)
                for e in need:
                    if e in client._chunks:
                        acts[e] = torch.as_tensor(client._next_action(e), device=env.device)
                obs, _r, _t, _tr, _i = env.step(acts)

            sc = plan_score.progress_batch(env, env_cfg, need, objs, container)
            for e in need:
                if e in cand:
                    scores.setdefault(e, []).append(sc[e])
                    if sc[e] > best[e][0]:
                        best[e] = (sc[e], cand[e])
            obs = _restore(env, snap)
    finally:
        env.recorder_manager = rec

    picked = 0
    for e in need:
        chunk = best[e][1]
        if chunk is not None:
            client._chunks[e] = chunk
            client._counters[e] = 0
            picked += 1
    # logger.info 는 이 러너의 핸들러 설정에서 로그 파일까지 안 온다(2026-09-30 실측).
    # 계획기가 실제로 돌았는지 사후에 확인할 수 있어야 하므로 print 로 찍는다.
    # 동점 가드 — 후보 점수가 전부 같으면 선택이 일어나지 않은 것이다(채점기 고장의 신호).
    flat = sum(1 for e in need if len(set(round(v, 6) for v in scores.get(e, []))) <= 1)
    _TIES[0] += flat; _TIES[1] += len(need)
    spread = {e: round(max(scores[e]) - min(scores[e]), 4) for e in need if e in scores}
    print(f"[OPSD_PLAN] K={K} · env {picked}개 계획 · 최고점 "
          f"{ {e: round(best[e][0], 3) for e in need} } · 후보간 점수폭 {spread} "
          f"· 동점 {flat}/{len(need)} (누적 {_TIES[0]}/{_TIES[1]})", flush=True)
    if _TIES[1] >= 48 and _TIES[0] == _TIES[1]:
        print("[OPSD_PLAN] ❌ 모든 결정에서 후보가 동점이다 — 탐색이 무의미하다. 채점기를 확인하라.",
              flush=True)
    return obs


# ─────────────────────────────────────────────────────────────────────────────
# 궤적 단위 best-of-K  (OPSD_PLAN_TRAJ_K)
#
# 왜 청크 단위(OPSD_PLAN_K)를 버리는가 — 2026-09-30 실측:
#   K=0 45.8% · K=1(기계장치만, 선택 없음) 50.0~62.5% · **K=4(선택) 4.2~12.5%**
#   두 과제 모두 p≈0.003/0.011 로 유의하게 악화. 기계장치는 무죄고 **선택이 유죄**였다.
#   원인은 채점의 근시안이다. `in_contact` 가 **스치기만 해도** 파지로 쳐서 점수가
#   −거리에서 PHASE−거리(≈+9.9)로 점프하는 바람에, "32스텝 안에 병을 건드리는" 후보가
#   "조심스럽게 접근 중"인 후보를 이겼다. 결정의 12% 에서 이 단계 경계가 승부를 갈랐고,
#   승리 후보의 27% 가 '접촉' 후보였다. 병을 쓰러뜨린 쪽이 최고점을 받은 것이다.
#
# 그래서 채점을 **진짜 성공**으로 바꾼다. 에피소드 첫 결정에서 K개 궤적을 **끝까지**
# 굴려보고 성공한 것을 고른다. 근시안이 원천적으로 사라진다.
#   · 아무도 성공 못 하면 **후보 0번을 그대로 쓴다** — 선택을 안 하는 것과 같다.
#     실패한 것들 중에 "제일 가까운 것"을 고르면 위의 보상 해킹이 되살아나므로,
#     이 실험은 "탐색이 원래 실패했을 에피소드를 건져내는가"만 묻는다.
#   · 고른 궤적은 **기록해 둔 행동열을 그대로 재생**한다(정책 재질의 없음). 시드 재현에
#     기대지 않으므로 정확하다. 재생 결과가 시행 때와 다르면 로그로 드러난다.
_TRAJ_DONE = False


def plan_trajectory(env, env_cfg, client, obs, instruction, action_dim, K=None):
    global _TRAJ_DONE
    K = K or traj_enabled()
    if K < 1 or _TRAJ_DONE:
        return obs
    _TRAJ_DONE = True

    import numpy as np
    max_steps = int(env.max_episode_length)
    n = env.num_envs
    snap = _snapshot(env)
    rec = env.recorder_manager
    best: dict[int, tuple[int, object]] = {}     # env_id -> (성공여부, 행동열)
    per_k_succ = []

    print(f"[OPSD_TRAJ] 궤적 best-of-{K} 시작 · env {n}개 · 최대 {max_steps}스텝", flush=True)
    try:
        env.recorder_manager = _NoRecorder(rec)
        for k in range(K):
            client.reset()
            seq = np.zeros((max_steps, n, action_dim), dtype=np.float32)
            used = 0
            for step in range(max_steps):
                active = list(env.active_env_ids)
                if not active:
                    break
                acts = torch.zeros(n, action_dim, device=env.device)
                rets = client.infer_batch(obs, instruction, env_ids=active)
                for e in sorted(rets):
                    a = np.asarray(rets[e]["action"], dtype=np.float32)
                    acts[e] = torch.as_tensor(a, device=env.device)
                    seq[step, e] = a
                obs, _r, _t, _tr, _i = env.step(acts)
                used = step + 1
            succ = {int(e): bool(v) for e, v in env._env_results.items()}
            per_k_succ.append(sum(succ.values()))
            for e in range(n):
                sv = 1 if succ.get(e, False) else 0
                if e not in best:
                    best[e] = (sv, seq[:, e, :].copy())        # 후보 0번이 기본값
                elif sv > best[e][0]:
                    best[e] = (sv, seq[:, e, :].copy())        # 성공한 것만 갈아탄다
            # 누적 합집합 — 후보를 K개까지 썼을 때 건질 수 있는 에피소드 수.
            # 이게 후보 하나의 성공 수 근처에서 포화하면 **고를 것이 없다**는 뜻이다
            # (성공이 시드가 아니라 장면으로 결정된다).
            uni = sum(1 for e in best if best[e][0])
            print(f"[OPSD_TRAJ]   후보 {k}: {used}스텝 · 성공 {per_k_succ[-1]}/{n} "
                  f"· 누적 합집합 {uni}/{n}", flush=True)
            obs = _restore(env, snap)
            client.reset()
    finally:
        env.recorder_manager = rec

    picked = sum(v[0] for v in best.values())
    union = sum(1 for e in best if best[e][0])
    print(f"[OPSD_TRAJ] 후보별 성공 {per_k_succ} · **합집합 {union}/{n}** "
          f"(= 재생이 시행을 그대로 따라가면 이 값이 최종 성공 수여야 한다)", flush=True)

    # 고른 행동열을 클라이언트 캐시에 통째로 심는다 — 이후 서버 질의 없이 재생만 한다.
    for e, (_sv, seq_e) in best.items():
        client._chunks[e] = seq_e
        client._counters[e] = 0
    client.open_loop_horizon = 1000000000
    return obs


# ─────────────────────────────────────────────────────────────────────────────
# 재시도 탐색  (OPSD_PLAN_RETRY_K)
#
# 왜 `plan_trajectory`(재생 방식)를 버리는가 — 2026-09-30 실측:
#   후보별 성공 [13,9,14,7] → **합집합 17/24 예측**인데 **실제 최종 8/24**.
#   시행은 32스텝마다 관측을 보고 재질의하는 **폐루프**였는데, 기록된 행동열을
#   **개루프로 재생**했다. 접촉이 많은 조작은 혼돈계라 피드백 없이 600~900스텝을
#   미는 건 불가능한 요구였다. 재생은 원리적으로 못 쓴다.
#
# 그래서 재생을 없앤다. **성공할 때까지 다시 시도**하고, 마지막에 실제로 실행된
# 롤아웃이 곧 결과다 — 결정성 가정이 필요 없다.
#
#   상태 저장(한 번)
#   시도 k: 끝까지 굴린다
#     성공한 env → 얼어붙은 채로 둔다(다음 시도에서 행동이 0 으로 들어간다)
#     실패한 env → reset_to(state, env_ids=그것들) 로 **그것만** 되돌리고 다시
#
# 합집합 곡선은 K=4 에서 포화했다(Sauce 14→16→17→18→18, Bananas 10→14→14).
# 기준선 11/24=45.8% 대비 Sauce 75% · Bananas 58% 가 이 방식의 실현 목표다.
_RETRY_DONE = False


def retry_enabled() -> int:
    try:
        return 1
    except ValueError:
        return 0


def _slice_state(state, idx, n_envs):
    """장면 상태 dict 의 잎 텐서를 `idx` 행만 남기고 잘라낸다.

    ⚠ `InteractiveScene.reset_to` 는 부분 `env_ids` 를 받을 때 상태 텐서도
      **len(env_ids) 행**이길 요구한다(`root_pose[:, :3] += env_origins[env_ids]`).
      전체 24행을 그대로 넘기면 "size of tensor a (24) must match b (15)" 로 터진다
      (2026-09-30 실측). env 축이 아닌 텐서는 그대로 둔다.
    """
    if isinstance(state, dict):
        return {k: _slice_state(v, idx, n_envs) for k, v in state.items()}
    if torch.is_tensor(state) and state.ndim >= 1 and state.shape[0] == n_envs:
        return state[idx].clone()
    return state


def _restore_subset(env, snap, ids):
    """실패한 env 만 초기 상태로 되돌린다. 성공한 env 는 건드리지 않는다."""
    idx = torch.as_tensor(sorted(ids), dtype=torch.int64, device=env.device)
    sub = _slice_state(snap["scene"], idx, env.num_envs)
    em = env.event_manager
    obs_new = None
    try:
        env.event_manager = _NoResetEvents(em)
        obs_new, _ = env.reset_to(sub, idx, is_relative=True)   # 되돌린 **직후의 관측**을 돌려준다
    finally:
        env.event_manager = em
    env.episode_length_buf[idx] = snap["ep_len"][idx]
    env._frozen_envs[idx] = snap["frozen"][idx]
    env._pre_step_frozen[idx] = snap["pre_frozen"][idx]
    env._since_freeze[idx] = snap["since"][idx]
    for e in ids:                       # 판정을 지워야 다시 평가된다
        env._env_results.pop(int(e), None)
        env._env_term_step.pop(int(e), None)
    return obs_new


def _restore_slots(env, snap, plan):
    """`plan` = {대상 슬롯: 가져올 장면의 **원래** 슬롯}. 항등이면 `_restore_subset` 과 같다.

    예산 배분(OPSD_PLAN_ALLOC)에서 **유망한 장면을 버려진 슬롯에 복제**하려고 쓴다.
    `is_relative=True` 라 저장된 상태는 env 원점 기준이고, `reset_to` 가 대상 슬롯의
    원점을 더해주므로 장면 배치가 그대로 다른 슬롯에 재현된다.
    """
    tgt_l = sorted(int(t) for t in plan)
    src_l = [int(plan[t]) for t in tgt_l]
    tgt = torch.as_tensor(tgt_l, dtype=torch.int64, device=env.device)
    src = torch.as_tensor(src_l, dtype=torch.int64, device=env.device)
    sub = _slice_state(snap["scene"], src, env.num_envs)            # **출처** 행을 뜬다
    em = env.event_manager
    obs_new = None
    try:
        env.event_manager = _NoResetEvents(em)
        obs_new, _ = env.reset_to(sub, tgt, is_relative=True)       # **대상** 슬롯에 쓴다
    finally:
        env.event_manager = em
    env.episode_length_buf[tgt] = snap["ep_len"][src]
    env._frozen_envs[tgt] = snap["frozen"][src]
    env._pre_step_frozen[tgt] = snap["pre_frozen"][src]
    env._since_freeze[tgt] = snap["since"][src]
    for t in tgt_l:
        env._env_results.pop(int(t), None)
        env._env_term_step.pop(int(t), None)
    return obs_new


def _bud_scores(buf, slot_scene, todo, spec):
    """장면별 진행도. 한 장면이 여러 슬롯에 있었으면 **가장 좋은** 값을 쓴다."""
    import sys as _sys
    try:
        import budget_alloc as _ba
    except Exception as _e:                                         # noqa: BLE001
        print(f"[OPSD_BUDGET] 진행도 모듈 적재 실패 ({type(_e).__name__}) — 균등 배분으로 떨어진다",
              flush=True)
        return {}
    out = {}
    if not buf:
        return out
    for slot, scene in slot_scene.items():
        if scene not in todo:
            continue
        imgs = (buf.get(slot) or {}).get("img") or []
        if not imgs:
            continue
        v = _ba.progress_score(imgs, spec)
        if scene not in out or (v == v and (out[scene] != out[scene] or v > out[scene])):
            out[scene] = v
    _fin = sum(1 for v in out.values() if v == v and v != float("-inf"))
    print(f"[OPSD_BUDGET]   진행도: 장면 {len(out)}개 중 **유한값 {_fin}개** "
          f"(유한값이 0 이면 장면 번호순으로 버리는 것이라 무효다)", flush=True)
    return out



# ── 비동기 조기 중단 재시도 (OPSD_PLAN_ABORT_FRAC) ───────────────────────────
#
# 왜 (2026-10-05): 예측 영상 점수기는 **서로 다른 시도**를 가른다(25% 지점 AUC 0.730).
#   같은 상태의 후보 사이에서는 점수 차가 행동과 무관한 영상 잡음이었다(상관 +0.04~+0.19).
#   그래서 점수기를 쓸 곳은 후보 선택이 아니라 **시도 단위 판단**이다 — 25% 지점에서
#   점수가 낮은 시도를 끊고 바로 다시 뽑는다. 오프라인 계산으로 하위 40% 중단이
#   같은 시간에 성공을 ×1.17 더 건진다.
#
# 왜 비동기인가: 환경 24개가 한 배치로 스텝을 밟으므로 한 env 를 끊어도 혼자 빨리
#   끝나지 못한다. 끊은 env 를 **그 자리에서 초기 상태로 되돌려 새 시도를 시작**해야
#   시간이 실제로 절약된다. 그래서 "시도 K회" 가 아니라 "env 당 스텝 예산" 으로 돈다.
#   대조군은 같은 루프에서 ABORT_FRAC=0 (끊지 않고 실패 시에만 재시작) — 예산이 같다.
#
# 점수 통로: 서버를 OPSD_SELECT_K=1 + OPSD_SELECT_CRITIC 으로 띄우면 질의마다 점수만
#   계산해 돌려주고(고르지 않음), 클라이언트가 env 별 `_selects[e] = (scores, pick)` 에 둔다.
def plan_retry_async(env, env_cfg, client, obs, instruction, action_dim):
    import numpy as np
    thr = float('nan')
    n = env.num_envs
    max_steps = int(env.max_episode_length)
    budget = int(round(3.0 * max_steps))
    snap = _snapshot(env)
    rec = env.recorder_manager
    att_start = {e: 0 for e in range(n)}       # 현재 시도가 시작된 전역 스텝
    att_no = {e: 1 for e in range(n)}
    checked = {e: False for e in range(n)}     # 이 시도에서 중단 판정을 했는가
    n_abort = n_restart = 0
    scores_at_check = []
    print(f"[OPSD_ABORT] 비동기 재시도 · env {n}개 · 에피소드 {max_steps}스텝 · 예산 {budget}스텝/env "
          f"· 중단지점 {'없음(대조)'} · 문턱 {thr}", flush=True)
    try:
        env.recorder_manager = _NoRecorder(rec)
        client.reset()
        for t in range(budget):
            # 1) 끝난 env 처리: 성공은 그대로 둔다(얼어 있다). 실패·시간초과는 되돌려 재시작한다.
            active = set(int(x) for x in env.active_env_ids)
            restart = []
            for e in range(n):
                if e in active:
                    continue
                if env._env_results.get(e, False):
                    continue                                   # 성공 — 끝
                if (e in env._env_results) or (t - att_start[e]) >= max_steps:
                    restart.append(e)
            if restart and t < budget - 1:
                _restore_subset(env, snap, restart)
                for e in restart:
                    client.reset(env_id=e); att_start[e] = t; att_no[e] += 1; checked[e] = False
                n_restart += len(restart)
                active = set(int(x) for x in env.active_env_ids)
            if all(env._env_results.get(e, False) for e in range(n)):
                print(f"[OPSD_ABORT]   전부 성공 — 스텝 {t} 에서 종료", flush=True); break
            if not active:
                break
            # 2) 행동 질의
            acts = torch.zeros(n, action_dim, device=env.device)
            need = [e for e in sorted(active) if client._needs_refresh(e)]
            rets = client.infer_batch(obs, instruction, env_ids=sorted(active))
            for e in sorted(rets):
                acts[e] = torch.as_tensor(rets[e]["action"], device=env.device)
            # 3) 조기 중단 판정: 이 시도에서 중단지점을 지난 **첫 재질의** 에서 한 번만
            abort = []
            if abort:
                _restore_subset(env, snap, abort)
                # 되돌린 env 의 이번 스텝 행동은 직전 관측으로 낸 것을 그대로 쓴다 — 기존 재시도도
                # 복원 직후 첫 행동은 이전 관측 기준이다(같은 조건). 0 을 넣으면 절대 관절각 0 으로 튄다.
                for e in abort:
                    client.reset(env_id=e); att_start[e] = t; att_no[e] += 1; checked[e] = False
                n_abort += len(abort)
                print(f"[OPSD_ABORT]   스텝 {t}: 중단 {len(abort)}개 (누적 중단 {n_abort} · 재시작 {n_restart})", flush=True)
            obs, _r, _t, _tr, _i = env.step(acts)
            if t % 200 == 0:
                got = sum(1 for e in range(n) if env._env_results.get(e, False))
                print(f"[OPSD_ABORT]   스텝 {t}/{budget} · 성공 {got}/{n} · 중단 {n_abort} · 재시작 {n_restart}", flush=True)
    finally:
        env.recorder_manager = rec
    final = sum(1 for e in range(n) if env._env_results.get(e, False))
    tries = sum(att_no.values())
    msg = (f"[OPSD_ABORT] 완료 · **실현 성공 {final}/{n}** · 총 시도 {tries} · 중단 {n_abort} · 재시작 {n_restart}")
    if scores_at_check:
        a = np.asarray(scores_at_check)
        msg += f" · 판정점수 중앙값 {np.median(a):+.3f} (판정 {len(a)}회 · 절대문턱 {thr} · 하위비율 {0.0})"
    print(msg, flush=True)
    print(f"[OPSD_RETRY] 완료 · **실현 성공 {final}/{n}** (비동기 재시도)", flush=True)
    return obs




import json as _json
import os as _os

_FRZ = {"on": False, "held": {}, "at": {}, "every": 8}
_HM = {"q0": None, "start": {}, "q_at": {}, "stage_at": {}, "tries": {}}   # OPSD_HOME_STEPS: 단계 전환 시 팔을 초기 자세로 되돌리는 구간
_PH = {"f": None, "objs": None, "cont": None, "every": 8, "prompts": None, "last": {},
       "ratchet": False, "seen": {}}


def _phase_init():
    """OPSD_PHASE_LOG/SPEC 가 있으면 단계 기록기를 연다. 없으면 no-op."""
    if _PH["f"] is not None:
        return
    path = os.environ.get("OPSD_PHASE_LOG")
    spec = os.environ.get("OPSD_PHASE_SPEC", "")
    if not path or ":" not in spec:
        return
    try:
        objs, cont = spec.split(":")
        _PH["objs"] = [x for x in objs.split(",") if x]
        _PH["cont"] = cont.strip()
        _PH["every"] = 8
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        _PH["f"] = open(path, "a", buffering=1)
        # 단계별 지시문(OPSD_PHASE_PROMPTS, "A||B"): 에피소드 **안에서** 단계가 바뀌면
        # 그 env 의 프롬프트를 바꾼다. 교사가 두 하위과제를 이어서 하는지 재는 장치.
        _PH["ratchet"] = True
        _pz = os.environ.get("OPSD_PHASE_POS", "")
        _PH["pos"] = [x.strip() for x in _pz.split(",") if x.strip()]
        if _PH["pos"]:
            print(f"[phase] 위치 기록 {_PH['pos']}", flush=True)
        _PH["ontop"] = [tuple(x.split(">")) for x in [''] if ">" in x]
        if _PH["ontop"]:
            print(f"[phase] 위에-있나 기록 {_PH['ontop']}", flush=True)
        _PH["prompts"] = [x for x in ['Pick up the block with the purple ball and put it on the purple ball', 'Pick up the block with the purple ball and put it on the purple ball', 'Pick up the block with the purple ball and put it on the purple ball'] if x] or None
        if _PH["prompts"]:
            print(f"[phase] 단계별 지시문 {len(_PH['prompts'])}개: {_PH['prompts']}", flush=True)
        print(f"[phase] (planner) 단계 기록 → {path} · 대상 {_PH['objs']} · 용기 {_PH['cont']} · 간격 {_PH['every']}", flush=True)
    except Exception as e:                                         # noqa: BLE001
        print(f"[phase] (planner) 설정 실패 — 끄고 진행: {type(e).__name__}: {e}", flush=True)
        _PH["f"] = None



import os as _os_env

# ── 리즈너 벤치(OPSD_BENCH=b1|b2|b3, 2026-11-11) ─────────────────────────────────────────────
#   b1 사진 배치: REF 스텝에 기본 배치(=목표)를 기록하고 TP 스텝에 세 블록을 로봇 가까운 구역으로 흩는다.
#   b2 되돌리기: REF 기록 뒤 블록 1~2개를 다른 곳으로 옮긴다(나머지는 그대로).
#   b3 패턴: TP 스텝에 회색 칸 4개에 A·B·A·B(한 칸 빔), 남은 블록을 후보 구역에 둔다.
#   단계 = 목표 r 안에 들어간 대상 블록 수(한 번 들어가면 인정). 다 끝난 env 는 팔을 처음 자세로 묶는다.
_BN = {"ref": {}, "tgt": {}, "seen": {}, "done": set(), "info": {}}
_BN_SLOTS = [(0.60, -0.18), (0.60, -0.06), (0.60, 0.06), (0.60, 0.18)]


def _bench_place(env, obj, e, x, y):
    import torch as _t
    a = env.scene[obj]
    org = env.scene.env_origins[e]
    z = float(a.data.root_pos_w[e, 2])
    q = a.data.root_quat_w[e]
    pose = _t.tensor([[float(org[0]) + x, float(org[1]) + y, z, float(q[0]), float(q[1]), float(q[2]), float(q[3])]], device=env.device)
    ids = _t.tensor([e], device=env.device, dtype=_t.long)
    a.write_root_pose_to_sim(pose, env_ids=ids)
    a.write_root_velocity_to_sim(_t.zeros(1, 6, device=env.device), env_ids=ids)


def _bench_step(env, step):
    mode = _os_env.environ.get("OPSD_BENCH", "")
    if not mode:
        return
    _BN["step"] = int(step)
    import random as _rnd, math as _m, json as _js
    objs = [o for o in _os_env.environ.get("OPSD_BENCH_OBJS", "").split(",") if o]
    if step == 0:
        _BN.update(ref={}, tgt={}, seen={}, done=set(), info={})
    # 16:50 · OPSD_BENCH_SPOTS=1 (BenchArrangeSpotsTask/BenchRestoreSpotsTask): 8스텝에 숫자 블록을 빨간 자리 4곳(x=0.38) 중 무작위 자리에 둔다.
    #   쓰지 않는 블록(OPSD_BENCH_PARK)은 탁자 밖. 32스텝 참고 사진이 이 배치를 찍는다.
    _spots = _os_env.environ.get("OPSD_BENCH_SPOTS", "") == "1"
    _SP4 = [(0.34, -0.18), (0.34, 0.0), (0.34, 0.18)]   # 21:15 — 자리 3곳 18cm 간격(v3 의 4곳 12cm 는 정책이 옆 자리에 놓았다: 놓기 26번 중 빈 자리 15·뒤바뀜 9·맞음 1)   # 20:15 — 자리 x=0.34(화면 위)·띠 x 0.44–0.47(화면 가운데, 손가락 위). 띠 0.30–0.33 은 로봇에 너무 가까워 블록 2/3 이 안 집혔다   # 17:05 — 자리 x=0.43(화면 중간, 손가락 위) · 흩는 띠 x 0.30–0.33(화면 위). 띠가 0.48+ 이면 손가락에 가렸다(upt: B1 지금 위치 1/3 만 찾음)
    if _spots and step == 8:
        _seed0 = int(_os_env.environ.get("OPSD_POSE_SEED", "0") or 0)
        _park = [o for o in _os_env.environ.get("OPSD_BENCH_PARK", "").split(",") if o]
        for e in range(env.num_envs):
            r0 = _rnd.Random(_seed0 * 1009 + e * 7 + 11)
            idx = r0.sample(range(len(_SP4)), len(objs))
            for o, j in zip(objs, idx):
                _bench_place(env, o, e, _SP4[j][0] + r0.uniform(-0.006, 0.006), _SP4[j][1] + r0.uniform(-0.006, 0.006))
            for k_, o in enumerate(_park):
                _bench_place(env, o, e, 1.3, -0.4 + 0.12 * k_)
        print(f"[bench] step 8 자리판 배치(블록 {len(objs)}개 · 자리 4)", flush=True)
    if step == int(_os_env.environ.get("OPSD_BENCH_REF", "32")):
        from robolab.core.task.conditionals import get_world as _gw
        W = _gw(env)
        for o in objs:
            pp, _ = W.get_pose(o, env_id=None)
            for e, q in enumerate(pp.tolist()):
                _BN["ref"].setdefault(e, {})[o] = (float(q[0]), float(q[1]))
    _tp = int(_os_env.environ.get("OPSD_BENCH_TP", "40"))
    # 01:00 · 유령 3차 시도: 렌더 비우기·USD 동기화·AA 끊기 모두 효과 없음. 렌더러의 '이전 변환'(모션 벡터)이 옛 자리에 묶여
    #   두 변환이 섞여 보이는 것으로 보고, 같은 포즈를 몇 스텝 뒤 다시 써서 이전 변환을 새 자리로 맞춘다(OPSD_BENCH_REWRITE="4,12").
    if step > _tp and str(step - _tp) in ['4', '12']:
        for e, inf in _BN["info"].items():
            for o, p in list((inf.get("new") or {}).items()) + list((inf.get("cands") or {}).items()):
                _bench_place(env, o, e, p[0], p[1])
            if inf.get("mode") == "b3":
                for o, p in (inf.get("slots_placed") or {}).items():
                    _bench_place(env, o, e, p[0], p[1])
        try:
            import carb
            _cs = carb.settings.get_settings()
            for _k in ("/rtx/post/motionblur/enabled", "/rtx/post/motionBlur/enabled"):
                if _cs.get(_k): _cs.set(_k, False); print(f"[bench] {_k} 끔", flush=True)
            env.sim.render()
        except Exception:                                          # noqa: BLE001
            pass
        print(f"[bench] step {step} 포즈 다시 쓰기", flush=True)
        return
    if step != _tp:
        return
    seed = int(_os_env.environ.get("OPSD_POSE_SEED", "0") or 0)
    for e in range(env.num_envs):
        rng = _rnd.Random(seed * 1009 + e * 7 + {"b1": 1, "b2": 2, "b3": 3}.get(mode, 0))
        ref = _BN["ref"].get(e, {})
        info = {"env": e, "mode": mode, "ref": ref}
        def far(p, others, d):
            return all(_m.hypot(p[0] - o[0], p[1] - o[1]) >= d for o in others)
        if mode in ("b1", "b2"):
            _nmv = int(_os_env.environ.get("OPSD_BENCH_NMOVE", "0") or 0)   # 18:20 v2: B2 는 정확히 1개만 옮긴다(1개 판 41% vs 2개 판 10%)
            move = list(objs) if mode == "b1" else rng.sample(objs, _nmv if _nmv > 0 else rng.choice([1, 2]))
            fixed = [ref[o] for o in objs if o not in move]
            tgts = [ref[o] for o in move]
            new = {}
            for o in move:
                for _ in range(500):
                    if _spots:                                # 자리판: 자리 줄(x=0.38) 아래 후보 띠(x 0.48–0.54, 화면 가운데)
                        p = (rng.uniform(0.44, 0.47), rng.choice([-0.18, -0.06, 0.06, 0.18]) + rng.uniform(-0.02, 0.02))
                    elif mode == "b1":                          # 흩는 구역 = 목표 삼각형(가운데 띠) 좌우 바깥(손목 화면에 보이는 띠 안)
                        p = (rng.uniform(0.34, 0.50), rng.choice([-1, 1]) * rng.uniform(0.17, 0.24))
                    else:
                        p = (rng.uniform(0.34, 0.52), rng.uniform(-0.24, 0.24))
                    if far(p, fixed + list(new.values()), 0.10) and far(p, tgts, 0.10) and _m.hypot(p[0] - ref[o][0], p[1] - ref[o][1]) >= 0.12:
                        break
                new[o] = p
            for o, (x, y) in new.items():
                _bench_place(env, o, e, x, y)
            _BN["tgt"][e] = {o: ref[o] for o in move}
            info.update(moved=move, new=new, tgt=_BN["tgt"][e])
        elif mode == "b4":
            # 2026-11-14 13:27 · B4 관계 놓기(BenchRelTask, bench_rel.usda): 표지 큐브 lm_0..2(x=0.23) 색 순서를 env 마다 섞고(USD displayColor, 평색),
            #   블록 1·2·3 을 집기 띠(x 0.44–0.47)에 흩는다. 목표: 블록 k → 지시문 색 c_k 표지 옆 자리(x=0.34, 같은 y). 나머지 숫자 블록은 탁자 밖.
            _cols = [c_ for c_ in _os_env.environ.get("OPSD_B4_COLS", "red,blue").split(",") if c_]
            _RGB = {"red": (0.85, 0.08, 0.08), "blue": (0.08, 0.25, 0.85), "green": (0.10, 0.62, 0.20)}
            _LY = [-0.18, 0.0, 0.18]
            perm = rng.sample(["red", "blue", "green"], 3)
            if _os_env.environ.get("OPSD_B4_PERM", ""):                  # 13:56 사용자 14:00: 시뮬 변경 금지 → 표지 색은 정적 장면 변형(bench_rel_p{k}.usda)이 정한다
                perm = _os_env.environ["OPSD_B4_PERM"].split(",")
            try:
                raise StopIteration                                   # 런타임 색 쓰기 금지(기본)
            except StopIteration:
                pass
            except Exception as _le:                               # noqa: BLE001
                print(f"[bench] b4 표지 색 실패: {type(_le).__name__}: {_le}", flush=True)
            ys = rng.sample([-0.18, -0.06, 0.06, 0.18], 3)
            new = {}
            for o, yy in zip(["num1a", "num2a", "num3a"], ys):
                new[o] = (rng.uniform(0.44, 0.47), yy + rng.uniform(-0.02, 0.02))
                _bench_place(env, o, e, *new[o])
            for k_, o in enumerate(o_ for o_ in objs if o_ not in new):
                _bench_place(env, o, e, 1.3, -0.4 + 0.12 * k_)
            tg = {}
            for o, c_ in zip(["num1a", "num2a"], _cols):
                tg[o] = (0.34, _LY[perm.index(c_)])
            _BN["tgt"][e] = tg
            info.update(perm=perm, cols=_cols, new=new, tgt=tg, moved=["num1a", "num2a"])
        elif mode == "b3":
            # 10:10 · OPSD_B3_LAYOUT=top: 패턴 줄 x=0.38(화면 위) · 후보 x≈0.50(화면 가운데) — BenchPatternTopTask 장면과 짝
            _top = False
            _SL = [(0.38, y_) for _, y_ in _BN_SLOTS] if _top else _BN_SLOTS
            A, B = rng.sample(["red", "white"], 2)
            seq = [A, B, A, B]
            hole = rng.randrange(4)
            ans = seq[hole]
            pool = {"red": ["red_block", "red_block2"], "white": ["white_block", "white_block2"]}
            for j, c in enumerate(seq):
                if j == hole:
                    continue
                o = pool[c].pop(0)
                _sx, _sy = _SL[j][0] + rng.uniform(-0.008, 0.008), _SL[j][1] + rng.uniform(-0.008, 0.008)
                _bench_place(env, o, e, _sx, _sy); info.setdefault("slots_placed", {})[o] = (_sx, _sy)
            cands = [pool[ans][0], "green_block", "yellow_block"]
            rng.shuffle(cands)
            ys = [-0.15, 0.0, 0.15]
            cpos = {}
            for o, yy in zip(cands, ys):
                cpos[o] = ((rng.uniform(0.48, 0.52) if _top else rng.uniform(0.37, 0.43)), yy + rng.uniform(-0.02, 0.02))
                _bench_place(env, o, e, *cpos[o])
            _BN["tgt"][e] = {pool[ans][0]: _SL[hole]}
            info.update(seq=seq, hole=hole, answer=ans, answer_obj=pool[ans][0], cands=cpos, tgt=_BN["tgt"][e])
        _BN["info"][e] = info
        try:
            _lp = _os_env.environ.get("OPSD_PHASE_LOG", "")
            if _lp:
                with open(_os_env.path.join(_os_env.path.dirname(_lp), "bench.jsonl"), "a") as _bf:
                    _bf.write(_js.dumps(info) + "\n")
        except Exception:                                          # noqa: BLE001
            pass
    # 2026-11-12 00:30 · 순간이동 뒤 렌더 비우기(OPSD_BENCH_FLUSH, 기본 16). 렌더는 4스텝마다라 TP=40 뒤 64스텝 계획 프레임에
    #   옛 자리 블록이 반투명 유령으로 남아(B1 옮긴 블록 48개 중 15~18개를 옛 자리로 인식) 리즈너가 유령으로 계획했다.
    _nf = 16
    try:
        env.scene.write_data_to_sim()
        if hasattr(env.sim, "forward"):
            env.sim.forward()
    except Exception as _fe:                                   # noqa: BLE001
        print(f"[bench] forward 실패: {_fe}", flush=True)
    try:
        import omni.usd
        from pxr import Gf, UsdGeom
        _st = omni.usd.get_context().get_stage()
        _nset = 0
        for o in objs:
            a = env.scene[o]
            _paths = list(a.root_physx_view.prim_paths)
            _pw = a.data.root_pos_w.tolist()
            for e, _pp in enumerate(_paths[: env.num_envs]):
                pr = _st.GetPrimAtPath(_pp)
                if not pr or not pr.IsValid():
                    continue
                org = env.scene.env_origins[e].tolist()
                _x = UsdGeom.Xformable(pr)
                _op = [op_ for op_ in _x.GetOrderedXformOps() if op_.GetOpType() == UsdGeom.XformOp.TypeTranslate]
                if _op:
                    # 부모(env_k) 기준 = 월드 - env 원점
                    _op[0].Set(Gf.Vec3d(_pw[e][0] - org[0], _pw[e][1] - org[1], _pw[e][2] - org[2])); _nset += 1
        print(f"[bench] USD 포즈 동기화 {_nset}개", flush=True)
    except Exception as _ue:                                   # noqa: BLE001
        print(f"[bench] USD 동기화 실패: {type(_ue).__name__}: {_ue}", flush=True)
    # 00:55 · USD 동기화로도 유령이 남았고, 팔이 움직이면 사라진다 → 정지 카메라의 TAA 누적 기록이 원인으로 본다.
    #   비우는 동안 AA 를 잠깐 다른 모드로 바꿔 누적 기록을 끊고, 원래 모드로 되돌린다(OPSD_BENCH_AARESET=1 기본).
    _aa_old = None
    if _nf:
        try:
            import carb
            _cs = carb.settings.get_settings(); _aa_old = _cs.get("/rtx/post/aa/op")
            _cs.set("/rtx/post/aa/op", 0)
        except Exception as _ae:                                   # noqa: BLE001
            print(f"[bench] AA 끊기 실패: {_ae}", flush=True)
    for _k in range(_nf):
        if _aa_old is not None and _k == _nf // 2:
            try:
                carb.settings.get_settings().set("/rtx/post/aa/op", _aa_old)
            except Exception:                                      # noqa: BLE001
                pass
        try:
            env.sim.render()
        except Exception as _re:                                   # noqa: BLE001
            print(f"[bench] 렌더 비우기 실패: {_re}", flush=True); break
    print(f"[bench] {mode} step {step} 배치 완료(렌더 비우기 {_nf}, AA {_aa_old}→0→{_aa_old}) · env0 {_BN['info'].get(0)}", flush=True)


def _bench_count(env, active):
    import math as _m
    from robolab.core.task.conditionals import get_world as _gw
    W = _gw(env); r = 0.05
    pos = {}
    out = {}
    for e in active:
        tg = _BN["tgt"].get(e)
        if not tg:
            out[e] = 0; continue
        n = 0
        for o, (x, y) in tg.items():
            if o not in pos:
                pp, _ = W.get_pose(o, env_id=None); pos[o] = pp.tolist()
            q = pos[o][e]
            if _m.hypot(float(q[0]) - x, float(q[1]) - y) <= r:
                _BN["seen"][(e, o)] = True
            n += 1 if _BN["seen"].get((e, o)) else 0
        if n >= len(tg):
            _BN["done"].add(e)
        eff = n
        out[e] = min(eff, len(_PH["prompts"]) - 1 if _PH.get("prompts") else eff)
    return out


def _phase_of(env, active):
    """활성 env 별로 '아직 안 끝난 첫 단계'의 인덱스. 전부 끝났으면 마지막 단계.

    2026-11-05 18:35 · **쌓기용 단계 판정** 추가.
      OPSD_PHASE_ONTOP_SEQ="a>b,c>d" 를 주면 용기 포함 대신 **올라탔는가**로 단계를 센다.
      쌓기는 "통에 들어갔나" 가 아니라 "그 위에 있나" 가 단계 조건이기 때문이다.
      안 주면 예전 그대로 동작한다(기본값 변경 없음).
    """
    import os as _os
    if _os.environ.get("OPSD_BENCH", "") and _BN["tgt"]:
        return _bench_count(env, active)
    import math as _m
    specs = []
    for _it in ['red_block>0.62,-0.15,0.06', 'blue_block>0.62,0.0,0.06', 'green_block>0.62,0.15,0.06']:
        _it = _it.strip()
        if ">" not in _it:
            continue
        _o, _rhs = _it.split(">", 1)
        try:
            _x, _y, _r = (float(v) for v in _rhs.split(","))
        except Exception:                                   # noqa: BLE001
            continue
        specs.append((_o.strip(), _x, _y, _r))
    inside = {}
    for _o, _x, _y, _r in specs:
        try:
            from robolab.core.task.conditionals import get_world as _gw2
            _pp, _ = _gw2(env).get_pose(_o, env_id=None)
            inside[_o] = [bool(_m.hypot(float(q[0]) - _x, float(q[1]) - _y) <= _r)
                          for q in _pp.tolist()]
        except Exception as _e:                             # noqa: BLE001
            if not _PH.get("near_warned"):
                print(f"[phase] 좌표 판정 실패 — {type(_e).__name__}: {_e}", flush=True)
                _PH["near_warned"] = True
            inside[_o] = [False] * env.num_envs
    _objs = [t[0] for t in specs]
    out = {}
    for e in active:
        idx = len(_objs) - 1
        for i, nm in enumerate(_objs):
            if not inside[nm][e]:
                idx = i; break
        out[e] = idx
    return out


# ── 데모/분석용 영상 기록기 (OPSD_VIDEO_DIR, OPSD_VIDEO_ENVS="0,1,.." 없으면 no-op) ─────────────────────
#   --video-mode 는 OPSD 플래너 경로에서 mp4 를 못 만든다. 여기서는 env.step 직후의 원본 카메라 영상(손목 | 왼쪽 어깨)을
#   매 스텝 ffmpeg 로 흘려 보낸다. 끊겨도 재생되도록 fragmented mp4 로 쓴다. 화면에 step 과 단계를 적는다.
_VID = {"p": {}, "size": None, "closed": False}


def _vid_close():
    for _e, _pr in list(_VID["p"].items()):
        try:
            _pr.stdin.close(); _pr.wait(timeout=60)
        except Exception:                                          # noqa: BLE001
            pass
    _VID["p"].clear()


def _vid_hook(obs, step):
    _d = _os_env.environ.get("OPSD_VIDEO_DIR", "")
    if not _d:
        return
    try:
        import subprocess, atexit
        import numpy as _np
        import cv2 as _cv2
        _envs = [int(x) for x in ['0'] if x.strip() != ""]
        _img = obs["image_obs"]
        _w = _img["wrist_cam"]; _l = _img["over_shoulder_left_camera"]
        for e in _envs:
            fr = _np.concatenate([_w[e].cpu().numpy(), _l[e].cpu().numpy()], axis=1).astype(_np.uint8).copy()
            _st = _PH["last"].get(e, 0) + 1
            _cv2.putText(fr, f"step {step}  stage {_st}/3", (12, 28), _cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, _cv2.LINE_AA)
            _cv2.putText(fr, f"step {step}  stage {_st}/3", (12, 28), _cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, _cv2.LINE_AA)
            if e not in _VID["p"]:
                import os as _o
                _o.makedirs(_d, exist_ok=True)
                h, w = fr.shape[:2]
                cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "15",
                       "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p",
                       "-movflags", "+frag_keyframe+empty_moov", _o.path.join(_d, f"env{e:02d}.mp4")]
                _VID["p"][e] = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                if not _VID.get("atexit"):
                    atexit.register(_vid_close); _VID["atexit"] = True
                print(f"[video] env {e} 기록 시작 → {_d}/env{e:02d}.mp4 ({w}x{h})", flush=True)
            _VID["p"][e].stdin.write(fr.tobytes())
    except Exception as _ve:                                       # noqa: BLE001
        if not _VID.get("warned"):
            print(f"[video] 기록 실패 — 끈다: {type(_ve).__name__}: {_ve}", flush=True)
            _VID["warned"] = True
        _os_env.environ["OPSD_VIDEO_DIR"] = ""


def plan_retry(env, env_cfg, client, obs, instruction, action_dim, K=None):
    global _RETRY_DONE
    K = K or retry_enabled()
    if K < 1 or _RETRY_DONE:
        return obs
    _RETRY_DONE = True
    _phase_init()

    import numpy as np
    episode_tag = os.environ.get("OPSD_PLAN_EP_TAG", "ep")
    n = env.num_envs
    max_steps = int(env.max_episode_length)
    snap = _snapshot(env)
    rec = env.recorder_manager
    # ── 예산 배분(OPSD_PLAN_ALLOC): 기본 flat = 지금 동작 그대로.
    #    prog = 진행도 상위에 슬롯을 몰아준다 · rand = 같은 재배분을 무작위로(대조군).
    #    **슬롯 수는 균등 배분과 같게 유지**하므로 벽시계가 늘지 않는다.
    _balloc, _bud, _bud_drop, _bud_spec = None, "flat", 0.33, "s"   # 균등 배분(보고된 런의 설정)
    slot_scene = {e: e for e in range(n)}                           # 슬롯 → 들어 있는 장면
    scene_ok, _bud_log = set(), []
    _bud_rng = np.random.default_rng(int(os.environ.get("OPSD_EVAL_SEED", "0") or 0) + 101)
    if _bud != "flat":
        print(f"[OPSD_BUDGET] 예산 배분 **{_bud}** · 하위 {_bud_drop:.0%} 를 버리고 상위에 복제 "
              f"· 진행도 spec='{_bud_spec}' (슬롯 총수는 균등 배분과 동일)", flush=True)
    print(f"[OPSD_RETRY] 재시도 탐색 K={K} · env {n}개 · 최대 {max_steps}스텝", flush=True)
    try:
        env.recorder_manager = _NoRecorder(rec)
        for k in range(K):
            if k > 0:
                if _bud != "flat":
                    # 라운드 결과를 **장면** 단위로 접는다(한 장면이 여러 슬롯에 있을 수 있다).
                    for e in range(n):
                        if env._env_results.get(e, False):
                            scene_ok.add(slot_scene[e])
                    todo = [sc for sc in range(n) if sc not in scene_ok]
                    if not todo:
                        print(f"[OPSD_RETRY]   전부 성공 — 시도 {k} 에서 종료", flush=True)
                        break
                    scores = _bud_scores(buf, slot_scene, todo, _bud_spec)
                    # 슬롯 수 = len(todo) → 균등 배분이 쓸 양과 **같다**(벽시계 중립).
                    pick = _balloc.allocate(todo, scores, len(todo), _bud_drop, _bud, _bud_rng)
                    slots = [e for e in range(n) if slot_scene[e] in todo][:len(pick)]
                    for e in range(n):                          # 모자라면 비어 있는 슬롯을 빌린다
                        if len(slots) >= len(pick):
                            break
                        if e not in slots:
                            slots.append(e)
                    plan = {int(sl): int(sc) for sl, sc in zip(sorted(slots), pick)}
                    slot_scene.update(plan)
                    _restore_slots(env, snap, plan)
                    _kept = sorted(set(pick)); _dup = len(pick) - len(_kept)
                    _best = max(scores.values()) if scores else float("nan")
                    print(f"[OPSD_RETRY]   시도 {k}: 남은 장면 {len(todo)}개 · 슬롯 {len(plan)}개 "
                          f"· **살린 장면 {len(_kept)}개 · 복제 {_dup}회 · 버린 장면 "
                          f"{len(todo) - len(_kept)}개** (모드 {_bud})", flush=True)
                    _bud_log.append({"k": k, "todo": len(todo), "kept": len(_kept),
                                     "dup": _dup, "dropped": len(todo) - len(_kept),
                                     "scored": len(scores), "best": float(_best)})
                    fail = sorted(plan)
                else:
                    fail = [e for e in range(n) if not env._env_results.get(e, False)]
                    if not fail:
                        print(f"[OPSD_RETRY]   전부 성공 — 시도 {k} 에서 종료", flush=True)
                        break
                    _sp = snap
                    _restore_subset(env, _sp, fail)
                    print(f"[OPSD_RETRY]   시도 {k}: 실패한 {len(fail)}개 되돌림"
                          + " → 처음",
                          flush=True)
            client.reset()
            _qcount = {e: 0 for e in range(n)}
            # 이 시도에서 각 env 가 실제로 본 관측과 낸 행동. 성공한 env 것만 남긴다
            # (BC 학습 데이터). 저장은 OPSD_PLAN_SAVE_DIR 이 있을 때만 한다.
            buf = ({e: {"img": [], "joint": [], "grip": [], "chunk": [], "step": [], "dense_img": [], "dense_step": []}
                    for e in range(n)} if _bud != "flat" else None)
            for _step in range(max_steps):
                active = list(env.active_env_ids)
                if not active:
                    break
                # ⚠ 서버는 청크(32스텝)마다만 질의한다. 매 스텝 저장하면 같은 관측이
                #   32번 중복돼 용량이 터진다(600×24 프레임 ≈ 14GB/시도). **재질의
                #   시점의 (관측, 32행동 청크)** 만 남긴다 — BC 에 딱 맞는 단위이기도 하다.
                need = [e for e in active if client._needs_refresh(e)] if buf is not None else []
                # 질의 번호 추적: 분기 시점 시드 지정 · 단계 인식 선택 플래그
                for e in [x for x in active if client._needs_refresh(x)]:
                    i = _qcount[e]; _qcount[e] = i + 1
                pre_obs = obs
                acts = torch.zeros(n, action_dim, device=env.device)
                try:
                    _rb = env.scene["robot"]
                    if "_grip_idx" not in _PH:
                        _want = 'finger'
                        _PH["_grip_idx"] = next((i for i, b in enumerate(_rb.body_names) if _want in b), None)
                    if _PH["_grip_idx"] is not None:
                        client._grip_pos = (_rb.data.body_pos_w[:, _PH["_grip_idx"], :] - env.scene.env_origins[:, 0:3]).detach().cpu().numpy()
                except Exception:                                  # noqa: BLE001
                    pass
                if _PH["f"] is not None and _step % _PH["every"] == 0:
                    try:
                        _row = {"step": int(_step)}
                        # 2026-11-05 22:00 · **용기가 없는 과제**(탑 쌓기)에서는 이 부분을 건너뛴다.
                        #   PHASESPEC="objs:" 처럼 용기를 비우거나, 용기 prim 에 메시가 없으면
                        #   `object_in_container` 가 던진다 — 그러면 **기록 전체가 꺼져서**
                        #   pos_/ontop_ 까지 잃는다(22:00 사고: tower4 5칸이 0행).
                        #   용기 부분만 따로 감싸서 나머지는 살린다.
                        if _PH["cont"] and _PH["cont"] not in ("none", "-"):
                            try:
                                from robolab.core.task.conditionals import object_in_container as _oic
                                for _nm in _PH["objs"]:
                                    _v = _oic(env, object=_nm, container=_PH["cont"], logical="all")
                                    _v = _v.tolist() if hasattr(_v, "tolist") else list(_v)
                                    _row[_nm] = [bool(x) for x in (_v if isinstance(_v, list) else [_v])]
                            except Exception as _ce:                  # noqa: BLE001
                                if not _PH.get("cont_warned"):
                                    print(f"[phase] 용기 판정 끔({_PH['cont']}): "
                                          f"{type(_ce).__name__} — pos/ontop 은 계속 남긴다", flush=True)
                                    _PH["cont_warned"] = True
                        # 2026-10-23: OPSD_PHASE_ONTOP="a>b,c>d" 면 "a 가 b 위에 그대로인가"도
                        #   같이 남긴다. 탑이 무너졌는지를 청크마다 알아야 **붕괴 직전 행동**을
                        #   음성으로 쓸 수 있다. "통 안인가"만으로는 붕괴를 못 본다.
                        if _PH.get("ontop"):
                            from robolab.core.task.conditionals import object_on_top as _oot
                            for _a, _b in _PH["ontop"]:
                                _w = _oot(env, object=_a, reference_object=_b, logical="all")
                                _w = _w.tolist() if hasattr(_w, "tolist") else list(_w)
                                _row[f"ontop_{_a}_{_b}"] = [bool(x) for x in (_w if isinstance(_w, list) else [_w])]
                        if _PH.get("pos"):
                            from robolab.core.task.conditionals import get_world as _gw
                            _wd = _gw(env)
                            for _nm in _PH["pos"]:
                                _p, _ = _wd.get_pose(_nm, env_id=None)
                                _row[f"pos_{_nm}"] = [[round(float(c), 4) for c in r] for r in _p.tolist()]
                        try:                                           # 22:35 — 그리퍼 닫힘값(0 열림~1 닫힘)도 같은 행에. 공 없는 런(바닐라 대조)에서 닫기 시점을 재기 위해
                            _row["grip"] = [round(float(v), 3) for v in obs["proprio_obs"]["gripper_pos"].reshape(-1).tolist()]
                        except Exception:                              # noqa: BLE001
                            pass
                        try:
                            _rb = env.scene["robot"]
                            _bn = list(_rb.body_names)
                            _want = 'finger'
                            _idx = [i for i, b in enumerate(_bn) if _want in b]
                            if _idx:
                                _gp = _rb.data.body_pos_w[:, _idx[0], :]
                                _row["pos_gripper"] = [[round(float(c), 4) for c in r]
                                                       for r in _gp.tolist()]
                                try:                                   # 놓기 막기(OPSD_PLACE_GUARD)용 손 위치(로봇 고유 감각)
                                    client._grip_pos = (_gp - env.scene.env_origins[:, 0:3]).detach().cpu().numpy()
                                except Exception:                      # noqa: BLE001
                                    pass
                            elif not _PH.get("_gwarn"):
                                print(f"[phase] 그리퍼 바디 {_want!r} 없음. 후보: {_bn[:8]}", flush=True)
                                _PH["_gwarn"] = True
                        except Exception as _ge:                   # noqa: BLE001
                            if not _PH.get("_gwarn"):
                                print(f"[phase] 그리퍼 위치 실패 — 끈다: {type(_ge).__name__}: {_ge}", flush=True)
                                _PH["_gwarn"] = True
                        _PH["f"].write(_json.dumps(_row) + "\n")
                    except Exception as _pe:                       # noqa: BLE001
                        print(f"[phase] 기록 실패 — 끈다: {type(_pe).__name__}: {_pe}", flush=True)
                        _PH["f"] = None
                try:
                    import numpy as _np
                    def _q2R(q):
                        x, y, z, w = [float(v) for v in q]
                        n = (x*x + y*y + z*z + w*w) ** 0.5; x, y, z, w = x/n, y/n, z/n, w/n
                        return _np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                                          [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                                          [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
                    def _R2q(R):
                        t = R[0,0] + R[1,1] + R[2,2]
                        if t > 0:
                            sq = (t + 1.0) ** 0.5 * 2; w = 0.25 * sq
                            x = (R[2,1] - R[1,2]) / sq; y = (R[0,2] - R[2,0]) / sq; z = (R[1,0] - R[0,1]) / sq
                        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
                            sq = (1.0 + R[0,0] - R[1,1] - R[2,2]) ** 0.5 * 2
                            w = (R[2,1] - R[1,2]) / sq; x = 0.25 * sq; y = (R[0,1] + R[1,0]) / sq; z = (R[0,2] + R[2,0]) / sq
                        elif R[1,1] > R[2,2]:
                            sq = (1.0 + R[1,1] - R[0,0] - R[2,2]) ** 0.5 * 2
                            w = (R[0,2] - R[2,0]) / sq; x = (R[0,1] + R[1,0]) / sq; y = 0.25 * sq; z = (R[1,2] + R[2,1]) / sq
                        else:
                            sq = (1.0 + R[2,2] - R[0,0] - R[1,1]) ** 0.5 * 2
                            w = (R[1,0] - R[0,1]) / sq; x = (R[0,2] + R[2,0]) / sq; y = (R[1,2] + R[2,1]) / sq; z = 0.25 * sq
                        return _np.array([x, y, z, w])
                    _cm = env.scene.sensors["wrist_cam"]
                    _rb2 = env.scene["robot"]
                    _bn2 = list(getattr(_rb2, "body_names", None) or _rb2.data.body_names)
                    if getattr(client, "_rz_body", None) is None:
                        _cand = [k for k, n in enumerate(_bn2) if "base_link" in n and k > 8] or [k for k, n in enumerate(_bn2) if "base_link" in n]
                        client._rz_body = _cand[-1] if _cand else len(_bn2) - 1
                        print(f"[reasoner] 카메라가 붙은 몸체 = {_bn2[client._rz_body]} (idx {client._rz_body}) · 후보 {[n for n in _bn2 if 'base' in n or 'hand' in n or 'Robotiq' in n][:6]}", flush=True)
                    _org = env.scene.env_origins[:, 0:3].detach().cpu().numpy()
                    _bp = _rb2.data.body_pos_w[:, client._rz_body, :].detach().cpu().numpy() - _org
                    _bq = _rb2.data.body_quat_w[:, client._rz_body, :].detach().cpu().numpy()
                    _cp = (_cm.data.pos_w - env.scene.env_origins[:, 0:3]).detach().cpu().numpy()
                    _cq = _cm.data.quat_w_ros.detach().cpu().numpy()
                    # B300 (Isaac Lab 2.x): 쿼터니언이 (w,x,y,z) 다. 아래 _q2R/_R2q 와 client._rz_R 는 B200(Lab 3)의
                    # (x,y,z,w) 를 가정하므로 여기서 한 번 xyzw 로 돌린다. 안 돌리면 공 위치·자리 추정이 수 m 어긋난다.
                    try:
                        import isaaclab.utils.warp.proxy_array  # noqa: F401  (Lab >= 3 → 이미 xyzw)
                    except Exception:
                        _bq = _bq[..., [1, 2, 3, 0]]; _cq = _cq[..., [1, 2, 3, 0]]
                    _K = _cm.data.intrinsic_matrices.detach().cpu().numpy()
                    if getattr(client, "_rz_off", None) is None:
                        # 처음(리셋 직후, 카메라 값이 유효할 때) 한 번 몸체→카메라 상대 자세를 잰다
                        _off = []
                        for e in range(_cp.shape[0]):
                            Rb = _q2R(_bq[e]); Rc = _q2R(_cq[e])
                            _off.append((Rb.T @ (_cp[e] - _bp[e]), Rb.T @ Rc))
                        client._rz_off = _off
                        print(f"[reasoner] 몸체→카메라 상대 위치(env0) = {_np.round(_off[0][0], 3).tolist()}", flush=True)
                    _pos = _np.zeros_like(_cp); _qt = _np.zeros_like(_cq)
                    for e in range(_cp.shape[0]):
                        Rb = _q2R(_bq[e]); po, Ro = client._rz_off[e]
                        _pos[e] = _bp[e] + Rb @ po
                        _qt[e] = _R2q(Rb @ Ro)
                    client._rz_cam = {"pos": _pos, "quat": _qt, "K": _K, "hw": (int(_cm.cfg.height), int(_cm.cfg.width))}
                    if int(_step) <= 64:   # 11-14 13:53 화면 빨강 칠: 양 어깨 고정 카메라 보정
                        try:
                            _ext8 = {}
                            for _nm8, _ky8 in (("over_shoulder_left_camera", "left"), ("over_shoulder_right_camera", "right")):
                                _c8 = env.scene.sensors[_nm8]; _q8 = _c8.data.quat_w_ros.detach().cpu().numpy()
                                try:
                                    import isaaclab.utils.warp.proxy_array  # noqa: F401
                                except Exception:
                                    _q8 = _q8[..., [1, 2, 3, 0]]
                                _ext8[_ky8] = {"pos": (_c8.data.pos_w - env.scene.env_origins[:, 0:3]).detach().cpu().numpy(), "quat": _q8,
                                               "K": _c8.data.intrinsic_matrices.detach().cpu().numpy(), "hw": (int(_c8.cfg.height), int(_c8.cfg.width))}
                            client._rz_ext = _ext8
                        except Exception as _e8:                                 # noqa: BLE001
                            if not getattr(client, "_rz_ext_warned", False):
                                print(f"[redfill] 어깨 카메라 보정 실패: {type(_e8).__name__}: {_e8}", flush=True); client._rz_ext_warned = True
                    client._rz_step = int(_step)
                    _vd0 = _os_env.environ.get("OPSD_VIEW_DIR", "")
                    if _vd0 and getattr(client, "_cam_dumped", 0) < 6:
                        client._cam_dumped = getattr(client, "_cam_dumped", 0) + 1
                        import json as _js0, os as _os0
                        _os0.makedirs(_vd0, exist_ok=True)
                        with open(_os0.path.join(_vd0, "cam_dump.jsonl"), "a") as _cf:
                            _cf.write(_js0.dumps({"step": int(_step), "pos": _pos.round(4).tolist(), "quat": _qt.round(5).tolist(), "K": _K[0].round(2).tolist(),
                                                  "raw_cam_pos": _cp.round(4).tolist(), "raw_cam_quat": _cq.round(5).tolist(), "body_pos": _bp.round(4).tolist(), "hw": [int(_cm.cfg.height), int(_cm.cfg.width)]}) + "\n")
                except Exception as _ce:                                   # noqa: BLE001
                    if not getattr(client, "_rz_cam_warned", False):
                        import traceback as _tb
                        print(f"[reasoner] 카메라 자세 계산 실패: {type(_ce).__name__}: {_ce} :: {_tb.format_exc()[-300:]}", flush=True)
                        client._rz_cam_warned = True
                if _PH["prompts"]:
                    # 단계가 바뀐 env 는 캐시 청크를 버려 새 프롬프트가 즉시 먹게 한다
                    _PH["cur_step"] = int(_step)                       # 2026-11-14 OPSD_RL4 조건 캐시용
                    _pm = _phase_of(env, active)
                    client._stage_of = dict(_pm)
                    # 2026-11-06 01:40 · **단계 분포를 찍는다.** blG 가 1층을 step 192 에
                    #   끝내고도 남은 1,150스텝을 아무것도 안 했다(초록 움직임 3.1%).
                    #   "단계가 안 넘어간 것" 과 "넘어갔는데 얼어붙은 것" 을 로그로 가른다.
                    if _step % 80 == 0:
                        from collections import Counter as _Cnt
                        print(f"[phase] step {int(_step)} 단계분포 {dict(sorted(_Cnt(_pm.values()).items()))}",
                              flush=True)
                    rets = {}
                    if _step == 0:
                        _HM["start"].clear(); _HM["q_at"].clear(); _HM["stage_at"].clear(); _HM["tries"].clear()
                        try:
                            _HM["q0"] = obs["proprio_obs"]["arm_joint_pos"].detach().clone()
                        except Exception:                          # noqa: BLE001
                            _HM["q0"] = None
                    for _ix in sorted(set(_pm.values())):
                        _grp = [e for e in active if _pm[e] == _ix]
                        for e in _grp:
                            if _PH["last"].get(e, _ix) != _ix:
                                client._chunks.pop(e, None)
                                # 2026-11-07 · 단계가 **올라간** env 는 팔을 초기 자세로 되돌린 뒤 다음 단계를 시작한다.
                                #   2단계가 1단계(79%)의 12% 로 무너지는 원인 후보 = 1단계 직후의 낯선 팔 자세.
                                if _HM["q0"] is not None and _ix > _PH["last"].get(e, _ix):
                                    _HM["start"][e] = int(_step)
                                    _HM["stage_at"][e] = int(_step) + 64
                                    _HM["q_at"][e] = obs["proprio_obs"]["arm_joint_pos"][e].detach().clone()
                                    print(f"[home] step {int(_step)} env {e} 단계 {_PH['last'].get(e, _ix)}→{_ix} · 초기 자세로 {64}스텝", flush=True)
                            _PH["last"][e] = _ix
                        if _HM["q0"] is not None:
                            _nst = len(_PH["prompts"]) if _PH.get("prompts") else 1
                            _lastdone = None
                            for e in _grp:
                                _s0 = _HM["start"].get(e)
                                if _s0 is not None and int(_step) < _s0 + 64:
                                    continue                       # 복귀 중
                                if int(_step) - _HM["stage_at"].get(e, 0) < 260:
                                    continue
                                if _ix >= _nst - 1:                # 마지막 단계: 이미 놓았으면 건드리지 않는다
                                    if _lastdone is None:
                                        _lastdone = {}
                                        try:
                                            import math as _m2
                                            from robolab.core.task.conditionals import get_world as _gw3
                                            _it = [x for x in ['red_block>0.62,-0.15,0.06', 'blue_block>0.62,0.0,0.06', 'green_block>0.62,0.15,0.06'] if ">" in x]
                                            _o3, _rhs3 = _it[-1].split(">", 1)
                                            _x3, _y3, _r3 = (float(v) for v in _rhs3.split(","))
                                            _pp3, _ = _gw3(env).get_pose(_o3.strip(), env_id=None)
                                            _lastdone = {k: bool(_m2.hypot(float(q[0]) - _x3, float(q[1]) - _y3) <= _r3)
                                                         for k, q in enumerate(_pp3.tolist())}
                                        except Exception:          # noqa: BLE001
                                            _lastdone = {}
                                    if _lastdone.get(e, False):
                                        continue
                                _HM["tries"][e] = _HM["tries"].get(e, 0) + 1
                                _HM["start"][e] = int(_step)
                                _HM["stage_at"][e] = int(_step) + 64
                                _HM["q_at"][e] = obs["proprio_obs"]["arm_joint_pos"][e].detach().clone()
                                client._chunks.pop(e, None)
                                print(f"[retry] step {int(_step)} env {e} 단계 {_ix} 막힘({260}스텝) → 복귀 후 재시도 #{_HM['tries'][e]}", flush=True)
                        if _HM["start"]:
                            _keep = []
                            for e in _grp:
                                _s0 = _HM["start"].get(e)
                                if _s0 is not None and int(_step) < _s0 + 64:
                                    continue                       # 되돌리는 중 — 정책 질의 안 함
                                if _s0 is not None and int(_step) == _s0 + 64:
                                    client._chunks.pop(e, None)    # 되돌린 뒤 새 관측으로 새 청크
                                _keep.append(e)
                            _grp = _keep
                        _ss = ['0:60,200,220|4:200,30,230', '0:205,150,90|1:60,200,220|5:200,30,230', '0:205,150,90|1:205,150,90|2:60,200,220|6:200,30,230']
                        if _ss:
                            _os_env.environ["OPSD_TINT_MULTI"] = _ss[min(_ix, len(_ss) - 1)]
                        # 2026-11-06 11:40 · 단계마다 **점 위치**도 바꾼다.
                        #   OPSD_DOT_PHASE="0,-20||0,0||0,20" = 단계마다 원반을 다른 자리에.
                        #   숫자 순서대로 **서로 다른 자리에 분류해 놓기** 에 필요하다.
                        #   ⚠ 지금 정밀도로 분리되는 자리는 **두 개**다 — 조종 폭 ±4cm 에
                        #     같은 자리 산포가 σ 3.8cm 라 세 자리는 서로 겹친다.
                        _dp = ""
                        if _dp:
                            _ds = _dp.split("||")
                            if _ds:
                                _os_env.environ["OPSD_DOT_OFF"] = _ds[min(_ix, len(_ds) - 1)]
                        if _grp:
                            rets.update(client.infer_batch(obs, _PH["prompts"][_ix], env_ids=_grp))
                else:
                    rets = client.infer_batch(obs, instruction, env_ids=active)
                for e in sorted(rets):
                    acts[e] = torch.as_tensor(rets[e]["action"], device=env.device)
                # OPSD_WARMUP=N: 처음 N 스텝은 초기 자세를 유지한다(리셋 직후 렌더가 물리 배치를 반영할 때까지 기다리고, 홈 자세에서 깨끗한 프레임을 얻는다)
                _WU = int(_os_env.environ.get("OPSD_WARMUP", "0") or 0)
                if _HM["q0"] is not None and int(_step) < _WU:
                    # 01:05 · 벤치 유령 5차: 순간이동 뒤 카메라를 한 번 흔들었다 되돌린다(팔이 움직인 프레임에선 유령이 없었다).
                    _wg = 0.15 if _os_env.environ.get("OPSD_BENCH", "") else 0.0
                    _tpw = int(_os_env.environ.get("OPSD_BENCH_TP", "40"))
                    for e in range(acts.shape[0]):
                        _q0e = _HM["q0"][e]
                        acts[e, : _q0e.numel()] = _q0e.to(acts.device).to(acts.dtype)
                        if _wg and (_tpw < int(_step) <= _tpw + 15 or (_os_env.environ.get("OPSD_BENCH_SPOTS", "") == "1" and 8 < int(_step) <= 20)):   # 자리판: 8스텝 배치 뒤에도 흔들어 유령 제거
                            acts[e, 0] = acts[e, 0] + _wg
                        acts[e, -1] = 0.0
                if _os_env.environ.get("OPSD_BENCH", ""):
                    try:
                        _bench_step(env, int(_step))
                    except Exception as _be:                       # noqa: BLE001
                        if not _BN.get("warned"):
                            import traceback as _tb2
                            print(f"[bench] 실패: {type(_be).__name__}: {_be} :: {_tb2.format_exc()[-400:]}", flush=True); _BN["warned"] = True
                    if _HM["q0"] is not None:
                        for e in list(_BN["done"]):
                            if e < acts.shape[0]:
                                _q0e = _HM["q0"][e]
                                acts[e, : _q0e.numel()] = _q0e.to(acts.device).to(acts.dtype)
                                acts[e, -1] = 0.0
                if _HM["start"] and _HM["q0"] is not None:
                    for e, _s0 in list(_HM["start"].items()):
                        _j = int(_step) - _s0
                        if _j == 64 and getattr(client, "_rz_world", None) is not None:
                            client._rz_world.pop(e, None)        # 귀환 끝(홈 자세) → 다음 호출에서 리즈너를 다시 부른다
                        if _j == 64 and getattr(client, "_hyb_world", None) is not None:
                            client._hyb_world.pop(e, None)       # 하이브리드도 귀환 끝에 다시 검출
                            if getattr(client, "_ptr_latch", None):
                                client._ptr_latch.pop(e, None)
                        if 0 <= _j < 64:
                            _al = min(1.0, (_j + 1) / 44)
                            _tg = _HM["q_at"][e] + (_HM["q0"][e] - _HM["q_at"][e]) * _al
                            acts[e, : _tg.numel()] = _tg.to(acts.device).to(acts.dtype)
                            acts[e, -1] = 0.0                      # 그리퍼 열기
                # ── 진단: 다 하면 멈춘다 (OPSD_FREEZE_ON_DONE="대상:용기") ────────────
                #   2026-10-23 12:50. 탑 붕괴의 **41%가 큐브를 넣은 뒤**에 일어난다
                #   (접촉 시점 중앙 step 248, 사분위 [128,248,304]). 과제를 끝내고
                #   물러나면서 친다. 그 움직임이 원인인지 가르는 대조군이다.
                #   동작은 절대 관절 목표다(DroidJointPositionActionCfg,
                #   use_default_offset=False) — 그 시점 액션을 **래치해 반복**하면
                #   팔이 그 자세에 머문다. 레이아웃을 몰라도 안전하고, 그리퍼도
                #   이미 놓은 상태(require_gripper_detached)라 그대로 둔다.
                #   에피소드는 끝까지 굴린다. 성공을 조기 확정하지 않는다 —
                #   그러면 엄격 채점이 관대 채점과 같아져 순환논법이 된다.
                if _FRZ.get("on"):
                    if _step == 0:            # 시도(k)마다 초기화 — 래치가 새 롤아웃으로 새지 않게
                        _FRZ["held"].clear(); _FRZ["at"].clear()
                    if _step % _FRZ["every"] == 0:
                        try:
                            from robolab.core.task.conditionals import object_in_container as _oic2
                            _in = _oic2(env, object=_FRZ["obj"], container=_FRZ["cont"],
                                        require_gripper_detached=True, logical="all")
                            _in = _in.tolist() if hasattr(_in, "tolist") else list(_in)
                            for e in range(n):
                                if e not in _FRZ["held"] and e < len(_in) and bool(_in[e]):
                                    _FRZ["held"][e] = acts[e].clone()
                                    _FRZ["at"][e] = _step
                        except Exception as _fe:                       # noqa: BLE001
                            print(f"[freeze] 판정 실패 — 끈다: {type(_fe).__name__}: {_fe}", flush=True)
                            _FRZ["on"] = False
                    for e, _a in _FRZ["held"].items():
                        acts[e] = _a
                for e in need:
                    if e not in client._chunks:
                        continue
                    # 키에 'observation/' 접두사가 없다 — 그건 _pack_request 가 붙인다.
                    ex = client._extract_observation(pre_obs, env_id=e)
                    buf[e]["img"].append(np.asarray(client.build_policy_image(pre_obs, env_id=e), dtype=np.uint8))
                    buf[e]["joint"].append(np.asarray(ex["joint_position"], dtype=np.float32))
                    buf[e]["grip"].append(np.asarray(ex["gripper_position"], dtype=np.float32))
                    buf[e]["chunk"].append(np.asarray(client._chunks[e], dtype=np.float32))
                    buf[e].setdefault("seed", []).append(
                        np.int64(getattr(client, "_seeds", {}).get(e) or -1))
                    _sel = getattr(client, "_selects", {}).get(e) or (None, None)
                    buf[e].setdefault("sel_scores", []).append(
                        np.asarray(_sel[0] if _sel[0] is not None else [], dtype=np.float32))
                    buf[e].setdefault("sel_pick", []).append(np.int64(_sel[1] if _sel[1] is not None else -1))
                    buf[e]["step"].append(_step)
                obs, _r, _t, _tr, _i = env.step(acts)
                _vid_hook(obs, int(_step))
            if _bud != "flat":
                for e in range(n):
                    if env._env_results.get(e, False):
                        scene_ok.add(slot_scene[e])
                got = len(scene_ok)
            else:
                got = sum(1 for e in range(n) if env._env_results.get(e, False))
            print(f"[OPSD_RETRY]   시도 {k} 끝 · 누적 성공 {got}/{n}", flush=True)
    finally:
        env.recorder_manager = rec

    if _bud != "flat":
        for e in range(n):
            if env._env_results.get(e, False):
                scene_ok.add(slot_scene[e])
        # ⚠ 바깥 평가기는 **슬롯별** `_env_results` 를 세는데, 복제 때문에 슬롯과 장면이
        #   어긋나 있다. 에피소드가 끝난 시점이므로 **장면 단위 결과를 제자리에 써 넣는다**
        #   — 이걸 안 하면 보고되는 TOTAL 이 틀린다.
        for sc in range(n):
            env._env_results[sc] = bool(sc in scene_ok)
        if _bud_log:
            _td = sum(x["dropped"] for x in _bud_log); _dp = sum(x["dup"] for x in _bud_log)
            print(f"[OPSD_BUDGET] 라운드 {len(_bud_log)}회 · 누적 버린 장면 {_td}개 "
                  f"· 누적 복제 {_dp}회 · 진행도 점수 매긴 장면 "
                  f"{sum(x['scored'] for x in _bud_log)}개", flush=True)
    final = sum(1 for e in range(n) if env._env_results.get(e, False))
    print(f"[OPSD_RETRY] 완료 · **실현 성공 {final}/{n}** "
          f"(재생이 아니라 실제 실행분이므로 이 값이 그대로 최종이다)", flush=True)
    # 남은 스텝은 전부 얼어 있으므로 본 루프는 즉시 끝난다.
    return obs
