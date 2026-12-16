# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os

import math
import numpy as np


class _SkipTint(Exception):
    """다색 칠을 마쳤으니 단색 경로를 건너뛴다 (2026-11-05 22:00)."""
import torch
import torch.nn.functional as F

from openpi_client import image_tools, websocket_client_policy

from robolab.eval.base_client import InferenceClient

logger = logging.getLogger(__name__)


class Cosmos3Client(InferenceClient):
    """ """

    IMAGE_W = 640
    IMAGE_H = 360
    OPEN_LOOP_HORIZON = 32

    def __init__(self, remote_host: str = "localhost", remote_port: int = 8000):
        """ """
        super().__init__()
        self._remote_host = remote_host
        self._remote_port = remote_port

        self._image_w = self.IMAGE_W
        self._image_h = self.IMAGE_H

        # How many actions of each 32-step chunk to execute before re-querying
        # with a fresh image. The default (32) runs the whole chunk open-loop,
        # i.e. ~2.1s blind at 15Hz — a long time during a fine grasp approach.
        # ROBOLAB_OPEN_LOOP_HORIZON lets eval trade inference cost for tighter
        # visual feedback; the server still returns 32 actions either way, so any
        # value in 1..32 just consumes a prefix of the chunk.
        self.open_loop_horizon = max(
            1, min(self.OPEN_LOOP_HORIZON,
                   32)
        )

        print(f"[{self.__class__.__name__}] open_loop_horizon={self.open_loop_horizon} "
              f"(re-queries the server every {self.open_loop_horizon} env steps)")

        display = f"{self._remote_host}:{self._remote_port}"
        print(f"[{self.__class__.__name__}] Awaiting for server on {display} to be ready...")
        self.client = self._connect()
        print(f"[{self.__class__.__name__}] Connected to {display}.")

    def _connect(self) -> websocket_client_policy.WebsocketClientPolicy:
        """ """
        return websocket_client_policy.WebsocketClientPolicy(self._remote_host, self._remote_port)

    def ask(self, raw_obs, question: str, *, env_id: int = 0, view: str = "wrist", max_tokens: int = 48) -> str:
        """LLM 방법(2026-10-05 밤): 현재 관측을 reasoner 에게 보여주고 텍스트 답을 받는다. 행동 상태는 건드리지 않는다."""
        self._fsde_env_id = env_id
        self._asking = True
        try:
            extracted = self._extract_observation(raw_obs, env_id=env_id)
            req = self._pack_request(extracted, "")
        finally:
            self._asking = False
        req["opsd_ask"] = str(question); req["opsd_ask_view"] = view; req["opsd_ask_tokens"] = int(max_tokens)
        resp = self._infer_with_retry(req)
        return str(resp.get("answer", "")) if isinstance(resp, dict) else str(resp)

    def imagine_score(self, raw_obs, action_chunk, instruction: str, *, env_id: int = 0) -> tuple[float, float]:
        """세계모델 계획(2026-10-06): 주어진 행동 청크[32,8]를 고정한 채 영상을 상상해 점수를 받는다. 행동 상태는 건드리지 않는다."""
        self._fsde_env_id = env_id
        self._asking = True
        try:
            extracted = self._extract_observation(raw_obs, env_id=env_id)
            req = self._pack_request(extracted, instruction)
        finally:
            self._asking = False
        req["opsd_action_cond"] = np.asarray(action_chunk, dtype=np.float32)
        resp = self._infer_with_retry(req)
        return float(resp.get("imagine_score", float("nan"))), float(resp.get("clamp_err", float("nan")))

    def _infer_with_retry(self, request: dict, max_retries: int = 3) -> dict:
        """ """
        import websockets.exceptions

        for attempt in range(max_retries):
            try:
                return self.client.infer(request)
            except (
                websockets.exceptions.ConnectionClosedError,
                websockets.exceptions.ConnectionClosedOK,
                OSError,
            ) as e:
                if attempt + 1 >= max_retries:
                    raise
                logger.warning(
                    "[%s] Connection lost (%s), reconnecting (attempt %d/%d)...",
                    self.__class__.__name__,
                    e,
                    attempt + 1,
                    max_retries,
                )
                self.client = self._connect()
                # Flush chunk cache so all envs re-request on next step.
                self._chunks.clear()
                self._counters.clear()

    # ── 배치 추론 (2026-10-09 도입 · 2026-10-14 기본 켜짐으로 전환).
    #
    #   base_client.infer_batch 는 "serial loop over infer" 라고 독스트링에 적힌 그대로
    #   env 하나씩 돈다. 그래서 재계획이 겹친 env 들이 **배치 1 추론을 차례로** 한다.
    #   24env 롤아웃 측정(10-09): 질의가 묶음 평균 3.1개로 몰리고, 추론이 벽시계의 15~31%.
    #   env 를 늘릴수록(공간 그룹 방식) 이 비용이 env 수에 비례해 커진다.
    #
    #   서버는 모델이 B>1 을 네이티브로 받는다(generate_samples_from_batch 의 seed 가
    #   "one for each sample"). 여기서는 재계획이 필요한 env 들의 요청을 한 번에 싸서
    #   {"opsd_batch": [req, …]} 로 보내고, 서버가 샘플별 청크 리스트를 돌려준다.
    #
    #   되돌아갈 길: 환경변수가 없거나 재계획 env 가 2개 미만이거나 서버가 배치를 거절하면
    #   (응답에 "actions" 가 없으면) 기존 직렬 경로를 그대로 쓴다. 결과는 같아야 한다 —
    #   서버가 _next_seed() 를 같은 횟수만큼 전진시키기 때문이다.
    def infer_batch(self, obs, instruction: str, *, env_ids: list[int]) -> dict[int, dict]:
        need = [e for e in env_ids if self._needs_refresh(e)]
        if len(need) < 2:
            return super().infer_batch(obs, instruction, env_ids=env_ids)
        extracted: dict[int, dict] = {}
        reqs: dict[int, dict] = {}
        for e in env_ids:
            extracted[e] = self._extract_observation(obs, env_id=e)   # _fsde_env_id 를 세운다
        for e in env_ids:
            if e in need:
                reqs[e] = self._pack_request(extracted[e], instruction)
        try:
            for i in range(0, len(need), 8):
                part = need[i : i + 8]
                if len(part) == 1:
                    # 남은 하나는 단건 질의로. ⚠ self.infer 를 부르면 _next_action 이 카운터를
                    #   전진시켜 아래 return 에서 **한 칸을 건너뛴다**. 청크만 채우고 끝낸다.
                    _e = part[0]
                    _ck = self._unpack_response(self._query_server(reqs[_e]))
                    self._set_chunk(_e, self._postprocess_chunk(_ck))
                    continue
                resp = self._query_server({"opsd_batch": [reqs[e] for e in part]})
                chunks = resp["actions"]
                if len(chunks) != len(part):
                    raise ValueError(f"응답 {len(chunks)}개 != 요청 {len(part)}개")
                seeds = resp.get("seeds") or [None] * len(part)
                for e, ck, sd in zip(part, chunks, seeds):
                    self._last_seed = sd
                    self._last_select = (None, None)
                    self._set_chunk(e, self._postprocess_chunk(np.asarray(ck)))
        except Exception as ex:                                        # noqa: BLE001
            if not getattr(self, "_batch_warned", False):
                logger.warning("[batch] 배치 추론 실패 — 직렬로 되돌린다: %s", ex)
                self._batch_warned = True
            return super().infer_batch(obs, instruction, env_ids=env_ids)
        return {e: {"action": self._next_action(e),
                    "viz": self._build_visualization(extracted[e])} for e in env_ids}

    def _extract_observation(self, raw_obs: dict, *, env_id: int = 0) -> dict:
        # env 별 trace 태그를 만들려면 _pack_request 가 env_id 를 알아야 한다.
        # base_client.infer 는 _extract_observation → _pack_request 순으로 바로
        # 이어 부르므로(robolab/eval/base_client.py:54-57) 여기서 넘겨두면 안전하다.
        self._fsde_env_id = env_id
        """ """
        left_image = raw_obs["image_obs"]["over_shoulder_left_camera"][env_id].cpu().numpy()
        left_image = image_tools.resize_with_pad(left_image, self._image_h, self._image_w)
        right_image = raw_obs["image_obs"]["over_shoulder_right_camera"][env_id].cpu().numpy()
        right_image = image_tools.resize_with_pad(right_image, self._image_h, self._image_w)
        wrist_image = raw_obs["image_obs"]["wrist_cam"][env_id].cpu().numpy()
        _wrist_hires = wrist_image                                   # 리즈너용 원본 해상도(기본 720x1280)
        wrist_image = image_tools.resize_with_pad(wrist_image, self._image_h, self._image_w)

        joint_position = raw_obs["proprio_obs"]["arm_joint_pos"][env_id].cpu().numpy()
        gripper_position = raw_obs["proprio_obs"]["gripper_pos"][env_id].cpu().numpy()
        try:                                                           # 잡기 막기(OPSD_GRASP_GUARD)용: 스텝마다 지금 그리퍼값
            if not hasattr(self, "_g_now"):
                self._g_now = {}
            self._g_now[int(env_id)] = float(np.asarray(gripper_position).reshape(-1)[0])
        except Exception:                                              # noqa: BLE001
            pass
        out = {
            "_env_id": int(env_id),
            "left_image": left_image,
            "right_image": right_image,
            "wrist_image": wrist_image,
            "joint_position": joint_position,
            "gripper_position": gripper_position,
            "wrist_hires": _wrist_hires,
        }
        for _k, _cam in (("left", "over_shoulder_left_camera"),
                         ("right", "over_shoulder_right_camera"),
                         ("wrist", "wrist_cam")):
            _m = raw_obs["image_obs"].get(f"{_cam}__objmask")
            if _m is None:
                continue
            _raw = _m[env_id].cpu().numpy()
            if _raw.ndim == 2:
                _raw = _raw[..., None]
            _ch = []
            for _c in range(_raw.shape[2]):
                _a = (_raw[..., _c] > 0.5).astype(np.uint8) * 255
                _a = np.repeat(_a[..., None], 3, axis=2)
                _ch.append(image_tools.resize_with_pad(_a, self._image_h, self._image_w)[..., :1])
            out[f"{_k}_mask"] = np.repeat(_ch[0], 3, axis=2)        # 틴트는 **대상**(첫 채널)만
            out[f"{_k}_masks"] = np.concatenate(_ch, axis=2)        # 저장은 전부
        return out

    def _draw_box(self, image, mask, rgb, wrist_h, fill=0.0):
        """뷰마다(손목 / 왼 어깨 / 오른 어깨) 그 뷰 안의 마스크 바운딩박스에 속이 빈 사각 테두리를 그린다.
        테두리 안쪽은 건드리지 않는다(블록이 그대로 보인다). 칠(tint)과 달리 물체 색을 바꾸지 않는다."""
        H0, W0 = mask.shape
        out = image.copy()
        n = 0
        for r0, r1, c0, c1 in ((0, wrist_h, 0, W0), (wrist_h, H0, 0, W0 // 2), (wrist_h, H0, W0 // 2, W0)):
            sub = mask[r0:r1, c0:c1]
            ys, xs = np.nonzero(sub)
            if not ys.size:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            t = int(max(2, min(6, round(0.06 * min(y1 - y0 + 1, x1 - x0 + 1)))))
            Y0 = max(0, y0 - t); Y1 = min(sub.shape[0] - 1, y1 + t)
            X0 = max(0, x0 - t); X1 = min(sub.shape[1] - 1, x1 + t)
            col = np.asarray(rgb, out.dtype)
            reg = out[r0:r1, c0:c1]
            if fill > 0:
                reg[Y0:Y1 + 1, X0:X1 + 1] = ((1.0 - fill) * reg[Y0:Y1 + 1, X0:X1 + 1].astype(np.float32) + fill * np.asarray(rgb, np.float32)).astype(out.dtype)
            reg[Y0:Y0 + t, X0:X1 + 1] = col
            reg[max(Y0, Y1 - t + 1):Y1 + 1, X0:X1 + 1] = col
            reg[Y0:Y1 + 1, X0:X0 + t] = col
            reg[Y0:Y1 + 1, max(X0, X1 - t + 1):X1 + 1] = col
            n += 2 * t * ((Y1 - Y0 + 1) + (X1 - X0 + 1))
        return out, n

    # ── Cosmos 리즈너가 공의 위치를 직접 판단 (OPSD_REASONER_BALL="공반지름천분율[,토큰]") ─────────
    #   OPSD_REASONER_Q="블록 설명|자리 설명" — 예: "smallest yellow cube|middle red square"
    #   청크마다 재계획이 필요한 env 의 손목뷰(칠 전 원본)를 묶어서 리즈너에 묻고 [x, y](0~1000)를 받는다.
    def _rz_R(self, q):
        x, y, z, w = [float(v) for v in q]
        n = (x * x + y * y + z * z + w * w) ** 0.5
        x, y, z, w = x / n, y / n, z / n, w / n
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def _rz_cam_of(self, e, H, W):
        cam = getattr(self, "_rz_cam", None)
        if cam is None:
            return None
        K = cam["K"][e]
        sx, sy = W / float(cam["hw"][1]), H / float(cam["hw"][0])
        return (cam["pos"][e].astype(np.float64), self._rz_R(cam["quat"][e]),
                K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy)

    def _rz_lift(self, e, u, v, z0, H, W):
        """화소 (u,v) → 환경 좌표의 테이블면(z=z0) 위 한 점."""
        c = self._rz_cam_of(e, H, W)
        if c is None:
            return None
        p, R, fx, fy, cx, cy = c
        d = R @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        if abs(d[2]) < 1e-6:
            return None
        tt = (z0 - p[2]) / d[2]
        if tt <= 0:
            return None
        return p + tt * d

    def _rz_project(self, e, X, H, W):
        c = self._rz_cam_of(e, H, W)
        if c is None:
            return None
        p, R, fx, fy, cx, cy = c
        xc = R.T @ (np.asarray(X) - p)
        if xc[2] < 0.05:
            return None
        return fx * xc[0] / xc[2] + cx, fy * xc[1] / xc[2] + cy, fx / xc[2]

    def _rz_log(self, e, key, pr, X, g, latched):
        """OPSD_VIEW_DIR/ball_log.jsonl: env 별 호출 순번(n)이 장면 덤프 파일 번호와 같다."""
        try:                                                           # 놓기 막기용: 지금 들고 가는 목표(리즈너가 고른 자리)·쥠 값
            if not hasattr(self, "_guard_tgt"):
                self._guard_tgt, self._guard_g = {}, {}
            self._guard_tgt[e] = (X[0], X[1]) if (X is not None and latched and str(key or "").startswith("spot")) else None
            self._guard_g[e] = g
            if not hasattr(self, "_grasp_tgt"):                        # 잡기 막기(OPSD_GRASP_GUARD)용: 지금 집으러 가는 블록의 월드 xy
                self._grasp_tgt = {}
            if not hasattr(self, "_grasp_cnt"):                        # 11-15 06:40 쥔 횟수(놓기→다음 블록 단계 판별, OPSD_BALL_NEAR_PRE_FROM)
                self._grasp_cnt, self._grasp_prev = {}, {}
            if latched and not self._grasp_prev.get(e):
                self._grasp_cnt[e] = self._grasp_cnt.get(e, 0) + 1
            self._grasp_prev[e] = bool(latched)
            if str(key or "").startswith("block") and X is not None and not latched:
                self._grasp_tgt[e] = (float(X[0]), float(X[1]), str(key))
            elif latched:
                self._grasp_tgt[e] = None
        except Exception:                                              # noqa: BLE001
            pass
        _vd = os.environ.get("OPSD_VIEW_DIR", "")
        if not _vd:
            return
        try:
            _ln = getattr(self, "_rzlog_n", None)
            if _ln is None:
                _ln = {}; self._rzlog_n = _ln
            n = _ln.get(e, 0); _ln[e] = n + 1
            rec = {"env": e, "n": n, "step": int(getattr(self, "_rz_step", -1) or -1), "key": key, "latched": latched, "g": None if g is None else round(g, 3), "cz": (getattr(self, "_rz_czmap", None) or {}).get(e)}
            if pr is not None:
                rec["px"] = [round(float(pr[0]), 1), round(float(pr[1]), 1)]
            if X is not None:
                rec["world"] = [round(float(X[0]), 3), round(float(X[1]), 3)]
            wd = (getattr(self, "_rz_world", None) or {}).get(e)
            if wd is not None:
                rec["block_world"] = [round(float(wd["block"][0]), 3), round(float(wd["block"][1]), 3)]
            os.makedirs(_vd, exist_ok=True)
            import json as _js
            with open(os.path.join(_vd, "ball_log.jsonl"), "a") as _f:
                _f.write(_js.dumps(rec) + "\n")
        except Exception:                                              # noqa: BLE001
            pass

    # ── 설계 ④ 하이브리드 (OPSD_HYB_BALL=1): 후보는 색 분할+기하로, 선택 규칙은 리즈너(또는 OPSD_HYB_RULE)로 ──
    def _hyb_blobs(self, img, kind):
        from scipy import ndimage
        a = np.asarray(img).astype(int)
        R, G, B = a[..., 0], a[..., 1], a[..., 2]
        if kind == "yellow":
            m = (G - B > 80) & (R - B > 100) & (R > 150) & (G > 140)      # 노란 큐브(그늘진 것 포함) · 나무 탁자(G-B≈40) 제외
        elif kind == "grey":                                                # 11-14 10:11 v8(OPSD_RED8): 중립 회색 자리(0.55,0.55,0.57) — 나무 탁자(R-B≈100) 제외
            m = (np.abs(R - G) < 22) & (np.abs(G - B) < 22) & (R > 90) & (R < 215)
        else:
            m = (R > 150) & (G < 110) & (B < 110) & (R - G > 70)
        m = ndimage.binary_closing(ndimage.binary_opening(m, iterations=1), iterations=2)
        lab, n = ndimage.label(m)
        out = []
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            if len(ys) < 100:
                continue
            out.append({"cx": float(xs.mean()), "cy": float(ys.mean()), "ymax": float(ys.max()), "w": float(xs.max() - xs.min() + 1), "h": float(ys.max() - ys.min() + 1), "area": int(len(ys))})
        return out

    def _hyb_detect(self, e, img):
        """홈 자세 화면에서 큐브·자리 후보를 찾아 월드 좌표와 물리 크기를 붙인다."""
        H, W = np.asarray(img).shape[:2]
        c = self._rz_cam_of(e, H, W)
        if c is None:
            return None
        p, Rm, fx, fy, cx, cy = c
        fwd = Rm[:, 2]
        cubes = []
        fh = fwd.copy(); fh[2] = 0.0
        fh = fh / (np.linalg.norm(fh) + 1e-9)
        for b in self._hyb_blobs(img, "yellow"):
            X = self._rz_lift(e, b["cx"], b["cy"], 0.042, H, W)    # hyb3: 블롭 중심은 대부분 윗면이므로 윗면 높이로 들어 올린다
            if X is None:
                continue
            depth = float(np.dot(X - p, fwd))
            size = max(b["w"], b["h"]) * depth / fx           # 물리 폭(m) ≈ 화소 폭 × 거리 ÷ 초점거리
            cubes.append({"world": (float(X[0]), float(X[1]), 0.03), "size": size, "px": (b["cx"], b["cy"]), "area": b["area"]})
        spots = []
        _r8 = os.environ.get("OPSD_SPOT_GREY", "") == "1"   # 11-14 13:53 회색 정적 장면(B0)도 같은 회색 자리 검출
        for b in self._hyb_blobs(img, "red") + (self._hyb_blobs(img, "grey") if _r8 else []):
            X = self._rz_lift(e, b["cx"], b["cy"], 0.005, H, W)
            if X is None:
                continue
            if _r8 and not (0.40 <= float(X[0]) <= 0.85 and abs(float(X[1])) <= 0.30 and 0.4 <= b["w"] / max(1.0, b["h"]) <= 2.5):
                continue                                                    # v8: 회색 후보는 탁자 위 자리 띠·네모꼴만(팔·그리퍼 회색 제외)
            spots.append({"world": (float(X[0]), float(X[1]), 0.005), "px": (b["cx"], b["cy"]), "area": b["area"]})
        if _r8:
            # 11-14 10:20 정정: 회색 후보에 그리퍼 밝은 부분이 섞여 3개가 맞아도 엉뚱한 자리가 1단계가 됐다(스모크 env0 (0.68,-0.055)).
            #   세 자리가 한 줄(x 차 ≤4cm)·간격 10–20cm 일 때만 검출을 쓰고, 아니면 비워 배치 기본값(0.62, −0.15/0/+0.15)을 쓴다.
            _ys = sorted(spots, key=lambda s_: s_["world"][1]); _ok = len(_ys) == 3
            if _ok:
                _xs = [s_["world"][0] for s_ in _ys]; _gp = [_ys[i + 1]["world"][1] - _ys[i]["world"][1] for i in range(len(_ys) - 1)]
                _ok = (max(_xs) - min(_xs) <= 0.04) and all(0.10 <= g_ <= 0.20 for g_ in _gp)
            if not _ok:
                print(f"[red8] env {e} 자리 검출 {len(spots)}개가 한 줄 세 자리가 아님 → 자리 목록 비움(배치 기본값 사용) {[tuple(round(v, 3) for v in s_['world'][:2]) for s_ in spots]}", flush=True)
                spots = []
        return {"cubes": cubes, "spots": spots}

    def _hyb_select(self, det, rule):
        sel_b, sel_s = (rule.split("|") + ["middle"])[:2]
        cubes, spots = det["cubes"], det["spots"]
        if not cubes:
            return None
        if sel_b == "largest":
            blk = max(cubes, key=lambda c: c["size"])
        else:
            blk = min(cubes, key=lambda c: c["size"])
        spot = None
        if spots:
            ss = sorted(spots, key=lambda s: s["world"][1])          # 월드 y: 작은 쪽이 왼쪽
            if sel_s == "left":
                spot = ss[0]
            elif sel_s == "right":
                spot = ss[-1]
            else:
                spot = ss[len(ss) // 2] if len(ss) >= 3 else min(ss, key=lambda s: abs(s["world"][1]))
        return {"block": blk["world"], "spot": None if spot is None else spot["world"], "size": blk["size"], "ncube": len(cubes), "nspot": len(spots)}

    def _hyb_select_attn_digits(self, e, img, det, nst):
        """숫자 과제: D_k 질문의 attention 에서 다른 숫자 질문의 평균을 뺀 지도로 단계별 큐브를 고른다(유일 배정)."""
        if not det["cubes"]:
            return None
        prompts = [f"Where is the yellow cube with the digit {k} printed on it? Answer with its center point as [x, y] normalized to 0-1000." for k in range(1, nst + 1)]
        contrast = os.environ.get("OPSD_ATTN_CONTRAST", "others")          # others | neutral | none
        if contrast in ("meanD", "diff"):
            prompts = prompts + [f"Where is the yellow cube with the digit {k} printed on it? Answer with its center point as [x, y] normalized to 0-1000." for k in range(nst + 1, 5)]
        src = os.environ.get("OPSD_ATTN_SRC", "last")
        _rq = {"image": np.asarray(img).astype(np.uint8), "prompts": prompts, "src": src}
        if src == "word":                                                  # p14: 질문 속 숫자 토큰 query (서버 OPSD_ATTN_HEADS 필요)
            _rq["words"] = [str(k) for k in range(1, len(prompts) + 1)][:len(prompts)]
        try:
            resp = self._query_server({"opsd_attn_batch": [_rq], "max_new": 6})
        except Exception as ex:                                            # noqa: BLE001
            print(f"[attn] 숫자 질의 실패: {type(ex).__name__}: {ex}", flush=True)
            return None
        maps = [np.asarray(m) for m in resp["maps"][0]]; gh, gw = resp["grid"]
        H, W = np.asarray(img).shape[:2]
        from PIL import Image as _PI
        cells = []
        for cb in det["cubes"]:
            mask = np.zeros((H, W), np.uint8); r = max(6, int(cb.get("w", 30) / 2)); cx, cy = int(cb["px"][0]), int(cb["px"][1])
            mask[max(0, cy - r):cy + r, max(0, cx - r):cx + r] = 255
            small = np.asarray(_PI.fromarray(mask).resize((gw, gh), _PI.BILINEAR)) / 255.0
            cells.append(small > 0.25)
        S = np.zeros((nst, len(det["cubes"])))
        for k in range(nst):
            if contrast == "diff":                                       # p14: 다른 숫자(1..4, 자기 제외) 평균을 뺀다
                M = maps[k] - np.mean([maps[j] for j in range(max(4, nst)) if j != k and j < len(maps)], axis=0)
            else:
                others = [maps[j] for j in range(nst) if j != k]
                M = maps[k] - (np.mean(others, axis=0) if others else 0.0)
            Mraw = M
            M = np.clip(M, 0, None)
            for ci, cm in enumerate(cells):
                S[k, ci] = M[cm].mean() if cm.any() else 0.0
        # 재선택(단계 k_cur>=1, OPSD_ATTN_EXCL=1): 이전 선택의 자리 월드를 그대로 쓰고(가려진 자리가 빠져 순서가 밀리는 것 방지),
        #   이미 놓인 자리(k<k_cur) 6cm 안의 큐브는 남은 숫자 후보에서 제외한다(놓인 블록1에 attention이 쏠려 2단계 목표가 틀리던 문제).
        _prev_stg = ((getattr(self, "_hyb_prev", None) or {}).get(e) or {}).get("stages")
        _kcur = int((getattr(self, "_stage_of", None) or {}).get(e, 0) or 0)
        _prev_spots = [st_.get("spot") for st_ in _prev_stg] if (_prev_stg and len(_prev_stg) == nst) else None
        # 유일 배정: 점수 큰 (k, cube) 쌍부터 그리디
        assign = {}; used = set()
        if os.environ.get("OPSD_ATTN_ASSIGN", "greedy") == "seq":
            assign[0] = int(np.argmax(S[0])); used.add(assign[0])
            for k in range(1, nst):
                Mk = np.clip(maps[k] - maps[0], 0, None)
                sc = [(Mk[cm].mean() if cm.any() else 0.0) for cm in cells]
                cand = [ci for ci in range(len(det["cubes"])) if ci not in used] or list(range(len(det["cubes"])))
                ci = max(cand, key=lambda c_: sc[c_]); assign[k] = ci; used.add(ci)
        else:
            for k, ci in sorted(((k, ci) for k in range(nst) for ci in range(len(det["cubes"]))), key=lambda p: -S[p]):
                if k in assign or ci in used: continue
                assign[k] = ci; used.add(ci)
        ss = sorted(det["spots"], key=lambda s_: s_["world"][1])
        stg = []
        for k in range(nst):
            ci = assign.get(k, int(np.argmax(S[k])))
            blk = det["cubes"][ci]
            sp = ss[k]["world"] if k < len(ss) else (0.62, -0.15 + 0.15 * k, 0.005)
            stg.append({"block": blk["world"], "spot": sp, "size": blk["size"]})
        print(f"[attn] env {e} 숫자 배정 {[assign.get(k) for k in range(nst)]} 점수행렬 {np.round(S * 1000, 2).tolist()}", flush=True)
        try:
            if os.environ.get("OPSD_VIEW_DIR", ""):
                import json as _js3
                with open(os.path.join(os.environ["OPSD_VIEW_DIR"], "stages.jsonl"), "a") as _sf:
                    _sf.write(_js3.dumps({"env": e, "step": int(getattr(self, "_rz_step", -1) or -1),
                                          "blocks": [[round(float(x), 4) for x in st_["block"][:2]] for st_ in stg],
                                          "cubes": [[round(float(x), 4) for x in cb["world"][:2]] for cb in det["cubes"]]}) + "\n")
        except Exception:                                                  # noqa: BLE001
            pass
        sel = dict(stg[0]); sel["stages"] = stg; sel.update({"ncube": len(det["cubes"]), "nspot": len(det["spots"]), "attn": {"assign": assign},
                                                             "cubes": [tuple(float(x) for x in cb["world"][:2]) for cb in det["cubes"]]})
        return sel

    def _assist_ball_hybrid(self, ex, ab, e):
        st = getattr(self, "_assist_stat", None)
        if st is None:
            st = {"on": 0, "off_close": 0, "off_hidden": 0, "spot": 0, "n": 0}; self._assist_stat = st
        hw = getattr(self, "_hyb_world", None)
        if hw is None:
            hw = {}; self._hyb_world = hw
        H, W = np.asarray(ex["wrist_image"]).shape[:2]
        _WU = int(os.environ.get("OPSD_WARMUP", "0") or 0)
        if getattr(self, "_rz_step", 1) < max(1, _WU) and e not in hw:
            # step0-stale (워밍업 구간 포함): 리셋 직후 프레임은 블록이 기본 배치로 렌더된다(물리와 다름). 월드는 고정하지 않고
            # 이 프레임 안에서만 가장 작은 블롭에 공을 그린다.
            if os.environ.get("OPSD_NOCOLOR", ""):
                if os.environ.get("OPSD_BENCH", "") and int(getattr(self, "_rz_step", -1) or -1) >= int(os.environ.get("OPSD_BENCH_REF", "32")):
                    _br = getattr(self, "_bench_ref", None)
                    if _br is None:
                        _br = {}; self._bench_ref = _br
                    if e not in _br:
                        _br[e] = np.asarray(ex["wrist_image"]).astype(np.uint8).copy()
                        if os.environ.get("OPSD_VIEW_DIR", "") and e < 4:
                            from PIL import Image as _PIr
                            _PIr.fromarray(_br[e]).save(os.path.join(os.environ["OPSD_VIEW_DIR"], f"bench_ref_e{e:02d}.png"))
                st["off_hidden"] += 1
                return ""
            det = self._hyb_detect(e, ex["wrist_image"])
            if det and det["cubes"]:
                sel = self._hyb_select(det, 'smallest|middle')
                if sel is not None:
                    pr = self._rz_project(e, sel["block"], H, W)
                    if pr is not None:
                        st["on"] += 1
                        self._rz_log(e, "block_step0", pr, sel["block"], None, False)
                        return f"{(pr[1] / H - 0.5) * 1000.0:.0f},{(pr[0] / W - 0.5) * 1000.0:.0f},{max(3.0, 0.03 * pr[2] / min(H, W) * 1000.0):.0f}"
            st["off_hidden"] += 1
            return ""
        if e not in hw:
            prev = (getattr(self, "_hyb_prev", None) or {}).get(e)
            sel = None
            if os.environ.get("OPSD_NOCOLOR", ""):
                det = None
                if prev is None and os.environ.get("OPSD_BENCH", ""):
                    sel = self._bench_select(e, ex["wrist_image"])
                elif prev is None:
                    sel = self._hyb_select_txt(e, ex["wrist_image"], 3)
            else:
                det = self._hyb_detect(e, ex["wrist_image"])
            if prev is not None:
                det = None                                           # keep-ext: 외부 리즈너 답은 재검출로 덮어쓰지 않는다(크기 규칙으로 바뀌는 버그 방지)
            if det is not None and ((prev is None and len(det["cubes"]) >= 1) or (len(det["cubes"]) >= 3 and len(det["spots"]) >= 2)):   # 첫 검출은 느슨하게, 재검출은 엄격하게
                sel = self._hyb_select_attn_digits(e, ex["wrist_image"], det, 3)
            if sel is None and prev is not None:
                sel = dict(prev)                                   # 재검출이 부실하면(가려짐 등) 이전 선택을 유지
            if sel is None:
                st["off_hidden"] += 1
                return ""
            hw[e] = sel
            hw[e]["z_close"] = None
            hw[e]["last_px"] = None
            if getattr(self, "_hyb_prev", None) is None:
                self._hyb_prev = {}
            self._hyb_prev[e] = {k: v for k, v in sel.items() if k in ("block", "spot", "size", "ncube", "nspot", "stages", "ext", "cubes")}
            if e < 4 or getattr(self, "_hyb_logn", 0) < 8:
                self._hyb_logn = getattr(self, "_hyb_logn", 0) + 1
                print(f"[hyb] env {e} 큐브 {sel['ncube']}개(고른 크기 {sel['size']*100:.1f}cm) 자리 {sel['nspot']}개 → block={np.round(sel['block'][:2], 3).tolist()} spot={None if sel['spot'] is None else np.round(sel['spot'][:2], 3).tolist()}", flush=True)
        rec = hw[e]
        if rec.get("stages"):
            _si = int((getattr(self, "_stage_of", None) or {}).get(e, 0))
            _si = max(0, min(_si, len(rec["stages"]) - 1))
            if rec.get("cur_stage") != _si:
                stg = rec["stages"][_si]
                rec["block"], rec["spot"], rec["size"] = stg["block"], stg["spot"], stg["size"]
                rec["ref_block"], rec["ref_spot"] = stg["block"], stg["spot"]
                rec["cur_stage"] = _si; rec["z_close"] = None
                rec.pop("fresh_block", None); rec.pop("fresh_spot", None)
                (getattr(self, "_ptr_latch", None) or {}).pop(e, None)
        try:
            g = float(np.asarray(ex.get("gripper_position")).reshape(-1)[0])
        except Exception:                                               # noqa: BLE001
            g = None
        cam = self._rz_cam_of(e, H, W)
        cz = None if cam is None else float(cam[0][2])
        _czm = getattr(self, "_rz_czmap", None)
        if _czm is None:
            _czm = {}; self._rz_czmap = _czm
        _czm[e] = None if cz is None else round(cz, 3)
        latch = getattr(self, "_ptr_latch", None)
        if latch is None:
            latch = {}; self._ptr_latch = latch
        # 쥠 판단: 그리퍼가 닫힌 채(g>0.25) 카메라가 닫힌 시점보다 5cm 이상 올라감(= 들어 올림)
        # 쥠 판단(latch3): 그리퍼가 반쯤 닫힌 채(0.25~0.85, 꽉 닫힘=빈손) 카메라가 '마지막으로 열려 있던 때'보다 LIFT 만큼 올라가면 쥔 것.
        #   (이전 방식은 '처음 반쯤 닫힌 호출' 기준이라, 쥐고 드는 동작이 한 청크(32스텝) 안에 끝나면 상승을 못 봤다)
        if g is not None and cz is not None:
            if g < 0.15:                                               # 열린 상태 중 가장 낮았던 카메라 높이(≈잡기 직전 높이). 홈(높음)에서 연 것이 기준이 되면 들어도 못 잡던 문제 수정
                rec["z_open"] = cz if rec.get("z_open") is None else min(rec["z_open"], cz)
            # 기준 높이(OPSD_HYB_ZREF=open|all): all 이면 열림/반닫힘 구분 없이 지금까지 가장 낮았던 높이(하강+닫힘이 한 청크 안에 끝나 열린 호출이 높게만 찍힌 누락 방지)
            if os.environ.get("OPSD_HYB_ZREF", "open") == "all" and g <= 0.9:
                rec["z_low"] = cz if rec.get("z_low") is None else min(rec["z_low"], cz)
            if 0.18 <= g <= float(os.environ.get("OPSD_HYB_GMAX","0.65")):   # 빈손 닫힘은 0.68~1.0 을 지나감
                rec["mid_cnt"] = rec.get("mid_cnt", 0) + 1
                zo = rec.get("z_low") if os.environ.get("OPSD_HYB_ZREF", "open") == "all" else rec.get("z_open")
                if rec["mid_cnt"] >= 1:
                    latch[e] = True
                elif zo is not None and cz > zo + float(os.environ.get("OPSD_HYB_LIFT", "0.025")) and rec["mid_cnt"] >= 1:
                    latch[e] = True
        if g is not None and (g < 0.15 or g > 0.9):   # 열림 또는 꽉 닫힘(빈손) → 쥠 해제
            rec["mid_cnt"] = 0
            latch.pop(e, None)
        key = "spot" if (latch.get(e) and rec["spot"] is not None) else "block"
        pr = self._rz_project(e, rec[key], H, W)
        _wide = int((getattr(self, "_gc2", None) or {}).get(e, 0)) >= 1   # 11-15 11:55 좁은 게이트는 첫 블록만, 한 번 쥔 뒤(밀린 블록)는 기준 넓은 게이트
        gate = 70.0 if _wide else 25.0
        if pr is not None:
            gate = max(gate, (0.12 if _wide else 0.04) * pr[2])   # 월드 10cm 에 해당하는 화소
        self._trk_size = 0.05   # 2026-11-14 RL4: 물체 크기별 SAM 상자 상한
        hit = self._hyb_track(ex["wrist_image"], key, pr, gate)
        _thr = 0.02 * H * W
        rec.pop("near_hit", None)
        # 11-15 17:10 bK10 · OPSD_TRACK_ATTN=1: 결합 주의 추적기 — 매 호출 SAM 큐브 후보 중 '숫자 d' 대비 단어 주의 최대(원본 화면, 오프라인 정체 97.4% vs 가까운 후보 90.4%)
        _ta_do = key == "block" and not latch.get(e) and bool(rec.get("stages"))
        if _ta_do:
            # 11-15 17:45 bK11: 중요한 순간에만 — ① 단계 첫 호출 ② 가벼운 추적기가 놓침 ③ 손이 목표 OPSD_TRACK_ATTN_NEAR_M(15cm) 안에 처음 ④ 그 사이 OPSD_TRACK_ATTN_EVERY(4) 호출마다
            _cs = int(rec.get("cur_stage") or 0); _ta = rec.setdefault("_ta", {"stage": None, "k": 0, "near": False})
            _first = _ta["stage"] != _cs
            if _first:
                _ta.update(stage=_cs, k=0, near=False)
            else:
                _ta["k"] += 1
            _nearf = False
            _gp = getattr(self, "_grip_pos", None); _tb = rec.get("block")
            if not _ta["near"] and _gp is not None and len(_gp) > e and _tb is not None:
                if ((float(_gp[e][0]) - 0.018 - float(_tb[0])) ** 2 + (float(_gp[e][1]) + 0.002 - float(_tb[1])) ** 2) ** 0.5 <= 0.15:
                    _nearf = True; _ta["near"] = True
            _per = _ta["k"] > 0 and _ta["k"] % 4 == 0
            _ta_do = _first or hit is None or _nearf or _per
        if _ta_do:
            try:
                _ah = self._attn_track_pick(e, ex["wrist_image"], rec, H, W)
                if _ah is not None:
                    hit = _ah; rec["near_hit"] = True; rec["nc_miss"] = 0; rec["miss_cnt"] = 0
            except Exception as _ae:                                       # noqa: BLE001
                print(f"[track-attn] 실패 {_ae}", flush=True)
        if hit is not None:
            cxp, cyp, area = hit
            Xn = self._rz_lift(e, cxp, cyp, (0.042 if key == "block" else 0.005), H, W)
            _ref = rec.get("ref_" + key) or rec.get(key)
            if rec.get("ref_" + key) is None:
                rec["ref_" + key] = rec.get(key)
            _rm = 0.06 if _wide else 0.03
            if _rm > 0 and Xn is not None and _ref is not None and ((Xn[0] - _ref[0]) ** 2 + (Xn[1] - _ref[1]) ** 2) ** 0.5 > _rm \
                    and not (key == "block" and latch.get(e)) and not rec.get("near_hit"):
                hit = None                                              # 기준 위치에서 너무 먼 블롭 = 다른 큐브 → 무시
        if hit is not None and key == "block" and os.environ.get("OPSD_HYB_REF_FOLLOW", "") and Xn is not None:
            _oth = self._hyb_other_cubes(rec)
            if not any(((Xn[0] - o_[0]) ** 2 + (Xn[1] - o_[1]) ** 2) ** 0.5 < 0.06 for o_ in _oth):
                rec["ref_block"] = (float(Xn[0]), float(Xn[1]), rec["block"][2] if rec.get("block") else 0.03)
        if hit is not None:
            cxp, cyp, area = hit
            rec["miss_cnt"] = 0
            if key == "block":
                (getattr(self, "_lost", None) or self.__dict__.setdefault("_lost", {})).pop(e, None)   # 01:05 못 찾음 연속 횟수 초기화
            if Xn is not None:                                       # 매칭된 블롭으로 월드 추정을 갱신(다음 청크의 예측이 좋아진다)
                rec[key] = (float(Xn[0]), float(Xn[1]), rec[key][2])
                rec["fresh_" + key] = getattr(self, "_rz_step", 0)
            rpx = 1.0 * (area / np.pi) ** 0.5 * (1.0 if key == "block" else 0.6)
            st["on"] += 1
            if key == "spot":
                st["spot"] += 1
            self._rz_log(e, key + "_blob", (cxp, cyp, 0.0), rec[key], g, bool(latch.get(e)))
            return f"{(cyp / H - 0.5) * 1000.0:.0f},{(cxp / W - 0.5) * 1000.0:.0f},{max(3.0, rpx / min(H, W) * 1000.0):.0f}"
        # 블롭을 못 찾음: 최근 OPSD_HYB_FALLBACK 스텝 안에 갱신된 월드 추정이 있으면 투영 위치에 그린다(hyb4). 아니면 블록은 숨김, 자리는 투영.
        _fb = int(os.environ.get("OPSD_HYB_FALLBACK", "0") or 0)
        _fresh = rec.get("fresh_" + key, -1000000000)
        _refk = rec.get("ref_" + key)
        _fb_ok = True
        if _refk is not None:
            _fb_ok = ((rec[key][0] - _refk[0]) ** 2 + (rec[key][1] - _refk[1]) ** 2) ** 0.5 <= 0.03
        if pr is not None and key == "block" and _fb > 0 and _fb_ok and getattr(self, "_rz_step", 0) - _fresh <= _fb:
            st["on"] += 1
            self._rz_log(e, "block_proj_fb", pr, rec[key], g, bool(latch.get(e)))
            rpx = 0.03 * pr[2]
            return f"{(pr[1] / H - 0.5) * 1000.0:.0f},{(pr[0] / W - 0.5) * 1000.0:.0f},{max(3.0, rpx / min(H, W) * 1000.0):.0f}"
        if pr is None or key == "block":
            # 재획득(OPSD_HYB_REACQ=N): 블록을 N호출 연속 못 찾으면(쥔 상태 제외) 현재 프레임에서 큐브를 다시 검출해 기준 위치에서
            #   REACQ_M 안의 가장 가까운 큐브로 목표 월드를 옮긴다. (1단계 중 밀려난 블록이 기준에서 6cm 넘게 벗어나 공이 영영 숨겨지던 문제)
            #   이미 놓인 이전 단계 자리 5cm 안의 큐브는 제외.
            _rq = 2
            if key == "block" and _rq > 0 and not latch.get(e):
                rec["miss_cnt"] = rec.get("miss_cnt", 0) + 1
                if rec["miss_cnt"] >= _rq:
                    rec["miss_cnt"] = 0
                    _det = self._hyb_detect(e, ex["wrist_image"])
                    if _det and _det["cubes"]:
                        # v2: 기준 = 마지막으로 추적된 위치(밀려난 블록을 따라감), 게이트 기본 25cm, 다른 단계 블록 추정 6cm 안 큐브와 이미 놓인 자리 5cm 안 큐브는 제외
                        _refw = rec.get("block") or rec.get("ref_block") or rec.get("block")
                        _done = []; _others = []
                        if rec.get("stages"):
                            _cs = int(rec.get("cur_stage") or 0)
                            _done = [s_["spot"] for s_ in rec["stages"][:_cs] if s_.get("spot") is not None]
                            _others = [s_["block"] for k_, s_ in enumerate(rec["stages"]) if k_ != _cs and s_.get("block") is not None]
                        _rm2 = float(os.environ.get("OPSD_HYB_REACQ_M", "0.25"))
                        _best = None
                        for c_ in _det["cubes"]:
                            w_ = c_["world"]
                            if any(((w_[0] - s_[0]) ** 2 + (w_[1] - s_[1]) ** 2) ** 0.5 < 0.05 for s_ in _done):
                                continue
                            if any(((w_[0] - o_[0]) ** 2 + (w_[1] - o_[1]) ** 2) ** 0.5 < 0.06 for o_ in _others):
                                continue
                            dd_ = ((w_[0] - _refw[0]) ** 2 + (w_[1] - _refw[1]) ** 2) ** 0.5 if _refw is not None else 0.0
                            if dd_ <= _rm2 and (_best is None or dd_ < _best[0]):
                                _best = (dd_, c_)
                        if _best is not None:
                            c_ = _best[1]
                            rec["block"] = (float(c_["world"][0]), float(c_["world"][1]), rec["block"][2] if rec.get("block") else 0.03)
                            rec["ref_block"] = rec["block"]
                            rec["fresh_block"] = getattr(self, "_rz_step", 0)
                            _px = c_["px"]; rpx = 1.0 * (c_["area"] / np.pi) ** 0.5
                            st["on"] += 1
                            self._rz_log(e, "block_reacq", (_px[0], _px[1], 0.0), rec["block"], g, bool(latch.get(e)))
                            return f"{(_px[1] / H - 0.5) * 1000.0:.0f},{(_px[0] / W - 0.5) * 1000.0:.0f},{max(3.0, rpx / min(H, W) * 1000.0):.0f}"
            # 23:20 · (a) NOCOLOR 재획득: 블록을 못 찾으면 SAM 자동 마스크로 큐브를 다시 찾아 기준에서 OPSD_HYB_REACQ_M 안의 가장 가까운 것으로 옮긴다.
            #   v4 실패 해부: 접근 중 블록이 7–11cm 밀리면 기준 6cm 밖이라 영영 못 찾고 공이 사라졌다(B1 env0·B2 env3·B3 env5).
            if key == "block" and not latch.get(e) and os.environ.get("OPSD_NOCOLOR", ""):
                rec["nc_miss"] = rec.get("nc_miss", 0) + 1
                if rec["nc_miss"] >= 2:
                    rec["nc_miss"] = 0
                    _rq2 = self._nc_reacq(e, ex["wrist_image"], rec, H, W)
                    if _rq2 is not None:
                        _d2, _cx2, _cy2, _Xw2, _ar2 = _rq2
                        rec["block"] = (float(_Xw2[0]), float(_Xw2[1]), rec["block"][2] if rec.get("block") else 0.03)
                        rec["ref_block"] = rec["block"]; rec["fresh_block"] = getattr(self, "_rz_step", 0)
                        (getattr(self, "_lost", None) or {}).pop(e, None)
                        rpx = 1.0 * (_ar2 / np.pi) ** 0.5; st["on"] += 1
                        self._rz_log(e, "block_reacq", (_cx2, _cy2, 0.0), rec["block"], g, bool(latch.get(e)))
                        return f"{(_cy2 / H - 0.5) * 1000.0:.0f},{(_cx2 / W - 0.5) * 1000.0:.0f},{max(3.0, rpx / min(H, W) * 1000.0):.0f}"
            # (b) OPSD_BALL_ALWAYS=1: 그래도 못 찾으면 공을 숨기지 않고 마지막으로 아는 위치(투영) 에 그린다. 화면 밖이면 그 방향의 가장자리에.
            # 00:50 정정: 투영 공은 추정이 최근 OPSD_BALL_ALWAYS_FRESH 스텝 안에 확인된 때만. 오래된 추정은 밀린 블록의 옛 자리를 가리켜
            #   (q 런: 공 프레임의 11–20% 가 실제 블록에서 10cm+ 떨어진 투영) 공 없음보다 나빴다(B0 같은 시드 6/16 → 2/16).
            _fr_ok = getattr(self, "_rz_step", 0) - rec.get("fresh_block", -1000000000) <= 128
            if key == "block" and not latch.get(e):
                # 01:05 · 블록을 못 찾은 연속 청크 수. 플래너가 OPSD_LOST_CHUNKS 이상이면 초기 자세로 되돌려 탁자 전체를 보게 한다(다시 찾기).
                # 02:30 정정: 카메라가 추정 블록에 OPSD_LOST_CZ(0.3m) 안으로 내려온 접근 중에는 세지 않는다 — q3 복귀 32회 중 18회가 접근 도중 끊김.
                _lo = getattr(self, "_lost", None)
                if _lo is None: _lo = {}; self._lost = _lo
                if cz is None or cz >= 0.3:
                    _lo[e] = _lo.get(e, 0) + 1
            st["off_hidden"] += 1
            self._rz_log(e, key + "_nomatch", None, rec[key], g, bool(latch.get(e)))
            return ""
        st["spot"] += 1
        rpx = 0.04 * pr[2]
        st["on"] += 1
        self._rz_log(e, key, pr, rec[key], g, bool(latch.get(e)))
        return f"{(pr[1] / H - 0.5) * 1000.0:.0f},{(pr[0] / W - 0.5) * 1000.0:.0f},{max(3.0, rpx / min(H, W) * 1000.0):.0f}"

    def _fill_prompt(self, e, p):
        """02:05 · 지시문 틀의 {color}·{where} 를 리즈너 계획의 지금 단계로 채운다. 틀이 아니면 그대로."""
        if "{" not in (p or ""):
            return p
        try:
            rec = (getattr(self, "_hyb_world", None) or {}).get(e) or {}
            stg = rec.get("stages") or [rec]
            st = stg[min(int(rec.get("cur_stage") or 0), len(stg) - 1)] if stg else {}
            col = st.get("color") or "yellow"
            if str(col).startswith("number"):
                col = "yellow"   # 21:15 — 정책은 숫자를 안 읽는다. 숫자 블록은 전부 노랑 → "yellow block"(B0 와 같은 말)
            sp = st.get("spot")
            mode = os.environ.get("OPSD_BENCH", "")
            if sp is None:
                where = "on the target"
            elif mode == "b3":
                where = "on the red square"   # 11-14 v8: 지금 빈칸만 시뮬에서 빨강"
            else:
                y = float(sp[1]); x = float(sp[0])
                # 03:25 정정: 정책은 로봇 기준 좌우(왼쪽 = 월드 +y)로 읽는다. 화면 기준(−y=left)으로 준 b3q 는 1단계 0%·2단계(가운데) 69% — 좌우가 뒤집혔다.
                lr = "left" if y > 0.07 else ("right" if y < -0.07 else "middle")
                if mode in ("b1", "b2") and os.environ.get("OPSD_BENCH_SPOTS", "") == "1":
                    # 01:30 · 색-말-행동 결합 실험(OPSD_CSPOT_EXP): conflict=공과 다른 색 이름 · tint=화면 칠 색 "purple" · phrase="square" · pos=색+좌우
                    _c = st.get("spot_color") or "red"; 
                    where = f"on the {_c} spot"
                elif mode in ("b1", "b2"):
                    fb = "far " if x > 0.50 else ("near " if x < 0.42 else "")
                    where = f"on the {fb}{lr} part of the table"
                else:
                    # 09:00 통합: B0 는 좌우 없이 "on the red spot"(b3hh 에서 잰 문장과 같다). 평문 지시(b3r)만 OPSD_WHERE_LR=1 로 좌우를 넣는다.
                    where = "on the red spot"
            return p.format(color=col, where=where, num=min(int(rec.get("cur_stage") or 0), len(stg) - 1) + 1 if stg else 1)
        except Exception as _fe:                                           # noqa: BLE001
            if not getattr(self, "_fill_warned", False):
                print(f"[plain] 지시문 채우기 실패: {_fe}", flush=True); self._fill_warned = True
            return p.replace("{color}", "yellow").replace("{where}", "on the target")

    def _nc_sam(self, img, pts, cube=None, side=None):
        """OPSD_NOCOLOR: SAM 점 프롬프트로 모양 따기. 반환 [(bool 마스크 또는 None, 점수)] — 넓이·꽉참으로 물체 하나인지 거른다."""
        img = np.asarray(img).astype(np.uint8); H, W = img.shape[:2]
        pts2 = [(float(x), float(y)) for x, y in pts]
        key = (hash(img[::16, ::16].tobytes()), tuple((round(x), round(y)) for x, y in pts2), tuple(side) if side else None)
        cache = getattr(self, "_nc_cache", None)
        if cache is None or len(cache) > 256:
            cache = {}; self._nc_cache = cache
        if key in cache:
            return cache[key]
        ok = [(0 <= x < W and 0 <= y < H) for x, y in pts2]
        q = [pt for pt, o in zip(pts2, ok) if o]
        res = [(None, 0.0)] * len(pts2)
        if q:
            try:
                r = self._query_server({"opsd_sam_points": [{"image": img, "points": q}]})
                ms, ss = r["masks"][0], r["scores"][0]
            except Exception as ex_:                                          # noqa: BLE001
                if not getattr(self, "_nc_warned", False):
                    print(f"[nocolor] SAM 실패: {type(ex_).__name__}: {ex_}", flush=True); self._nc_warned = True
                ms, ss = [], []
            it = iter(zip(ms, ss)); res = []
            amin, amax = 0.0006, float(os.environ.get("OPSD_NC_AMAX", "0.04"))
            for o in ok:
                if not o:
                    res.append((None, 0.0)); continue
                try:
                    m, sc = next(it)
                except StopIteration:
                    res.append((None, 0.0)); continue
                m = np.asarray(m).astype(bool); ar = m.sum() / float(H * W)
                good = sc >= 0.7 and amin <= ar <= amax
                if good:
                    ys, xs = np.nonzero(m); bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
                    good = (m.sum() / float(bw * bh) >= 0.45) and (0.25 <= bw / bh <= 4.0)
                # 큐브 칠·추적이면 화면 아래 가장자리에 닿는 조각(그리퍼 손가락)은 버린다(OPSD_NC_NOBOTTOM)
                if good and cube is not None and cube[len(res)]:
                    # 화면 아래 끝에 닿고 어두운 회색이면(그리퍼 손가락) 버린다. 블록이 아래 끝에 걸린 경우는 살린다.
                    if np.nonzero(m)[0].max() >= H - 3 and float(img[m].mean()) < 85.0:
                        good = False
                # 2026-11-12 00:30 · 블록 칠 크기 상한(OPSD_NC_SIDE_K, 기본 2.2): 투영한 블록 한 변(px)의 K 배보다 큰 상자면 버린다.
                #   SAM 이 탁자 결 전체를 잡아 하늘색이 탁자 위에 번진 프레임이 있었다(b1n123 env0 step96).
                if good and side is not None and side[len(res)]:
                    ys, xs = np.nonzero(m)
                    if max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) > 2.2 * side[len(res)]:
                        good = False
                res.append((m if good else None, float(sc)))
        cache[key] = res
        return res

    @staticmethod
    def _nc_parse(t, W, H):
        import re as _re
        q = _re.findall(r"[\[\(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\]\)]", t or "")
        if q:
            x1, y1, x2, y2 = [int(v) for v in q[-1]]
            if x2 > x1 and y2 > y1 and max(x1, y1, x2, y2) <= 1000:
                return ((x1 + x2) / 2000.0 * W, (y1 + y2) / 2000.0 * H)
        p_ = _re.findall(r"[\[\(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\]\)]", t or "")
        if p_ and max(int(p_[-1][0]), int(p_[-1][1])) <= 1000:
            return (int(p_[-1][0]) / 1000.0 * W, int(p_[-1][1]) / 1000.0 * H)
        return None

    def _hyb_select_txt(self, e, img, nst):
        """OPSD_NOCOLOR: 리즈너(2B) 글 답변으로 숫자 1..4 큐브와 1..nst 번째 자리 위치를 받는다(색 규칙·정답 없음).
        좌표가 없으면 질문 문장을 바꿔 최대 2번 더 묻는다. 그래도 없으면 큐브=attention 최댓점, 자리=과제 기본 자리(기록)."""
        img = np.asarray(img).astype(np.uint8); H, W = img.shape[:2]
        side = {1: "left", 2: "middle", 3: "right"}
        V = [
            (lambda k: f"Find the yellow cube with the digit {k} printed on it. Reply with only its bounding box as [x1, y1, x2, y2] normalized to 0-1000.",
             lambda k: f"There are red square spots on the table. Find the {side.get(k, 'left')} one. Reply with only its bounding box as [x1, y1, x2, y2] normalized to 0-1000."),
            (lambda k: f"Where is the yellow cube showing the digit {k}? Reply with only its center point as [x, y] normalized to 0-1000.",
             lambda k: f"Where is the {side.get(k, 'left')} red square on the table? Reply with only its center point as [x, y] normalized to 0-1000."),
            (lambda k: f"Look at the digits printed on the yellow cubes. Which cube shows {k}? Give its bounding box [x1, y1, x2, y2] in 0-1000 coordinates.",
             lambda k: f"Among the red squares on the table, which one is the {side.get(k, 'left')}-most? Give its bounding box [x1, y1, x2, y2] in 0-1000 coordinates."),
        ]
        items = [("cube", k) for k in range(1, 5)] + [("spot", k) for k in range(1, nst + 1)]
        got = {}; tries = {}; texts = {}
        import re as _re2, itertools as _it
        qa = [f"There are {nst} red square spots on the table. Reply with only their bounding boxes as a list [[x1, y1, x2, y2], ...] normalized to 0-1000, one box per spot.",
              f"List every red square on the table. For each, give its bounding box [x1, y1, x2, y2] normalized to 0-1000. Reply with only the list.",
              f"Look at the row of {nst} red squares on the table, from left to right. Reply with only their bounding boxes [[x1, y1, x2, y2], ...] normalized to 0-1000."]
        nrep = max(1, 6 // len(qa))
        reqs_ = [{"prompt": q_, "image": img} for q_ in qa for _ in range(nrep)]
        tx_all = []
        for _round in range(3):
          try:
            tx_all += [str(x_) for x_ in self._query_server({"opsd_reason_batch": reqs_, "max_new": int(os.environ.get("OPSD_TXT_TOK", "700"))})["texts"]]
          except Exception as ex_:                                          # noqa: BLE001
            print(f"[txtsel] 자리 투표 질의 실패: {ex_}", flush=True)
          tx_ = tx_all
          pts_ = []
          for t_ in tx_:
              tail = t_.split("</think>")[-1] if "</think>" in t_ else t_
              seen = []
              for m_ in _re2.findall(r"[\[\(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\]\)]", tail):
                  x1, y1, x2, y2 = (int(v) for v in m_)
                  if x2 > x1 and y2 > y1 and max(x1, y1, x2, y2) <= 1000:
                      c_ = ((x1 + x2) / 2000.0 * W, (y1 + y2) / 2000.0 * H)
                      if all(((c_[0] - o[0]) ** 2 + (c_[1] - o[1]) ** 2) ** 0.5 >= 25 for o in seen):
                          seen.append(c_)
              pts_ += seen
          cl = []                                                           # [합 x, 합 y, 표]
          for c_ in pts_:
              for k_ in cl:
                  if ((c_[0] - k_[0] / k_[2]) ** 2 + (c_[1] - k_[1] / k_[2]) ** 2) ** 0.5 < 25:
                      k_[0] += c_[0]; k_[1] += c_[1]; k_[2] += 1; break
              else:
                  cl.append([c_[0], c_[1], 1])
          cl = sorted(([k_[0] / k_[2], k_[1] / k_[2], k_[2]] for k_ in cl), key=lambda k_: -k_[2])[:7]
          def _row_ok(cs_):
              Ws = [self._rz_lift(e, c_[0], c_[1], 0.005, H, W) for c_ in cs_]
              if any(w_ is None for w_ in Ws):
                  return False
              Ws = sorted(Ws, key=lambda w_: w_[1])
              xs_ = [w_[0] for w_ in Ws]; gaps = [Ws[i + 1][1] - Ws[i][1] for i in range(len(Ws) - 1)]
              if max(xs_) - min(xs_) > 0.05 or min(gaps) < 0.06:
                  return False
              return max(gaps) / min(gaps) <= 1.35
          best = None
          if len(cl) >= nst:
              for comb in _it.combinations(cl, nst):
                  if _row_ok(comb):
                      sc_ = sum(k_[2] for k_ in comb)
                      if best is None or sc_ > best[0]:
                          best = (sc_, comb)
              how = "투표·한줄"
              if best is None:
                  best = (sum(k_[2] for k_ in cl[:nst]), tuple(cl[:nst])); how = "투표·한줄아님"
              cs = sorted(best[1], key=lambda k_: k_[0])
              for k, c_ in enumerate(cs, 1):
                  got[("spot", k)] = (c_[0], c_[1]); tries[("spot", k)] = f"{how}({c_[2]}/{len(tx_)})"
          if best is not None and how == "투표·한줄" and min(k_[2] for k_ in best[1]) >= 3:
              break
        texts[("spotvote", 0)] = f"답 {len(tx_)}개 · 중심 {len(pts_)}개 · 묶음 {[(int(k_[0]), int(k_[1]), k_[2]) for k_ in cl]}"
        print(f"[txtsel] env {e} 자리 투표 {texts[('spotvote', 0)]} → {[tries.get(('spot', k)) for k in range(1, nst + 1)]}", flush=True)
        for v in range(3):
            todo = [it for it in items if it not in got]
            if not todo:
                break
            reqs = [{"prompt": (V[v][0] if w == "cube" else V[v][1])(k), "image": img} for w, k in todo]
            try:
                r = self._query_server({"opsd_reason_batch": reqs, "max_new": int(os.environ.get("OPSD_TXT_TOK", "700"))})
                tx = [str(x) for x in r["texts"]]
            except Exception as ex_:                                          # noqa: BLE001
                print(f"[txtsel] 질의 실패: {type(ex_).__name__}: {ex_}", flush=True); tx = [""] * len(todo)
            for it, t in zip(todo, tx):
                c = self._nc_parse(t, W, H); texts[it] = t[-160:]
                if c is not None:
                    got[it] = c; tries[it] = v + 1
        # 대체: 큐브 = attention meanD 최댓점, 자리 = 과제 기본 자리
        fb = {}
        cub = {k: got[("cube", k)] for k in range(1, 5) if ("cube", k) in got}
        dup = any(((cub[a_][0] - cub[b_][0]) ** 2 + (cub[a_][1] - cub[b_][1]) ** 2) ** 0.5 < 35 for a_ in cub for b_ in cub if a_ < b_)
        if dup:
            try:
                prompts = [f"Where is the yellow cube with the digit {k} printed on it? Answer with its center point as [x, y] normalized to 0-1000." for k in range(1, 5)]
                resp = self._query_server({"opsd_attn_batch": [{"image": img, "prompts": prompts, "src": "last"}], "max_new": 6})
                maps = [np.asarray(m_) for m_ in resp["maps"][0]]; gh, gw = resp["grid"]
                mm = np.mean(maps[:4], axis=0); D = {k: (maps[k - 1] - mm).reshape(gh, gw) for k in range(1, 5)}
                def at(k, c):
                    return float(D[k][min(gh - 1, int(c[1] / H * gh)), min(gw - 1, int(c[0] / W * gw))])
                taken = []
                for k in sorted(cub, key=lambda k_: -at(k_, cub[k_])):
                    c = cub[k]
                    if any(((c[0] - t[0]) ** 2 + (c[1] - t[1]) ** 2) ** 0.5 < 35 for t in taken):
                        M = D[k].copy()
                        for t in taken:
                            ty, tx = int(t[1] / H * gh), int(t[0] / W * gw)
                            M[max(0, ty - 2):ty + 3, max(0, tx - 2):tx + 3] = -1000000000.0
                        iy, ix = np.unravel_index(int(np.argmax(M)), M.shape)
                        c = ((ix + 0.5) / gw * W, (iy + 0.5) / gh * H); got[("cube", k)] = c; fb[("cube", k)] = "겹침→attention"
                    taken.append(c)
            except Exception as ex_:                                      # noqa: BLE001
                print(f"[txtsel] 겹침 정리 실패: {ex_}", flush=True)
        miss_c = [k for k in range(1, nst + 1) if ("cube", k) not in got]
        if miss_c:
            try:
                prompts = [f"Where is the yellow cube with the digit {k} printed on it? Answer with its center point as [x, y] normalized to 0-1000." for k in range(1, 5)]
                resp = self._query_server({"opsd_attn_batch": [{"image": img, "prompts": prompts, "src": "last"}], "max_new": 6})
                maps = [np.asarray(m_) for m_ in resp["maps"][0]]; gh, gw = resp["grid"]
                mm = np.mean(maps[:4], axis=0)
                for k in miss_c:
                    M = (maps[k - 1] - mm).reshape(gh, gw); iy, ix = np.unravel_index(int(np.argmax(M)), M.shape)
                    got[("cube", k)] = ((ix + 0.5) / gw * W, (iy + 0.5) / gh * H); fb[("cube", k)] = "attention"
            except Exception as ex_:                                          # noqa: BLE001
                print(f"[txtsel] attention 대체 실패: {ex_}", flush=True)
        stg = []; cubes = []
        for k in range(1, 5):
            c = got.get(("cube", k))
            X = self._rz_lift(e, c[0], c[1], 0.042, H, W) if c is not None else None
            if X is not None:
                cubes.append((float(X[0]), float(X[1])))
            if k <= nst:
                c2 = got.get(("spot", k))
                S_ = self._rz_lift(e, c2[0], c2[1], 0.005, H, W) if c2 is not None else None
                if S_ is None:
                    print(f"[txtsel] env {e} 자리{k} 없음 → 선택 보류(다음 호출에 다시)", flush=True)
                    return None
                if X is None:
                    return None
                stg.append({"block": (float(X[0]), float(X[1]), 0.03), "spot": (float(S_[0]), float(S_[1]), 0.005), "size": 0.05})
        sel = dict(stg[0]); sel["stages"] = stg
        sel.update({"ncube": len(cubes), "nspot": nst, "attn": {"assign": {}}, "cubes": cubes})
        st = getattr(self, "_txt_stat", None)
        if st is None:
            st = {"env": 0, "try": {}, "fb": {}}; self._txt_stat = st
        st["env"] += 1
        for it in items:
            kk = f"{it[0]}{it[1]}"
            st["try"][f"{kk}:{tries.get(it, '실패')}"] = st["try"].get(f"{kk}:{tries.get(it, '실패')}", 0) + 1
        for it, why in fb.items():
            st["fb"][f"{it[0]}{it[1]}:{why}"] = st["fb"].get(f"{it[0]}{it[1]}:{why}", 0) + 1
        print(f"[txtsel] env {e} 큐브 {[None if got.get(('cube', k)) is None else tuple(int(v) for v in got[('cube', k)]) for k in range(1, 5)]} "
              f"자리 {[None if got.get(('spot', k)) is None else tuple(int(v) for v in got[('spot', k)]) for k in range(1, nst + 1)]} 대체 {fb} · 누적 {st}", flush=True)
        if os.environ.get("OPSD_VIEW_DIR", ""):
            import json as _jt
            with open(os.path.join(os.environ["OPSD_VIEW_DIR"], "txtsel.jsonl"), "a") as _tf:
                _tf.write(_jt.dumps({"env": e, "step": int(getattr(self, "_rz_step", -1) or -1),
                                     "px": {f"{w}{k}": got.get((w, k)) for w, k in items}, "tries": {f"{w}{k}": tries.get((w, k)) for w, k in items},
                                     "fb": {f"{w}{k}": v for (w, k), v in fb.items()}, "stages": stg, "cubes": cubes,
                                     "text": {f"{w}{k}": texts.get((w, k)) for w, k in items}}, ensure_ascii=False) + "\n")
        return sel

    def _bench_colors(self, e, img):
        """색 블록 찾기: SAM 모양 후보 × 색 질문 attention(색들 평균 빼기) → 색마다 후보 하나(유일 배정). 반환 {색: (u, v)}."""
        img = np.asarray(img).astype(np.uint8); H, W = img.shape[:2]
        cols = [c for c in os.environ.get("OPSD_BENCH_COLORS", "red,blue,green,yellow").split(",") if c]
        cand = [np.asarray(m_).astype(bool) for m_ in self._query_server({"opsd_sam_auto": [{"image": img}]})["masks"][0]]
        if not cand:
            return {}
        resp = self._query_server({"opsd_attn_batch": [{"image": img, "prompts": [f"Where is the {c} block? Answer with its center point as [x, y] normalized to 0-1000." for c in cols], "src": "last"}], "max_new": 6})
        maps = [np.asarray(m_) for m_ in resp["maps"][0]]; gh, gw = resp["grid"]
        mm = np.mean(maps, axis=0)
        from PIL import Image as _PIb
        def _up(V):
            V = np.clip(np.asarray(V, np.float32).reshape(gh, gw), 0, None)
            if V.max() <= 0: return np.zeros((H, W), np.float32)
            return np.asarray(_PIb.fromarray((V / V.max() * 255).astype(np.uint8)).resize((W, H), _PIb.BILINEAR)).astype(np.float32) / 255
        S = np.array([[float(_up(maps[k] - mm)[m_].mean()) for m_ in cand] for k in range(len(cols))])
        out = {}; usedc = set(); usedi = set()
        for _ in range(min(len(cols), len(cand))):
            best = None
            for k in range(len(cols)):
                for i in range(len(cand)):
                    if k in usedc or i in usedi: continue
                    if best is None or S[k, i] > S[best[0], best[1]]: best = (k, i)
            if best is None: break
            usedc.add(best[0]); usedi.add(best[1])
            ys, xs = np.nonzero(cand[best[1]]); out[cols[best[0]]] = (float(xs.mean()), float(ys.mean()))
        return out

    def _bench_digit_boxes(self, img, objs, n=None):
        """16:55 · 자리판: 물체 이름 num{d}a 마다 "숫자 d 블록" 상자를 n 표씩 한 번의 배치로 받아 25px 로 묶고 최다 묶음 중심. 반환 {이름: (u, v)}."""
        img = np.asarray(img).astype(np.uint8); H, W = img.shape[:2]
        # p14 (2026-11-13) · OPSD_DIGIT_LOC=attn: 상자 투표 대신 SAM 후보 × 헤드 선택 attention(_bench_digit_attn) 을 주 위치기로 쓴다(기본 끔).
        if os.environ.get("OPSD_DIGIT_LOC", "") == "attn":
            _out = self._bench_digit_attn(img, list(objs))
            _dbg = getattr(self, "_digit_dbg", None)
            if _dbg is None: _dbg = []; self._digit_dbg = _dbg
            _dbg.append({"o": "attn_primary", "parsed": len(_out), "top": 0, "tail": [",".join(o for o in objs if o not in _out)]})
            return _out
        # 20:50 · 리즈너 답이 결정적이라(같은 질문 = 같은 답) 6표는 시간만 든다 → 기본 2표(OPSD_DIGIT_VOTES). 계획 시간 약 1/3.
        n = int(n or "2")
        reqs = []; who = []
        for o in objs:
            d = "".join(ch for ch in o if ch.isdigit())
            for _ in range(n):
                reqs.append({"prompt": f"Find the yellow block with the number {d} printed on it. Reply with only its bounding box as [x1, y1, x2, y2] normalized to 0-1000.", "image": img}); who.append(o)
        try:
            tx = [str(x_) for x_ in self._query_server({"opsd_reason_batch": reqs, "max_new": int(os.environ.get("OPSD_TXT_TOK", "700"))})["texts"]]
        except Exception as ex_:                                              # noqa: BLE001
            print(f"[bench] 숫자 상자 질의 실패: {ex_}", flush=True); return {}
        out = {}
        for o in objs:
            cl = []
            for t_, w_ in zip(tx, who):
                if w_ != o: continue
                c_ = self._nc_parse(t_.split("</think>")[-1] if "</think>" in t_ else t_, W, H)
                if c_ is None: continue
                for k_ in cl:
                    if ((c_[0] - k_[0] / k_[2]) ** 2 + (c_[1] - k_[1] / k_[2]) ** 2) ** 0.5 < 25:
                        k_[0] += c_[0]; k_[1] += c_[1]; k_[2] += 1; break
                else:
                    cl.append([c_[0], c_[1], 1])
            if cl:
                k_ = max(cl, key=lambda q: q[2])
                if k_[2] >= 2: out[o] = (k_[0] / k_[2], k_[1] / k_[2])
            # 17:25 진단: 숫자마다 (해석된 답 수, 최다 묶음 표, 마지막 답 꼬리)
            _dbg = getattr(self, "_digit_dbg", None)
            if _dbg is None: _dbg = []; self._digit_dbg = _dbg
            _tails = [t_[-50:].replace("\n", " ") for t_, w_ in zip(tx, who) if w_ == o]
            _dbg.append({"o": o, "parsed": sum(1 for t_, w_ in zip(tx, who) if w_ == o and self._nc_parse(t_.split("</think>")[-1] if "</think>" in t_ else t_, W, H) is not None),
                         "top": (max(q[2] for q in cl) if cl else 0), "tail": _tails[:1]})
        # 19:05 · 상자 질문 실패는 결정적이다(같은 질문 6번 = 같은 깨진 답). 같은 표를 늘리는 대신 **다른 문장**으로 다시 묻는다.
        #   주의 보충(17:55)은 쓰인 자리마다 10–54cm 어긋나 B2 v2 계획 오류 7건 전부의 원인이었다 → 기본 끔.
        _alts = ["Locate the cube labeled {d}. Output only its bounding box [x1, y1, x2, y2] in 0-1000 coordinates.",
                 "Which block shows the digit {d}? Answer with only a bounding box [x1, y1, x2, y2] normalized to 0-1000.",
                 "Draw a bounding box around the block with {d} on its face. Reply only with [x1, y1, x2, y2] normalized to 0-1000."]
        for _alt in _alts:
            miss = [o for o in objs if o not in out]
            if not miss: break
            reqs2 = []; who2 = []
            for o in miss:
                d = "".join(ch for ch in o if ch.isdigit())
                for _ in range(3):
                    reqs2.append({"prompt": _alt.format(d=d), "image": img}); who2.append(o)
            try:
                tx2 = [str(x_) for x_ in self._query_server({"opsd_reason_batch": reqs2, "max_new": int(os.environ.get("OPSD_TXT_TOK", "700"))})["texts"]]
            except Exception:                                              # noqa: BLE001
                break
            for o in miss:
                cl2 = []
                for t_, w_ in zip(tx2, who2):
                    if w_ != o: continue
                    c_ = self._nc_parse(t_.split("</think>")[-1] if "</think>" in t_ else t_, W, H)
                    if c_ is None: continue
                    for k_ in cl2:
                        if ((c_[0] - k_[0] / k_[2]) ** 2 + (c_[1] - k_[1] / k_[2]) ** 2) ** 0.5 < 25:
                            k_[0] += c_[0]; k_[1] += c_[1]; k_[2] += 1; break
                    else:
                        cl2.append([c_[0], c_[1], 1])
                if cl2:
                    k_ = max(cl2, key=lambda q: q[2])
                    # 이미 찾은 다른 숫자 자리와 겹치면(25px) 버린다 — 같은 블록을 두 숫자로 잡는 오류 방지
                    cand_ = (k_[0] / k_[2], k_[1] / k_[2])
                    if k_[2] >= 2 and all(((cand_[0] - v[0]) ** 2 + (cand_[1] - v[1]) ** 2) ** 0.5 > 25 for v in out.values()):
                        out[o] = cand_
            _dbg = getattr(self, "_digit_dbg", None)
            if _dbg is not None: _dbg.append({"o": "retry", "parsed": len([o for o in miss if o in out]), "top": 0, "tail": [",".join(miss)]})
        miss = [o for o in objs if o not in out]
        return out

    def _bench_digit_attn(self, img, objs, taken=()):
        """17:55 · 상자 질문이 형식을 깨면(6표가 똑같이 "_1, _2" 같은 답) 표가 무의미하다(답이 결정적). 그때 B0 처럼
        SAM 후보 × "숫자 d 블록은 어디" 주의(숫자들 평균 빼기) → 유일 배정. taken = 이미 찾은 화소(40px 안 후보 제외)."""
        img = np.asarray(img).astype(np.uint8); H, W = img.shape[:2]
        try:
            cand = [np.asarray(m_).astype(bool) for m_ in self._query_server({"opsd_sam_auto": [{"image": img}]})["masks"][0]]
        except Exception:                                                  # noqa: BLE001
            return {}
        cc = [(float(np.nonzero(m_)[1].mean()), float(np.nonzero(m_)[0].mean())) for m_ in cand]
        keep = [i for i, c_ in enumerate(cc) if all(((c_[0] - t_[0]) ** 2 + (c_[1] - t_[1]) ** 2) ** 0.5 > 40 for t_ in taken)]
        if not keep or not objs:
            return {}
        digs = ["".join(ch for ch in o if ch.isdigit()) for o in objs]
        # p14 (2026-11-13): OPSD_DIGIT_ATTN_CONTRAST=diff → 숫자 1..4(+물은 숫자) 모두 묻고 M_d = A_d − 다른 숫자 평균.
        #   OPSD_DIGIT_ATTN_SRC=word|last|dec (기본 = 서버 기본 dec). word 는 질문 속 숫자 토큰의 query(서버 OPSD_ATTN_HEADS 필요).
        _ct = os.environ.get("OPSD_DIGIT_ATTN_CONTRAST", "")
        _src = os.environ.get("OPSD_DIGIT_ATTN_SRC", "")
        qd = list(digs)
        if _ct == "diff":
            qd = list(dict.fromkeys(digs + [str(k) for k in range(1, 5)]))
        _rq = {"image": img, "prompts": [f"Where is the yellow block with the number {d} on it?" for d in qd]}
        if _src:
            _rq["src"] = _src
        if _src == "word":
            _rq["words"] = list(qd)
        _rq["heads"] = '15:4,21:0,27:11,11:5'
        try:
            resp = self._query_server({"opsd_attn_batch": [_rq]})
        except Exception:                                                  # noqa: BLE001
            return {}
        maps_all = [np.asarray(m_) for m_ in resp["maps"][0]]; gh, gw = resp["grid"]
        if _ct == "diff":
            maps = [maps_all[qd.index(d)] - np.mean([maps_all[j] for j, dj in enumerate(qd) if dj != d], axis=0) for d in digs]
            mm = 0.0
        else:
            maps = maps_all[:len(digs)]; mm = np.mean(maps, axis=0)
        from PIL import Image as _PId
        def _up(V):
            V = np.clip(np.asarray(V, np.float32).reshape(gh, gw), 0, None)
            if V.max() <= 0: return np.zeros((H, W), np.float32)
            return np.asarray(_PId.fromarray((V / V.max() * 255).astype(np.uint8)).resize((W, H), _PId.BILINEAR)).astype(np.float32) / 255
        S = np.array([[float(_up(maps[k] - mm)[cand[i]].mean()) for i in keep] for k in range(len(objs))])
        out = {}; uk = set(); ui = set()
        for _ in range(min(len(objs), len(keep))):
            best = None
            for k in range(len(objs)):
                for j in range(len(keep)):
                    if k in uk or j in ui: continue
                    if best is None or S[k, j] > S[best[0], best[1]]: best = (k, j)
            if best is None: break
            uk.add(best[0]); ui.add(best[1]); out[objs[best[0]]] = cc[keep[best[1]]]
        return out

    def _bench_vote_box(self, img, prompt, n=None):
        """같은 질문 n번 → 답의 상자 중심을 25px 로 묶어 가장 표 많은 묶음 중심. (중심, 표, n)  (20:50 기본 n = OPSD_DIGIT_VOTES, 2)"""
        n = int(n or "2")
        import re as _rb
        img = np.asarray(img).astype(np.uint8); H, W = img.shape[:2]
        try:
            tx = [str(x_) for x_ in self._query_server({"opsd_reason_batch": [{"prompt": prompt, "image": img}] * n, "max_new": int(os.environ.get("OPSD_TXT_TOK", "700"))})["texts"]]
        except Exception as ex_:                                              # noqa: BLE001
            print(f"[bench] 질의 실패: {ex_}", flush=True); return None, 0, n
        cl = []
        for t_ in tx:
            c_ = self._nc_parse(t_.split("</think>")[-1] if "</think>" in t_ else t_, W, H)
            if c_ is None: continue
            for k_ in cl:
                if ((c_[0] - k_[0] / k_[2]) ** 2 + (c_[1] - k_[1] / k_[2]) ** 2) ** 0.5 < 25:
                    k_[0] += c_[0]; k_[1] += c_[1]; k_[2] += 1; break
            else:
                cl.append([c_[0], c_[1], 1])
        if not cl:
            return None, 0, n
        k_ = max(cl, key=lambda q: q[2])
        return (k_[0] / k_[2], k_[1] / k_[2]), k_[2], n

    def _bench_select(self, e, img):
        """OPSD_BENCH 첫 선택: 리즈너로 (옮길 블록, 목표) 계획을 만든다. 반환은 _hyb_select_txt 와 같은 sel 형식."""
        import re as _rb, collections as _cb
        mode = os.environ.get("OPSD_BENCH", "")
        img = np.asarray(img).astype(np.uint8); H, W = img.shape[:2]
        _cp = os.environ.get("OPSD_BENCH_SELCACHE", "")
        if _cp and os.path.exists(_cp):                                   # 같은 씨앗 재실행: 이전 첫 계획 재사용
            import json as _jc2
            for _l in open(_cp):
                _r = _jc2.loads(_l)
                if int(_r.get("env", -1)) == int(e) and _r.get("stages"):
                    _stg = [{"block": tuple(x_["block"]), "spot": tuple(x_["spot"]), "size": x_.get("size", 0.05), "color": x_.get("color"), **({"spot_color": x_["spot_color"]} if x_.get("spot_color") else {})} for x_ in _r["stages"]]   # 11-13 21:25 — 색 자리판 계획 캐시: 자리 색도 복원(없으면 지시문이 "red" 로 떨어진다)
                    _sel = dict(_stg[0]); _sel["stages"] = _stg
                    _sel.update({"ncube": 0, "nspot": len(_stg), "attn": {"assign": {}}, "cubes": [tuple(c_[:2]) for c_ in (_r.get("cur") or {}).values()] or [tuple(x_["block"][:2]) for x_ in _stg]})
                    if os.environ.get("OPSD_VIEW_DIR", ""):
                        with open(os.path.join(os.environ["OPSD_VIEW_DIR"], "bench_sel.jsonl"), "a") as _bf:
                            _bf.write(_l if _l.endswith("\n") else _l + "\n")
                    print(f"[bench] env {e} 계획 캐시 사용", flush=True)
                    return _sel
        log = {"env": e, "mode": mode}
        stg = []; cubes = []
        if mode in ("b1", "b2"):
            ref = (getattr(self, "_bench_ref", None) or {}).get(e)
            if ref is None:
                print(f"[bench] env {e} 참고 사진 없음", flush=True); return None
            if os.environ.get("OPSD_BENCH_SPOTS", "") == "1":
                # 16:55 · 자리판: 색 대신 숫자. 지금·참고 사진에서 숫자마다 상자 6표(한 번에 묶어 질의) → 이름은 물체 이름(num{d}a)
                _objs = [o for o in os.environ.get("OPSD_BENCH_OBJS", "").split(",") if o]
                self._digit_dbg = []
                cur = self._bench_digit_boxes(img, _objs); _dc = list(self._digit_dbg); self._digit_dbg = []
                rc = self._bench_digit_boxes(ref, _objs); log.update(cur_dbg=_dc, ref_dbg=list(self._digit_dbg))
            else:
                cur = self._bench_colors(e, img); rc = self._bench_colors(e, ref)
            cw = {c: self._rz_lift(e, u, v, 0.042, H, W) for c, (u, v) in cur.items()}
            rw = {c: self._rz_lift(e, u, v, 0.042, H, W) for c, (u, v) in rc.items()}
            both = [c for c in cw if c in rw and cw[c] is not None and rw[c] is not None]
            cubes = [(float(cw[c][0]), float(cw[c][1])) for c in cw if cw[c] is not None]
            d = {c: float(((cw[c][0] - rw[c][0]) ** 2 + (cw[c][1] - rw[c][1]) ** 2) ** 0.5) for c in both}
            if mode == "b1":
                move = list(both)
            else:
                move = [c for c in both if d[c] > 0.06] or ([max(d, key=d.get)] if d else [])
            move.sort(key=lambda c: -float(rw[c][0]))                      # 로봇에서 먼 목표부터
            _scol = {}
            for c in move:
                _cn = ("number " + "".join(ch for ch in c if ch.isdigit())) if c.startswith("num") else c
                stg.append({"block": (float(cw[c][0]), float(cw[c][1]), 0.03), "spot": (float(rw[c][0]), float(rw[c][1]), 0.003), "size": 0.05, "color": _cn, "spot_color": _scol.get(c)})
            log.update(cur={c: [round(float(v), 3) for v in cw[c][:2]] for c in cw if cw[c] is not None},
                       ref={c: [round(float(v), 3) for v in rw[c][:2]] for c in rw if rw[c] is not None},
                       disp={c: round(v, 3) for c, v in d.items()}, plan=move)
        elif mode == "b4":
            # 2026-11-14 13:28 · B4 관계 놓기: 지시문(OPSD_B4_INSTR, 바닐라가 받는 문장 그대로)에서 (블록 숫자, 표지 색) 쌍을 읽고,
            #   블록 = attention 숫자 위치기(_bench_digit_boxes, OPSD_DIGIT_LOC=attn), 표지 = 리즈너 상자 투표 "the {색} cube",
            #   목적지 = 표지 월드 xy + (OPSD_B4_DX 0.11, 0) — 표지 옆(로봇에서 먼 쪽) 자리. GT 없음. 빨간 자리는 red8 이 이 점에 붙인다.
            import re as _r4
            _pairs = _r4.findall(r"block (\d) on the spot next to the (\w+) cube", os.environ.get("OPSD_B4_INSTR", "").lower())
            _objs = [f"num{d_}a" for d_, _ in _pairs]
            self._digit_dbg = []
            cur = self._bench_digit_boxes(img, _objs) if _objs else {}
            _lm = {}
            for d_, c_ in _pairs:
                o_ = f"num{d_}a"
                if o_ not in cur:
                    print(f"[bench] env {e} b4 블록 {d_} 못 찾음", flush=True); break
                if c_ not in _lm:
                    _lm[c_] = self._bench_vote_box(img, f"Find the {c_} cube. Reply with only its bounding box as [x1, y1, x2, y2] normalized to 0-1000.")
                lc, nv, _ = _lm[c_]
                if lc is None:
                    print(f"[bench] env {e} b4 {c_} 표지 못 찾음", flush=True); break
                lw = self._rz_lift(e, lc[0], lc[1], 0.045, H, W); bw = self._rz_lift(e, cur[o_][0], cur[o_][1], 0.042, H, W)
                if lw is None or bw is None:
                    break
                stg.append({"block": (float(bw[0]), float(bw[1]), 0.03), "spot": (float(lw[0]) + 0.11, float(lw[1]), 0.003), "size": 0.05, "color": f"number {d_}"})
                cubes.append((float(bw[0]), float(bw[1])))
                log.setdefault("lm", {})[c_] = [round(float(lw[0]), 3), round(float(lw[1]), 3), nv]
            log.update(pairs=_pairs, cur={k_: [round(float(v_), 1) for v_ in cur[k_][:2]] for k_ in cur}, plan=_objs[:len(stg)])
            if len(stg) < len(_pairs):
                stg = []                                                  # 한 단계라도 못 정하면 계획 없음(공 없이)
        elif mode == "b3":
            try:
                tx = [str(x_) for x_ in self._query_server({"opsd_reason_batch": [{"prompt": 'The four gray squares in a row hold blocks that follow a repeating color pattern, and one square is empty. Which color block belongs in the empty square? Answer with one word: red, white, green, or yellow.', "image": img}] * 6, "max_new": int(os.environ.get("OPSD_TXT_TOK", "700"))})["texts"]]
            except Exception as ex_:                                          # noqa: BLE001
                print(f"[bench] 색 질의 실패: {ex_}", flush=True); tx = []
            votes = _cb.Counter()
            for t_ in tx:
                tail = (t_.split("</think>")[-1] if "</think>" in t_ else t_).lower()
                m_ = _rb.findall(r"\b(red|white|green|yellow|blue)\b", tail)
                if m_: votes[m_[-1]] += 1
            if not votes:
                print(f"[bench] env {e} 색 답 없음", flush=True); return None
            ans = votes.most_common(1)[0][0]
            hole, nh, _ = self._bench_vote_box(img, "Find the empty gray square with no block on it. Reply with only its bounding box as [x1, y1, x2, y2] normalized to 0-1000.")
            if hole is not None:
                # 2026-11-12 00:30 · 판단을 '지각 + 규칙'으로 나눈다. 리즈너는 네 칸의 색만 읽고(6표), 반복 규칙(A·B·A·B → 빈칸 = 두 칸 건너 색)은 코드가 적용한다.
                #   직접 물었을 때 정답 색 25%(b3n123 4/16) — 색은 맞게 읽는데 규칙 적용에서 틀린다.
                # 01:40 · 전체 화면으로 물으면 후보 블록(초록·노랑)을 읽었다 → 빈칸 투표 위치의 가로 띠(±OPSD_B3_STRIP px)만 잘라 묻는다
                _hv = int(hole[1]); 
                _strip = np.ascontiguousarray(img[max(0, _hv - 70): min(H, _hv + 70)])
                try:
                    tq = [str(x_) for x_ in self._query_server({"opsd_reason_batch": [{"prompt": 'This picture shows a row of four gray squares. Name the color of the block on each square from left to right. Write empty for the square that has no block. Reply with only four words separated by commas.', "image": _strip}] * 6, "max_new": int(os.environ.get("OPSD_TXT_TOK", "700"))})["texts"]]
                except Exception:                                              # noqa: BLE001
                    tq = []
                sv = _cb.Counter()
                for t_ in tq:
                    tail = (t_.split("</think>")[-1] if "</think>" in t_ else t_).lower()
                    w_ = _rb.findall(r"\b(red|white|green|yellow|blue|empty)\b", tail)[-4:]
                    if len(w_) == 4 and w_.count("empty") == 1:
                        h_ = w_.index("empty"); a_ = w_[(h_ + 2) % 4]
                        if a_ != "empty": sv[a_] += 1
                # 01:10 · 첫 판은 예시 문장("red, white, empty, white")을 그대로 베껴 전 env 'red' 였다 → 예시 삭제, 원문 4개 기록
                log.update(seq_raw=[(t_.split("</think>")[-1] if "</think>" in t_ else t_)[-80:] for t_ in tq[:4]])
                if sv:
                    log.update(seq_votes=dict(sv), direct_answer=ans)
                    ans = sv.most_common(1)[0][0]
            blk, nb, _ = (None, 0, 0)
            if hole is not None:
                # 그 색 블록 상자를 전부 받아(6번) 묶은 뒤, 빈칸에서 가장 먼 묶음(2표 이상) = 줄 밖 후보
                import re as _rq
                try:
                    _tx = [str(x_) for x_ in self._query_server({"opsd_reason_batch": [{"prompt": f"List every {ans} block on the table. Reply with only their bounding boxes as a list [[x1, y1, x2, y2], ...] normalized to 0-1000.", "image": img}] * 6,
                                                                 "max_new": int(os.environ.get("OPSD_TXT_TOK", "700"))})["texts"]]
                except Exception:                                              # noqa: BLE001
                    _tx = []
                _cl = []
                for t_ in _tx:
                    tail = t_.split("</think>")[-1] if "</think>" in t_ else t_
                    for m_ in _rq.findall(r"[\[\(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\]\)]", tail):
                        x1, y1, x2, y2 = (int(v) for v in m_)
                        if not (x2 > x1 and y2 > y1 and max(x1, y1, x2, y2) <= 1000): continue
                        c_ = ((x1 + x2) / 2000.0 * W, (y1 + y2) / 2000.0 * H)
                        for k_ in _cl:
                            if ((c_[0] - k_[0] / k_[2]) ** 2 + (c_[1] - k_[1] / k_[2]) ** 2) ** 0.5 < 25:
                                k_[0] += c_[0]; k_[1] += c_[1]; k_[2] += 1; break
                        else:
                            _cl.append([c_[0], c_[1], 1])
                _cl = [(k_[0] / k_[2], k_[1] / k_[2], k_[2]) for k_ in _cl if k_[2] >= 2]
                if _cl:
                    # 10:10 정정: "빈칸에서 가장 먼 것" 은 줄 끝의 같은 색 블록을 골랐다(통합 128판 중 49% 가 패턴 줄 블록).
                    #   줄은 빈칸과 같은 월드 x 에 있으므로, 월드 x 가 빈칸에서 가장 멀리 벗어난 묶음 = 줄 밖 후보로 고른다.
                    _hw = self._rz_lift(e, hole[0], hole[1], 0.003, H, W)
                    def _off(k_):
                        _w = self._rz_lift(e, k_[0], k_[1], 0.042, H, W)
                        if _w is None or _hw is None:
                            return (k_[0] - hole[0]) ** 2 + (k_[1] - hole[1]) ** 2
                        return abs(float(_w[0]) - float(_hw[0]))
                    _f = max(_cl, key=_off)
                    blk, nb = (_f[0], _f[1]), _f[2]
            if blk is None:
                blk, nb, _ = self._bench_vote_box(img, f"Find the {ans} block that is not on a gray square. Reply with only its bounding box as [x1, y1, x2, y2] normalized to 0-1000.")
            if hole is None or blk is None:
                print(f"[bench] env {e} 빈칸/블록 답 없음 hole={hole} blk={blk}", flush=True); return None
            # 블록 중심은 가까운 SAM 후보의 중심으로 다듬는다(40px 안)
            try:
                cand = [np.asarray(m_).astype(bool) for m_ in self._query_server({"opsd_sam_auto": [{"image": img}]})["masks"][0]]
                cc = [(float(np.nonzero(m_)[1].mean()), float(np.nonzero(m_)[0].mean())) for m_ in cand]
                if cc:
                    j = min(range(len(cc)), key=lambda i: (cc[i][0] - blk[0]) ** 2 + (cc[i][1] - blk[1]) ** 2)
                    if ((cc[j][0] - blk[0]) ** 2 + (cc[j][1] - blk[1]) ** 2) ** 0.5 <= 40: blk = cc[j]
            except Exception:                                                  # noqa: BLE001
                pass
            bw = self._rz_lift(e, blk[0], blk[1], 0.042, H, W); hw_ = self._rz_lift(e, hole[0], hole[1], 0.003, H, W)
            if bw is None or hw_ is None:
                return None
            stg.append({"block": (float(bw[0]), float(bw[1]), 0.03), "spot": (float(hw_[0]), float(hw_[1]), 0.003), "size": 0.05, "color": ans})
            cubes = [(float(bw[0]), float(bw[1]))]
            log.update(votes=dict(votes), answer=ans, hole=[round(float(v), 3) for v in hw_[:2]], hole_votes=nh,
                       block=[round(float(v), 3) for v in bw[:2]], block_votes=nb)
        if not stg:
            print(f"[bench] env {e} 계획 없음 {log}", flush=True); return None
        sel = dict(stg[0]); sel["stages"] = stg
        sel.update({"ncube": len(cubes), "nspot": len(stg), "attn": {"assign": {}}, "cubes": cubes})
        print(f"[bench] env {e} 계획 {log}", flush=True)
        if os.environ.get("OPSD_VIEW_DIR", ""):
            import json as _jb
            with open(os.path.join(os.environ["OPSD_VIEW_DIR"], "bench_sel.jsonl"), "a") as _bf:
                _bf.write(_jb.dumps({**log, "stages": stg}, default=str) + "\n")
        return sel

    # ── RoboLab 4과제(OPSD_RL4=rubiks|bananas|food|tools, 2026-11-14 00:30 khy5630) ──────────────────────
    #   리즈너가 화면 상자로 대상 인스턴스(같은 물체가 여럿이라 위치로)와 목적지(탑 위 / 통 / 탁자)를 낸다. 좌우 통은 기하(월드 y)로 가른다.
    #   단계 진행은 플래너(robolab/eval/rl4.py)가 _stage_of 로 준다. 계획은 첫 선택 때 한 번(OPSD_ATTN_NORESEL).
    _RL4_Z = {"rubiks cube": 0.034, "banana": 0.075, "yellow mustard bottle": 0.09, "blue coffee can": 0.07,
              "red hammer": 0.02, "black hammer": 0.035, "cordless drill": 0.04, "spring clamp": 0.02}
    _RL4_SIZE = {"rubiks cube": 0.07, "banana": 0.2, "yellow mustard bottle": 0.2, "blue coffee can": 0.15,
                 "red hammer": 0.35, "black hammer": 0.35, "cordless drill": 0.25, "spring clamp": 0.2}
    # 정적 장면 배치(usda): 통은 섭동하지 않는다. 손목 화면에 통이 안 보여 리즈너가 못 찾을 때만 쓴다(로그 bin_src=layout).
    _RL4_BINS = {"food": {"right": (0.652, -0.399), "left": (0.715, 0.375)}, "tools": {"right": (0.604, -0.313), "left": (0.613, 0.381)}}

    def _rl4_proj(self, cam, e, X, H, W):
        """고정 카메라(cam dict: pos/quat/K/hw)로 월드점 → 화소 (u, v)."""
        K = cam["K"][e]; sx, sy = W / float(cam["hw"][1]), H / float(cam["hw"][0])
        p = cam["pos"][e].astype(np.float64); R = self._rz_R(cam["quat"][e])
        xc = R.T @ (np.asarray(X, np.float64) - p)
        if xc[2] < 0.05:
            return None
        return K[0, 0] * sx * xc[0] / xc[2] + K[0, 2] * sx, K[1, 1] * sy * xc[1] / xc[2] + K[1, 2] * sy

    # ── 11-14 16:50 · RL4 과제 상태 + 리즈너 지시문 고르기(OPSD_RL4_STATE=1) ─────────────────────────────────────
    #   env 마다 상태(단계·대상·목적지·쥠·대상/목적지 손목 보임·마지막 사건)를 청크마다 기록하고, 상태가 바뀔 때만(계획 직후 시작·쥠·떨어뜨림·
    #   단계 끝·대상 놓침·K 청크 진전 없음) 리즈너에게 상태 요약 + 지금 정책 합성 이미지(손목 + 양 어깨)를 주고 고정 메뉴에서 문장 하나(번호)를 고르게 한다.
    #   그 문장을 다음 상태 변화까지 정책 지시문으로 쓴다. 공·쥔 뒤 빨강 칠(redfill.py)은 그대로, 시뮬은 안 바꿈, 래치 플래그 없음.
    _RL4_MENU = ["Pick up the {obj}", "Put the {obj} in the red bin", "Move the {obj} to the {dir}", "Lower the {obj} into the red bin", "Pick up the {obj} again"]

    def _hyb_other_cubes(self, rec):
        """워밍업 때 검출한 큐브 중 '지금 단계의 목표'를 뺀 나머지 위치(목표 = 단계 목표 월드에 가장 가까운 큐브)."""
        cubes = rec.get("cubes") or []
        if not cubes:
            return []
        try:
            _cs = int(rec.get("cur_stage") or 0)
            tw = rec["stages"][_cs]["block"] if rec.get("stages") else rec.get("block")
        except Exception:                                                   # noqa: BLE001
            tw = rec.get("block")
        if tw is None:
            return list(cubes)
        ti = min(range(len(cubes)), key=lambda i: (cubes[i][0] - tw[0]) ** 2 + (cubes[i][1] - tw[1]) ** 2)
        return [c for i, c in enumerate(cubes) if i != ti]

    def _attn_track_pick(self, e, img, rec, H, W):
        """11-15 17:10 · 결합 주의 추적기: 계획 단계의 숫자 d 에 대해 SAM 큐브 후보마다 'Where is the yellow block with the number d on it?' 단어 주의
        (OPSD_DIGIT_ATTN_HEADS, 다른 숫자 평균 빼기)의 후보 평균 → 최대 후보 (cx, cy, 넓이px). 숫자 없는 단계·후보 없음이면 None."""
        import re as _ra
        cs = int(rec.get("cur_stage") or 0); stg = [x_ for x_ in rec["stages"]] 
        _cur = stg[min(cs, len(stg) - 1)] or {}
        desc = str(_cur.get("color") or "").strip().lower() or f"number {cs + 1}"   # B0: 계획기가 단계 k = 숫자 k+1
        # 11-15 17:25 일반화: 목표 말이 숫자/색/물체 무엇이든 '목표 단어 주의 − 같은 종류 다른 값들의 평균 주의'
        _COL = ["red", "blue", "green", "yellow", "orange", "purple", "white", "black", "pink", "brown", "cyan", "gray"]
        dm = _ra.findall(r"\d", desc)
        if dm:
            tgt = dm[0]; others = [str(j) for j in range(1, 5) if str(j) != tgt]
            tmpl = "Where is the yellow block with the number {x} on it?"; word_of = lambda x: x
        elif desc.split()[0] in _COL and (len(desc.split()) == 1 or desc.split()[1] in ("block", "cube", "spot")):
            tgt = desc.split()[0]
            pool = [c for c in os.environ.get("OPSD_BENCH_COLORS", "").split(",") if c] + [str(x_.get("color") or "").split()[0] for x_ in stg if x_ and x_.get("color")]
            others = [c for c in dict.fromkeys(pool + _COL[:4]) if c and c != tgt][:4]
            tmpl = "Where is the {x} block?"; word_of = lambda x: x
        else:
            # 19:00 RoboLab 구문("yellow mustard bottle", "red hammer", "banana from the grey bin"): 구문 전체로 묻고, 다른 목표들과 구별되는 단어의 주의를 읽는다
            _cut = lambda p: _ra.split(r"\s(?:from|in|on|into)\s", p)[0].strip()
            tgt = _cut(desc)
            pool = [_cut(str(x_.get("color") or "").strip().lower()) for x_ in stg if x_] + [v for v in [''] if v]
            others = [p for p in dict.fromkeys(pool) if p and p != tgt][:4]
            if not others:
                return None                                                    # 똑같은 물체만(루빅스·바나나) → 뺄 것이 없으니 기존 추적기
            _ow = set(w_ for p in others for w_ in p.split())
            _dw = next((w_ for w_ in tgt.split() if w_ not in _ow), tgt.split()[-1])
            tmpl = "Where is the {x}?"
            word_of = lambda x, _t=tgt, _d=_dw: (_d if x == _t else next((w_ for w_ in x.split() if w_ not in set(_t.split())), x.split()[-1]))
        dg = tgt; img = np.asarray(img).astype(np.uint8)
        cand = [np.asarray(m_).astype(bool) for m_ in self._query_server({"opsd_sam_auto": [{"image": img}]})["masks"][0]]
        amin, amax = 0.0006, float(os.environ.get("OPSD_NC_AMAX", "0.04"))
        C = []
        for m_ in cand:
            ar = m_.sum() / float(H * W)
            if not (amin <= ar <= amax): continue
            ys, xs = np.nonzero(m_); bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if m_.sum() / float(bw * bh) < 0.45 or not (0.25 <= bw / bh <= 4.0): continue
            if ys.max() >= H - 3 and float(img[m_].mean()) < 85: continue
            C.append(m_)
        if not C:
            return None
        qd = [dg] + others
        _rq = {"image": img, "prompts": [tmpl.format(x=x) for x in qd], "src": "word", "words": [word_of(x) for x in qd]}
        _rq["heads"] = '15:4,21:0,27:11,11:5'
        resp = self._query_server({"opsd_attn_batch": [_rq]})
        maps_all = [np.asarray(m_, np.float32) for m_ in resp["maps"][0]]; gh, gw = resp["grid"]
        from PIL import Image as _PIa
        V = np.asarray(np.clip(maps_all[0] - (np.mean(maps_all[1:], axis=0) if len(maps_all) > 1 else 0.0), 0, None), np.float32).reshape(gh, gw)
        lo, hi = float(V.min()), float(V.max())
        U = np.asarray(_PIa.fromarray(((V - lo) / max(hi - lo, 1e-9) * 255).astype(np.uint8)).resize((W, H), _PIa.BILINEAR)).astype(np.float32) / 255
        sc = [float(U[m_].mean()) for m_ in C]; bi = int(np.argmax(sc)); m_ = C[bi]; ys, xs = np.nonzero(m_)
        st_ = getattr(self, "_tattn_stat", None) or {"n": 0}; self._tattn_stat = st_; st_["n"] += 1
        if st_["n"] in (1, 20, 200, 2000):
            print(f"[track-attn] {st_['n']}회 · 목표 '{dg}' 대비 {others} · 질문 '{tmpl}' · 후보 {len(C)} · 최고 {sc[bi]:.3f}", flush=True)
        return float(xs.mean()), float(ys.mean()), float(m_.sum())

    def _nc_reacq(self, e, img, rec, H, W):
        """23:20 · 색 없이(SAM 자동 마스크) 큐브 후보를 모두 찾아, 기준 위치에서 OPSD_HYB_REACQ_M(0.15m) 안의 가장 가까운 것을 돌려준다.
        다른 단계 블록·이미 놓인 자리·sel 의 다른 큐브 6cm 안은 제외. 반환 (거리, cx, cy, 월드xy, 넓이px) 또는 None."""
        img = np.asarray(img).astype(np.uint8)
        try:
            cand = [np.asarray(m_).astype(bool) for m_ in self._query_server({"opsd_sam_auto": [{"image": img}]})["masks"][0]]
        except Exception:                                                  # noqa: BLE001
            return None
        ref = rec.get("ref_block") or rec.get("block")
        if ref is None or not cand:
            return None
        amin, amax = 0.0006, float(os.environ.get("OPSD_NC_AMAX", "0.04"))
        rm = float(os.environ.get("OPSD_HYB_REACQ_M", "0.15"))
        others = list(self._hyb_other_cubes(rec)); done = []
        if rec.get("stages"):
            cs = int(rec.get("cur_stage") or 0)
            done = [s_["spot"] for s_ in rec["stages"][:cs] if s_.get("spot") is not None]
            others += [s_["block"] for k_, s_ in enumerate(rec["stages"]) if k_ != cs and s_.get("block") is not None]
        best = None; pool = []
        for m_ in cand:
            ar = m_.sum() / float(H * W)
            if not (amin <= ar <= amax): continue
            ys, xs = np.nonzero(m_); bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if m_.sum() / float(bw * bh) < 0.45 or not (0.25 <= bw / bh <= 4.0): continue
            if ys.max() >= H - 3 and float(img[m_].mean()) < 85: continue          # 화면 아래 어두운 조각 = 손가락
            cx, cy = float(xs.mean()), float(ys.mean())
            Xw = self._rz_lift(e, cx, cy, 0.042, H, W)
            if Xw is None: continue
            if any(((Xw[0] - o_[0]) ** 2 + (Xw[1] - o_[1]) ** 2) ** 0.5 < 0.06 for o_ in others): continue
            if any(((Xw[0] - s_[0]) ** 2 + (Xw[1] - s_[1]) ** 2) ** 0.5 < 0.05 for s_ in done): continue
            d = ((Xw[0] - ref[0]) ** 2 + (Xw[1] - ref[1]) ** 2) ** 0.5
            if d <= rm:
                pool.append((d, cx, cy, (float(Xw[0]), float(Xw[1])), float(m_.sum())))
            if d <= rm and (best is None or d < best[0]):
                best = (d, cx, cy, (float(Xw[0]), float(Xw[1])), float(m_.sum()))
        return best

    def _hyb_track(self, img, key, pr, gate_px):
        """예측 화소 pr 에서 gate_px 안에 있는 가장 가까운 같은 색 블롭의 중심을 돌려준다."""
        if pr is None:
            return None
        if os.environ.get("OPSD_NOCOLOR", ""):
            if key != "block" and os.environ.get("OPSD_BENCH", "") in ("b1", "b2", "b4"):
                return None
            (m, sc), = self._nc_sam(img, [pr[:2]], cube=[key == "block"], side=[float(pr[2]) * float(getattr(self, "_trk_size", 0.05)) if (key == "block" and len(pr) > 2) else None])
            if m is None:
                return None
            ys, xs = np.nonzero(m); cxp, cyp = float(xs.mean()), float(ys.mean())
            if ((cxp - pr[0]) ** 2 + (cyp - pr[1]) ** 2) ** 0.5 > gate_px:
                return None
            return (cxp, cyp, float(m.sum()))
        bl = self._hyb_blobs(img, "yellow" if key == "block" else "red")
        best = None
        for b in bl:
            d = ((b["cx"] - pr[0]) ** 2 + (b["cy"] - pr[1]) ** 2) ** 0.5
            if d <= gate_px and (best is None or d < best[0]):
                best = (d, b)
        if best is None:
            return None
        b = best[1]
        return (b["cx"], b["cy"], float(b["area"]))

    def _assist_ball_spec(self, ex, ab, Hw, Wf):
        """OPSD_ASSIST_BALL="sf,off,mirror,mode[:R,G,B]" — 옮길 블록의 손목뷰 중심에 공을 그린다.
        옮길 블록 채널 = OPSD_TINT_MULTI 에서 값이 "60,200,220"(하늘) 또는 "ptr"(칠하지 않는 지목) 인 항목,
        목표 자리 채널 = 값이 "200,30,230"(보라) 또는 "ptrs" 인 항목.
        sf: 공 반지름 = sf × 대상의 겉보기 반지름, off: 블록이 손목뷰에서 이 면적 비율 이상이면 '거의 쥔 것'.
        mirror=1 이면 좌우 반전(대조군).
        mode 0: 쥘 때쯤 공을 끈다. mode 1: 쥔 뒤에는 공을 **목표 자리**로 옮긴다(블록이 손에서 떨어지면 다시 블록으로).
        env 마다 따로 계산한다.
        """
        import math
        params, _, rgb = ab.partition(":")
        _p = [float(v) for v in params.split(",")]
        sf, off = _p[0], _p[1]
        mirror = _p[2] if len(_p) > 2 else 0.0
        mode = int(_p[3]) if len(_p) > 3 else 0
        return self._assist_ball_hybrid(ex, ab, int(ex.get("_env_id", 0)))

    def _pack_request(self, extracted_obs: dict, instruction: str) -> dict:
        """ """
        # Compose wrist, left, and right views into a single frame.
        wrist = extracted_obs["wrist_image"]
        size = (self._image_h // 2, self._image_w // 2)
        left = torch.from_numpy(extracted_obs["left_image"]).permute(2, 0, 1).unsqueeze(0).float()
        left = F.interpolate(left, size=size, mode="bilinear")
        left = left.squeeze(0).permute(1, 2, 0).numpy().astype(wrist.dtype)
        right = torch.from_numpy(extracted_obs["right_image"]).permute(2, 0, 1).unsqueeze(0).float()
        right = F.interpolate(right, size=size, mode="bilinear")
        right = right.squeeze(0).permute(1, 2, 0).numpy().astype(wrist.dtype)
        image = np.concatenate((wrist, np.concatenate((left, right), axis=1)))

        # ── GT 마스크 틴트 (OPSD_BBOX_DRAW=tintgt) 2026-11-04 19:30 ──────────
        #   이미지와 **완전히 같은 합성**을 마스크에도 해서 자리를 맞춘다.
        # 표식 종류 + **부위 선택** (2026-11-05 00:30)
        #   affordance 실험: 물체 전체가 아니라 **윗부분만** / **아랫부분만** 칠한다.
        #   색이 "어느 화소를 고를지"의 gate 라면 부위에도 작동해야 한다.
        #   부위는 그 물체 마스크의 **세로 범위를 쪼개** 만든다 (GT 마스크 안에서만).
        _GTM = {"tintgt": ("tint", None), "tintgtm": ("tint", None),
                "brightgt": ("bright", None), "darkgt": ("dark", None),
                "stripegt": ("stripe", None), "outlinegt": ("outline", None),
                "tinttop": ("tint", "top"), "tintbot": ("tint", "bot"),
                "tintleft": ("tint", "left"), "tintright": ("tint", "right")}
        if '' in _GTM and "wrist_mask" in extracted_obs:
            try:
                pass
                import sys as _sys
                import bbox_util as _bbu

                def _half(arr):
                    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
                    t = F.interpolate(t, size=size, mode="nearest")
                    return t.squeeze(0).permute(1, 2, 0).numpy().astype(wrist.dtype)

                _mk = np.concatenate((extracted_obs["wrist_mask"],
                                      np.concatenate((_half(extracted_obs["left_mask"]),
                                                      _half(extracted_obs["right_mask"])), axis=1)))
                # 2026-11-05 22:00 · **여러 물체를 서로 다른 색으로**.
                #   OPSD_TINT_MULTI="0:150,150,150|1:200,30,230|0:60,200,220"
                #   = 0번 마스크를 회색 → 1번을 보라 → 0번을 다시 하늘색(나중 것이 덮는다).
                #   쓰는 이유: 블록 네 개를 **전부 같은 회색**으로 칠해 색 이름을 무력화한 뒤,
                #   지금 옮길 것과 놓을 곳만 다른 색으로 **지목**하기 위해서다.
                #   그러면 "파란 블록" 같은 이름은 가리킬 대상이 없어지고,
                #   **색 지목만** 남는다 — 지시문만 바꾸는 것과의 차이가 선명해진다.
                _tm = os.environ.get("OPSD_TINT_MULTI", "").strip()
                if _tm:
                    # 항목 형식 두 가지:
                    #   "1:200,30,230"       색으로 칠하기
                    #   "1:stripe"           **무늬**로 표시하기 (stripe/dark/bright/outline)
                    #   2026-11-05 23:10 · 무늬를 넣는 이유: 블록을 색이 아니라 무늬로
                    #   구분해 두면 **말로 가리키기가 어려워진다**("줄무늬 블록" 은 모델이
                    #   무늬를 못 읽는다 — 줄무늬 캡션 0.5%). 그 위에서 색으로 지목하면
                    #   "지시문만 바꾸기" 와 "색으로 가리키기" 의 차이가 선명해진다.
                    # 2026-11-06 10:15 · **버그 수정**. 여기서 쓰던 `_mk` 는 단수형
                    #   `*_mask` 로 만든 것인데, 그건 위에서
                    #     out[f"{_k}_mask"] = np.repeat(_ch[0], 3, axis=2)
                    #   로 **첫 물체 하나를 3번 복사**한 것이다. 그래서 채널 0·1·2 가
                    #   전부 같은 블록이고 채널 3 은 범위 밖이라 조용히 건너뛴다.
                    #   결과: "0:plain|1:hstripe|2:dots|3:checker|1:보라|0:하늘" 여섯 연산이
                    #   **한 블록에 겹쳐 칠해지고** 나머지 셋은 손도 안 닿았다
                    #   (11-06 데모 영상이 그래서 틀렸다 — 블록 하나만 하늘색+땡땡이).
                    #   다색 칠은 **복수형 `*_masks`**(물체마다 한 채널)를 써야 한다.
                    _wm = extracted_obs.get("wrist_masks")
                    _lm = extracted_obs.get("left_masks")
                    _rm = extracted_obs.get("right_masks")
                    if _wm is not None and _lm is not None and _rm is not None:
                        _mk = np.concatenate((_wm, np.concatenate((_half(_lm), _half(_rm)), axis=1)))
                    elif not getattr(self, "_tm_1ch_warned", False):
                        print("[emph] ⚠ 복수 마스크가 없다 — 다색 칠이 첫 물체에만 겹친다",
                              flush=True)
                        self._tm_1ch_warned = True
                    _tot = 0
                    _hit = []
                    for _spec in _tm.split("|"):
                        if ":" not in _spec:
                            continue
                        _si, _sc = _spec.split(":", 1)
                        try:
                            _ci = int(_si)
                        except Exception:                       # noqa: BLE001
                            continue
                        if not (0 <= _ci < _mk.shape[-1]):
                            continue
                        _sc = _sc.strip()
                        if _sc.startswith("box"):
                            _bfill = 0.5 if _sc.startswith("boxf") else 0.0
                            _bcol = (60, 200, 220)
                            if "@" in _sc:
                                try:
                                    _bcol = tuple(int(v) for v in _sc.split("@", 1)[1].split(","))
                                except Exception:               # noqa: BLE001
                                    pass
                            image, _np2 = self._draw_box(image, _mk[..., _ci] > 127, _bcol, wrist.shape[0], _bfill)
                        elif _sc in ("stripe", "dark", "bright", "outline", "tint",
                                   "plain", "hstripe", "vstripe", "dots", "checker") \
                                or (_sc.startswith("num") and len(_sc) > 3):
                            image, _np2 = _bbu.mark_bool(image, _mk[..., _ci] > 127, _sc)
                        else:
                            try:
                                _crgb = tuple(int(v) for v in _sc.split(","))
                            except Exception:                   # noqa: BLE001
                                continue
                            _pm = _mk[..., _ci] > 127
                            image, _np2 = _bbu.mark_bool(image, _pm, "tint", rgb=_crgb)
                        _tot += _np2
                        _hit.append(f"{_spec}={_np2}")
                    # 2026-11-06 14:05 · **spec 마다 한 번씩** 찍는다. 전에는 한 번만
                    #   찍어서, 단계가 바뀌며 spec 이 갈리는지(= 2단계 칠이 실제로
                    #   적용되는지) **확인할 방법이 없었다**. 원반 로그는 아침에 고쳤는데
                    #   이건 빠져 있었다. 단계별 지목 실험의 발동 확인에 필수다.
                    _tms = getattr(self, "_tm_seen", None)
                    if _tms is None:
                        _tms = set(); self._tm_seen = _tms
                    if _tm not in _tms:
                        _tms.add(_tm)
                        print(f"[emph] 다색 칠 #{len(_tms)} 채널 {_mk.shape[-1]}개 · 화소 {_tot} "
                              f"· 항목별 [{' '.join(_hit)}]", flush=True)
                    raise _SkipTint()

                # 2026-11-05 18:35 · OPSD_TINT_IDX 로 **몇 번째 물체**를 칠할지 고른다.
                #   ROBOLAB_SEG_MATCH="a,b" 면 채널이 둘이다. 플래너가 단계마다 이 값을 바꿔
                #   "지금 놓을 곳" 을 칠한다. 매 호출 읽으므로 에피소드 중간에 바뀐다.
                _ti = int(os.environ.get("OPSD_TINT_IDX", "0") or 0)
                _ti = max(0, min(_ti, _mk.shape[-1] - 1))
                _mb = _mk[..., _ti] > 127
                _mode, _part = _GTM['']
                if _part:
                    _H0, _W0 = _mb.shape
                    _wh = wrist.shape[0]                     # 손목캠 높이
                    _regions = [(0, _wh, 0, _W0),                        # 손목
                                (_wh, _H0, 0, _W0 // 2),                 # 좌 어깨
                                (_wh, _H0, _W0 // 2, _W0)]               # 우 어깨
                    _pm = np.zeros_like(_mb)
                    for _r0, _r1, _c0, _c1 in _regions:
                        _sub = _mb[_r0:_r1, _c0:_c1]
                        _ys, _xs = np.nonzero(_sub)
                        if not _ys.size:
                            continue
                        if _part in ("top", "bot"):
                            _lo, _hi = _ys.min(), _ys.max()
                            _cut = _lo + (_hi - _lo + 1) * 0.45
                            _keep = (_ys <= _cut) if _part == "top" else (_ys > _cut)
                        else:
                            _lo, _hi = _xs.min(), _xs.max()
                            _cut = _lo + (_hi - _lo + 1) * 0.45
                            _keep = (_xs <= _cut) if _part == "left" else (_xs > _cut)
                        _tgt = _pm[_r0:_r1, _c0:_c1]
                        _tgt[_ys[_keep], _xs[_keep]] = True
                    _mb = _pm

                # 2026-11-05 19:00 · **원반 포인터**. 지금까지 칠은 늘 "물체를 통째로" 였다.
                #   물체 위에 **작은 점**만 찍거나, 물체에서 **떨어진 곳**에 점을 두고
                #   "초록 공을 잡아" 처럼 부르는 방식은 한 번도 안 쟀다.
                #   (테두리·줄무늬는 실패했지만 그건 **얇아서**였지 떨어져서가 아니다.)
                #   OPSD_DOT_FRAC=0.4  → 마스크 중심에 반지름 0.4·√(면적/π) 원반
                #   OPSD_DOT_OFF="dy,dx" → 그 중심을 옮긴다(물체에서 떨어뜨리기)
                _df = ''
                if _df:
                    _fr = float(_df)
                    _oy, _ox = (int(v) for v in
                                (os.environ.get("OPSD_DOT_OFF", "0,0") or "0,0").split(","))
                    _H2, _W2 = _mb.shape; _wh2 = wrist.shape[0]
                    _drs = [(0, _wh2, 0, _W2), (_wh2, _H2, 0, _W2 // 2), (_wh2, _H2, _W2 // 2, _W2)]
                    _dm = np.zeros_like(_mb)
                    for _r0, _r1, _c0, _c1 in _drs:
                        _sub = _mb[_r0:_r1, _c0:_c1]
                        _ys, _xs = np.nonzero(_sub)
                        if not _ys.size:
                            continue
                        _cy = _ys.mean() + _oy; _cx = _xs.mean() + _ox
                        _rad = max(2.0, _fr * math.sqrt(_ys.size / math.pi))
                        _gy, _gx = np.ogrid[0:_r1 - _r0, 0:_c1 - _c0]
                        _dm[_r0:_r1, _c0:_c1] = ((_gy - _cy) ** 2 + (_gx - _cx) ** 2) <= _rad ** 2
                    # 단계마다 점이 움직이면 **값마다 한 번씩** 찍어야 발동을 확인할 수 있다.
                    _seen = getattr(self, "_dot_seen", None)
                    if _seen is None:
                        _seen = set(); self._dot_seen = _seen
                    _key = (_oy, _ox)
                    if _key not in _seen:
                        _seen.add(_key)
                        print(f"[emph] 원반 frac={_fr} off={_oy},{_ox} · 화소 {int(_dm.sum())}",
                              flush=True)
                    _mb = _dm

                # 2026-11-05 16:00 · OPSD_TINT_RGB="r,g,b" 로 칠 색을 바꾼다(기본 초록).
                _rgbs = ''
                _rgb = tuple(int(v) for v in _rgbs.split(",")) if _rgbs else None
                image, _np_ = _bbu.mark_bool(image, _mb, _mode, rgb=_rgb)
                if not getattr(self, "_segt_logged", False):
                    print(f"[emph] GT마스크 표식 '{_mode}'"
                          + (f" · 부위 {_part}" if _part else "")
                          + f" · 화소 {_np_}", flush=True)
                    self._segt_logged = True
            except _SkipTint:
                pass                                     # 다색 경로로 이미 칠했다
            except Exception as _e:                      # noqa: BLE001
                if not getattr(self, "_segt_warned", False):
                    print(f"[emph] GT마스크 틴트 실패 — 끈 채로 진행: {type(_e).__name__}: {_e}", flush=True)
                    self._segt_warned = True

        # ── 손목뷰 가짜 공 (2026-11-06 15:25) ──────────────────────────
        #   손목 카메라는 **손에 붙어 있다**. 그래서 손목뷰 화면 좌표의 목표는
        #   그대로 **말단 제어 명령**이 된다 — "이 공이 가운데 오고 커지게 움직여라".
        #   통 마스크에 원반을 찍던 방식과 다른 점:
        #     · 상하좌우 + **대각선**이 전부 가능하다(화면 2차원)
        #     · **크기가 깊이**다 — 크면 가깝다(덜 움직여라), 작으면 멀다(더 깊이)
        #     · 물체처럼 **음영**을 넣어 "집을 수 있는 것"으로 보이게 한다
        #   OPSD_BALL="dy,dx,r[:R,G,B]" — dy,dx 는 손목뷰 중심 기준 **천분율**,
        #   r 은 짧은 변의 천분율. 여러 개는 ';' 로 잇는다.
        # ⚠ 2026-11-06 21:05 · 여기서 **호출 수로 구간을 세던 코드를 들어냈다**.
        #   `_pack_request` 는 **env 마다** 불린다(infer_batch 의 for e in env_ids).
        #   그래서 48 env 를 도는 **첫 스텝 안에서** 모든 구간을 지나쳐 마지막 점에
        #   고정됐다 — 영상 15프레임이 전부 같은 자리였던 게 그 증거다.
        #   구간 전환은 **플래너가 실제 스텝으로** 계산해 OPSD_BALL 에 써 준다.
        _bl = os.environ.get("OPSD_BALL", "").strip()
        _near_hide = False
        try:
            _bl = self._assist_ball_spec(extracted_obs, '1.0,0.04,0,1', wrist.shape[0], image.shape[1]) or _bl
        except Exception as _ae:                                    # noqa: BLE001
            if not getattr(self, "_assist_warned", False):
                print(f"[assist] 실패 — 끈다: {type(_ae).__name__}: {_ae}", flush=True)
                self._assist_warned = True
        _bon_px = None
        try:
            from robolab.eval import redfill as _rf8
            from robolab.eval import opsd_planner as _opr8
            _e8 = int(extracted_obs.get("_env_id", 0))
            image = _rf8.apply(self, _e8, extracted_obs, image, done=_e8 in (_opr8._BN.get("done") or ()))
        except Exception as _rf8e:                                            # noqa: BLE001
            if not getattr(self, "_rf8_warned", False):
                import traceback as _tb8
                print(f"[redfill] 실패: {type(_rf8e).__name__}: {_rf8e} :: {_tb8.format_exc()[-300:]}", flush=True); self._rf8_warned = True
        if _bl:
            _Hw = wrist.shape[0]; _Wf = image.shape[1]
            _img = image.astype(np.float32)
            _drawn = []
            for _one in _bl.split(";"):
                _one = _one.strip()
                if not _one:
                    continue
                _xyr, _, _rgbs = _one.partition(":")
                try:
                    _dy, _dx, _rr = (float(v) for v in _xyr.split(","))
                except Exception:                        # noqa: BLE001
                    continue
                _cyb = _Hw / 2.0 + _dy / 1000.0 * _Hw
                _cxb = _Wf / 2.0 + _dx / 1000.0 * _Wf
                if _bon_px is None:                                   # 11-14 00:55 · OPSD_BON_SEND: 첫 공 중심(숨김 여부 무관) = 플래너 목표 화소
                    _bon_px = (float(_cxb), float(_cyb))
                _rb = max(3.0, _rr / 1000.0 * min(_Hw, _Wf))   # 11-15 16:30 bK8: 최소 반지름(16px = 지름 한 토큰) — 32px 토큰엔 평균 색만 남는다
                _nm = ""
                _near = bool(_nm) and _rb >= 30.0
                if not _near:
                    try:
                        _e2 = int(extracted_obs.get("_env_id", 0))
                        _lat2 = bool((getattr(self, "_ptr_latch", None) or {}).get(_e2))
                        if not hasattr(self, "_gc2"):                       # 11-15 07:42 쥔 횟수(같은 쥠 판정 _ptr_latch 로 직접 셈; _rz_log 쪽 카운터는 B0 에서 안 올라갔다)
                            self._gc2, self._gp2 = {}, {}
                        if _lat2 and not self._gp2.get(_e2):
                            self._gc2[_e2] = self._gc2.get(_e2, 0) + 1
                        self._gp2[_e2] = _lat2
                        # 23:10 — OPSD_BALL_NEAR_SPOT=1: 쥔 뒤(자리 공)에도 자리 X m 안이면 숨긴다(_guard_tgt = 자리 월드). 유도는 멀리서만, 가까이선 바닐라 화면
                        _tg2 = None
                        if not _lat2:
                            _pre_on = (int((getattr(self, "_gc2", None) or {}).get(_e2, 0)) >= 1)
                            if _pre_on:   # 11-15 00:10 방법 b: 쥐기 전 블록 쪽 숨김·지시문 전환 끔(쥔 뒤 자리 쪽은 그대로)
                                _tg2 = (getattr(self, "_grasp_tgt", None) or {}).get(_e2)
                        else:
                            _tg2 = (getattr(self, "_guard_tgt", None) or {}).get(_e2)
                        if _tg2 is not None:
                            _gp2 = getattr(self, "_grip_pos", None)
                            if _tg2 is not None and _gp2 is not None and len(_gp2) > _e2:
                                _ox2, _oy2, _oz2 = (float(v) for v in ['0.018', '-0.002', '0.168'])
                                _dxy2 = float(np.hypot(float(_gp2[_e2][0]) - _ox2 - _tg2[0], float(_gp2[_e2][1]) - _oy2 - _tg2[1]))
                                _dz2 = max(0.0, float(_gp2[_e2][2]) - _oz2 - 0.0263)
                                if float(np.hypot(_dxy2, _dz2)) <= 0.12:            # 23:00 정정: 3D 거리. 수평만 보면 홈(47cm 위)에서 바로 아래 블록이 '가까움'이 된다
                                    _near = True; _nm = "hide"
                                    # 20:15 · OPSD_BALL_NEAR_SPOT_MODE=small: 쥔 뒤(자리 공)는 지우지 않고 작게(OPSD_BALL_NEAR_SCALE) 남긴다.
                                    #   똑같은 빨간 자리가 여럿이면 공을 지우는 순간 정책이 아무 자리에나 놓았다(v2 B1/B2 놓기 23번 중 다른 자리 17 · 맞은 자리 1).
                                    if _lat2:
                                        _nm = "small"
                    except Exception:                                      # noqa: BLE001
                        pass
                if _near:
                    _nst = getattr(self, "_near_stat", None)
                    if _nst is None:
                        _nst = {"near": 0}; self._near_stat = _nst
                    _nst["near"] += 1
                    if _nst["near"] in (1, 50, 500):
                        print(f"[near] 가까움 {_nst['near']}회 · 방식 {_nm} · r={_rb:.0f}px", flush=True)
                if _near and _nm == "hide":
                    _near_hide = True
                    continue
                if _near and _nm == "small":
                    _rb = max(3.0, _rb * 0.35)
                _gy, _gx = np.ogrid[0:_Hw, 0:_Wf]
                _u = (_gx - _cxb) / _rb
                _v = (_gy - _cyb) / _rb
                _q = _u * _u + _v * _v
                _in = _q <= 1.0
                if _near and _nm == "ring":
                    _in = _in & (_q >= 0.55)
                if not _in.any():
                    continue
                # 구 표면 법선 z 성분 → 램버트 음영 (빛은 왼쪽 위에서)
                _z = np.sqrt(np.clip(1.0 - _q, 0.0, 1.0))
                _lam = np.clip(0.30 + 0.70 * (-0.45 * _u - 0.45 * _v + 0.72 * _z), 0.0, 1.0)
                _col = np.asarray(
                    tuple(int(x) for x in (_rgbs.strip() or "190,40,220").split(",")),   # 21:00 bgB: 공 색 덮어쓰기(파랑)
                    np.float32)
                _sh = _col[None, None, :] * _lam[..., None]
                # 하이라이트: 왼위 쪽에 작은 밝은 점
                _hl = np.clip(1.0 - (((_u + 0.42) ** 2 + (_v + 0.42) ** 2) / 0.10), 0.0, 1.0)
                _sh = _sh + (255.0 - _sh) * (0.75 * _hl)[..., None]
                _top = _img[0:_Hw]
                if _near and _nm == "alpha":
                    _top[_in] = 0.6 * _top[_in] + 0.4 * _sh[_in]
                else:
                    _top[_in] = _sh[_in]
                _img[0:_Hw] = _top
                _drawn.append(f"{_dy:.0f},{_dx:.0f},r{_rb:.0f}={int(_in.sum())}")
            image = np.clip(_img, 0, 255).astype(np.uint8)
            _bs = getattr(self, "_ball_seen", None)
            if _bs is None:
                _bs = set(); self._ball_seen = _bs
            if _bl not in _bs:
                _bs.add(_bl)
                print(f"[emph] 손목뷰 공 #{len(_bs)} '{_bl}' · {' '.join(_drawn)}", flush=True)

        # ── 2026-11-06 07:05 · **모델이 보는 화면** 덤프 (OPSD_VIEW_DIR 없으면 no-op) ──
        #   데모 영상용이다. `--video-mode all` 은 OPSD 플래너 경로를 안 거쳐 mp4 가 안 나왔다.
        #   여기서는 **칠까지 끝난 합성 영상**을 그대로 뜬다 — 보라/하늘색 지목이 화면에 보인다.
        #   OPSD_VIEW_ENV=<id> 로 **한 env 만** 떠서 디스크를 아낀다.
        _vd = os.environ.get("OPSD_VIEW_DIR", "")
        if _vd:
            try:
                # ⚠ 이 위치에는 `env_id` 가 없다(07:30 NameError). 마스크 덤프와 같은
                #   extracted_obs["_env_id"] 를 쓴다.
                _vid = int(extracted_obs.get("_env_id", 0))
                import imageio.v2 as _iio
                os.makedirs(_vd, exist_ok=True)
                _vn = getattr(self, "_view_n", {}); _k = _vid
                _i = _vn.get(_k, 0); _vn[_k] = _i + 1; self._view_n = _vn
                _iio.imwrite(os.path.join(_vd, f"e{_k:02d}_{_i:05d}.png"),
                             np.asarray(image).astype(np.uint8))
            except Exception as _ve2:                                 # noqa: BLE001
                if not getattr(self, "_view_warned", False):
                    print(f"[view] 덤프 실패 — 끄고 진행: {type(_ve2).__name__}: {_ve2}", flush=True)
                    self._view_warned = True
        req = {
            "observation/image": image,
            "observation/joint_position": extracted_obs["joint_position"],
            "observation/gripper_position": extracted_obs["gripper_position"],
            "prompt": (self._fill_prompt(int(extracted_obs.get("_env_id", 0)), ('Pick up the {color} block' if not bool((getattr(self, "_ptr_latch", None) or {}).get(int(extracted_obs.get("_env_id", 0)))) else 'Pick up the {color} block and put it {where}')  # 11-13 14:30 — 쥐기 전(latch 전)에는 OPSD_BALL_NEAR_PROMPT_PRE(목적지 없는 집기 문장). A11: 집기 자세에서 목적지 단어가 뻗기를 줄임
                       if (_near_hide or False) else instruction)
                       if (getattr(self, "_paint_word", None) or {}).get(int(extracted_obs.get("_env_id", 0)), "cyan") == "cyan"
                       else instruction.replace("cyan", (getattr(self, "_paint_word", None) or {})[int(extracted_obs.get("_env_id", 0))])),
        }
        # NCDPO: 이 rollout 을 식별하는 태그를 서버로 넘긴다. 서버는 질의마다
        # (seed, mu, 실행행동, log pi) 를 이 태그의 디렉토리에 적어두고, 학습이
        # 그걸 읽어 importance ratio 를 만든다. 태그가 없으면 서버는 아무것도 안 쓴다.
        # 분기 수집: 플래너가 env 별로 심어 둔 1회용 시드(첫 질의의 후보 번호) → 서버가 그 시드로 뽑는다
        # 단계 인식 선택: 플래너가 env 별로 정한 K(1=선택 끔) 를 요청에 싣는다
        _sk = getattr(self, "_select_k", None)
        if _sk:
            _e = getattr(self, "_fsde_env_id", None)
            if _e is not None and _sk.get(_e) is not None:
                req["opsd_select_k"] = int(_sk[_e])
        _fs = getattr(self, "_force_seed", None)
        if _fs:
            _e = getattr(self, "_fsde_env_id", None)
            if _e is not None and _fs.get(_e) is not None:
                req["opsd_force_seed"] = int(_fs.pop(_e))
        # 방법4 자기 목표: 분기 시작 때 플래너가 env 별로 켜 두면 **다음 한 질의**에만 플래그를 싣는다
        _sg = None if getattr(self, "_asking", False) else getattr(self, "_selfgoal", None)
        if _sg:
            _e = getattr(self, "_fsde_env_id", None)
            if _e is not None and _sg.pop(_e, None):
                req["opsd_selfgoal"] = 1
        _tag = ''
        _gate = getattr(self, "_goal_gate", None)                   # 분기 중에만 영상 목표를 켜는 문(recgoal)
        if _gate is not None and not _gate.get(getattr(self, "_fsde_env_id", None)):
            _tag = None
        if _tag and _gate is not None:
            # recgoal: 분기 시작 후 몇 번째 청크인지 보내 시간에 맞는 목표를 고르게 한다
            _gi = None if getattr(self, "_asking", False) else getattr(self, "_goal_idx", None)
            if _gi is not None:
                _eid = getattr(self, "_fsde_env_id", None)
                req["opsd_goal_idx"] = int(_gi.get(_eid, 0))
                _gi[_eid] = int(_gi.get(_eid, 0)) + 1
        if _tag:
            # ⚠ env 별로 디렉토리를 가른다. 한 런의 모든 env 가 같은 태그를 쓰면
            #   질의가 한 폴더에 뒤섞여 (어느 env 의 몇 번째 스텝인지) 복원할 수 없다.
            #   PPO 는 에피소드 단위로 GAE 를 계산하므로 이 귀속이 필수다.
            #   태그 안의 질의 순번이 곧 그 env 의 스텝 번호가 된다.
            req["opsd_trace_tag"] = f"{_tag}/env{getattr(self, '_fsde_env_id', 0):02d}"
        if os.environ.get("OPSD_REDFILL_FRAMES", ""):   # 11-14 14:02 · 정책이 실제로 받는 최종 입력(빨강 칠 + 공 뒤) 표본 저장
            try:
                _ef = int(extracted_obs.get("_env_id", 0)); _rgf = (getattr(self, "_hyb_world", None) or {}).get(_ef) or {}
                if _rgf.get("stages"):
                    _sf = int((getattr(self, "_stage_of", None) or {}).get(_ef, 0) or 0); _kf = (_ef, _sf)
                    _nf = self.__dict__.setdefault("_final_dump", {}); _cf = self.__dict__.setdefault("_final_call", {}); _cf[_kf] = _cf.get(_kf, 0) + 1
                    if _nf.get(_kf, 0) < 4 and _cf[_kf] % 3 == 1:
                        from PIL import Image as _PIf
                        _df = os.environ["OPSD_REDFILL_FRAMES"]; os.makedirs(_df, exist_ok=True)
                        _PIf.fromarray(np.asarray(req["observation/image"]).astype(np.uint8)).save(os.path.join(_df, f"final_e{_ef:02d}_s{_sf}_{_nf.get(_kf, 0):02d}_step{int(getattr(self, '_rz_step', -1) or -1):04d}.png"))
                        _nf[_kf] = _nf.get(_kf, 0) + 1
            except Exception:                                              # noqa: BLE001
                pass
        return req

    def build_policy_image(self, raw_obs: dict, *, env_id: int = 0) -> np.ndarray:
        """Return the EXACT composite image the policy is conditioned on for this
        env/frame (wrist over [left|right], see ``_pack_request``). Used by OPSD
        collection to save per-frame policy-input frames so the training obs equals
        the serving obs (fixes the single-cam-vs-composite train/serve mismatch)."""
        extracted = self._extract_observation(raw_obs, env_id=env_id)
        return self._pack_request(extracted, "")["observation/image"]

    def _query_server(self, request: dict) -> dict:
        """ """
        return self._infer_with_retry(request)

    def _unpack_response(self, response: dict) -> np.ndarray:
        """ """
        # 후보별 라벨링용. 서버가 고른 시드를 들고 있어야 "어느 후보였는지"를
        # 사후에 복원할 수 있다. 없는 서버면 None 이고 아무 영향도 없다.
        self._last_seed = response.get("seed")
        # 후보 선택(OPSD_SELECT_K) 메타. 고른 시드 = base + 7919·pick 이므로 pick 과 점수만
        # 있으면 K 후보 전부를 되살릴 수 있다 — MPC 교사 증류 데이터의 핵심 열쇠다.
        self._last_select = (response.get("select_scores"), response.get("select_pick"))
        return np.asarray(response["action"])

    def _set_chunk(self, env_id, chunk):
        super()._set_chunk(env_id, self._place_guard(env_id, chunk))
        try:                                                           # 잡기 막기 v3: 새 청크 = 정책이 열린 그리퍼를 보고 다시 계획 → 열림 유지 래치 해제
            (getattr(self, "_gg_hold", None) or {}).pop(env_id, None)
        except Exception:                                              # noqa: BLE001
            pass

    def _next_action(self, env_id):
        return self._grasp_guard(env_id, super()._next_action(env_id))

    def _grasp_guard(self, e, action):
        """잡기 막기(OPSD_GRASP_GUARD=1, 2026-11-11 20:10). 정책은 블록 앞 ~7cm·위 ~5cm 에서 빈손으로 닫고(36시드 1,755회 시도 중 84%)
        그대로 들고 있는 척한다. 쥐지 않은 상태에서 이 스텝의 명령이 '닫기'(>0.5)인데
          · (열린 상태 g<OPSD_GRASP_GUARD_GOPEN=0.18 에서만) 손가락이 목표 블록에서 수평 OPSD_GRASP_GUARD_XY(기본 0.045m) 밖이거나 블록 중심보다 OPSD_GRASP_GUARD_Z(기본 0.05m) 위면 → '열기'로 바꾼다
          · 닫히는 중/쥔 중(0.18≤g<0.9)은 손대지 않는다(20:05 정정: 첫 판에서 쥐는 중 블록을 열어 떨어뜨렸다)
          · v2(20:50): '멀리' 판정은 목표뿐 아니라 큐브 전부·자리 전부 기준 — 허공 닫기만 막고 엉뚱한 블록 집기는 기준선처럼 둔다
          · v3(21:20): 빈손을 연 뒤엔 그 청크가 끝날 때까지 열림 유지(_gg_hold, _set_chunk 에서 해제) — v2 의 펄럭임(2스텝 간격 개입 96%) 제거. 높이 규칙은 기본 끔
          · v4(21:55): 첫 놓기 이후 단계(_stage_of ≥ 1)에서만 작동, 수평 문턱 3cm
          · 이미 빈손으로 꽉 닫혀 있으면(g ≥ OPSD_GRASP_GUARD_GEMPTY, 기본 0.9) → '열기'
        손가락 = OPSD_PHASE_GRIP 몸체(플래너가 매 스텝 client._grip_pos 로 줌) − 오프셋(+1.8, −0.2, +16.8cm; 11-11 36시드 들고 있을 때 실측 중앙값).
        블록 = 리즈너 추적 월드 xy(_rz_log 의 block_* 키), z = 테이블 위 중심 OPSD_GRASP_GUARD_BZ(기본 0.0263).
        정책이 열기를 낼 때까지 연속 OPSD_GRASP_GUARD_MAX(기본 240) 스텝 넘게 막았으면 통과시킨다(교착 방지). 기록: OPSD_VIEW_DIR/gguard_log.jsonl.
        문턱 근거(36시드): 정상 쥠은 수평 10~90분위 1.2~7.1cm·높이 −1.2~3.1cm, 빈손 닫힘은 3.0~27cm·1.3~9.5cm → (4.5, 3.5)cm 면 빈손 93% 차단·정상 84% 통과."""
        return action

    def _place_guard(self, e, chunk):
        """놓기 막기(OPSD_PLACE_GUARD=반경 m): 블록을 쥔 채 리즈너 목표에서 반경보다 멀면 이 청크의 '놓기'를 '쥐기'로 바꾼다.
        블록 위치 = 손가락 몸체 위치(로봇 고유 감각) − 평균 오프셋(+3.8, +1.0cm). 연속 OPSD_PLACE_GUARD_MAX 번까지만."""
        R = 0.0
        if R <= 0:
            return chunk
        try:
            if not hasattr(self, "_guard_n"):
                self._guard_n = {}
            t = (getattr(self, "_guard_tgt", None) or {}).get(e)
            g = (getattr(self, "_guard_g", None) or {}).get(e)
            gp = getattr(self, "_grip_pos", None)
            if t is None or g is None or gp is None or not (0.25 < float(g) < 0.75):
                self._guard_n[e] = 0
                return chunk
            bx, by = float(gp[e][0]) - 0.038, float(gp[e][1]) - 0.010
            d = ((bx - t[0]) ** 2 + (by - t[1]) ** 2) ** 0.5
            opens = bool((np.asarray(chunk)[..., -1] < 0.5).any())
            n = self._guard_n.get(e, 0)
            act = d > R and opens and n < 3
            if act:
                chunk = np.asarray(chunk).copy(); chunk[..., -1] = 1.0; self._guard_n[e] = n + 1
                print(f"[guard] env {e} 놓기 막음 · 블록-목표 {d*100:.1f}cm · 연속 {n+1}", flush=True)
            elif d <= R:
                self._guard_n[e] = 0
            _vd = os.environ.get("OPSD_VIEW_DIR", "")
            if _vd and opens:
                import json as _js
                with open(os.path.join(_vd, "guard_log.jsonl"), "a") as _f:
                    _f.write(_js.dumps({"env": e, "step": int(getattr(self, "_rz_step", -1)), "d": round(d, 3), "blocked": bool(act), "n": n, "tgt": [round(float(t[0]), 3), round(float(t[1]), 3)], "blk": [round(bx, 3), round(by, 3)]}) + "\n")
        except Exception as _ge:                                       # noqa: BLE001
            if not getattr(self, "_guard_warned", False):
                print(f"[guard] 실패: {_ge}", flush=True); self._guard_warned = True
        return chunk

    def _postprocess_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """ """
        chunk = chunk.copy()
        chunk[..., -1] = (chunk[..., -1] > 0.5).astype(chunk.dtype)
        return chunk

    def _build_visualization(self, extracted_obs: dict) -> np.ndarray:
        """ """
        left = extracted_obs["left_image"]
        wrist = extracted_obs["wrist_image"]
        right = extracted_obs["right_image"]
        return np.concatenate((left, wrist, right), axis=1)
