"""redfill — 지금 목적지를 정책이 받는 화면에서만 빨강으로 칠한다 (2026-11-14 13:53, 사용자 14:00(코디네이터 시각) 사양 "시뮬은 바꾸지 말고 이미지에만").

시뮬레이터 장면은 바꾸지 않는다(자리는 정적 장면 파일에서 전부 같은 회색). 정책 입력 합성 이미지(위 = 손목, 아래 = [왼 어깨 | 오른 어깨])에서
리즈너 계획의 지금 단계 목적지(client._hyb_world[e].stages[stage].spot, GT 아님)를 보정된 카메라로 투영하고,
그 점 + 안쪽 이웃 점으로 SAM(서버 opsd_sam_points)을 불러 마스크를 고른 뒤 **마스크 전체를 단색 빨강**으로 칠한다.

마스크 고르기(정확도 우선):
  · 발자국 P = 목적지 중심 ±HALF(기본 0.04m, 자리 8cm) 사각형의 투영 다각형. 넓이 0.35–2.5×|P|, 마스크의 ≥75% 가 P 를 1.5배 키운 다각형 안.
  · 받은 마스크가 여럿이면 P 와 IoU 가 가장 큰 것. 그리퍼(어두운 화소)·쥔/놓인 노란 블록 화소는 칠하지 않는다(마스크에서 뺀다).
  · SAM 이 실패하거나 다 버려지면 P 다각형(같은 화소 빼기)으로 대체(fallback).
  · 어깨 카메라(고정)는 (env, 단계) 마다 캐시, EVERY 호출마다 다시 구한다. 손목은 매 호출.
기록: OPSD_VIEW_DIR/redfill.jsonl (env, step, stage, view, mask px, accepted|fallback|none, iou), 표본 프레임 OPSD_REDFILL_FRAMES 디렉터리(env 당 N장).
11-14 14:10 수정(사용자·코디네이터): ① **쥔 뒤에만** 칠한다(client._ptr_latch[e], 파이프라인의 쥠 판정). 단계 시작·쥐기 전에는 빨강 없음.
  ② 손목: 정적 그리퍼 마스크(redfill_wrist_gripper_mask.npy, 열림·닫힘 600프레임 합집합 + 6px 팽창)·노란 블록·어두운 화소를 항상 뺀다.
     남은 화소 < OPSD_REDFILL_MINPX(150) 이면 그 프레임 손목은 칠하지 않는다(14:05 B0 에서 왼 손가락이 빨갛게 칠해진 결함: 71/76 프레임).
  ③ 어깨: 홈 자세(step ≤ 70) 기준 화면을 env·뷰마다 저장, 칠할 때 기준과 달라진 화소(팔·쥔 블록이 가림)와 회색 자리답지 않은 화소는 뺀다.
Env: OPSD_REDFILL=1 · OPSD_REDFILL_HALF(0.04) · OPSD_REDFILL_Z(0.003) · OPSD_REDFILL_EVERY(8) · OPSD_REDFILL_RGB(220,20,20)
     OPSD_REDFILL_FRAMES=<dir> · OPSD_REDFILL_NFRAME(6, env 당 저장 장수) · OPSD_REDFILL_DONE_OFF(1: 다 끝난 env 는 칠 안 함)
"""
import json
import os

import numpy as np

_ST = {"n": 0, "acc": 0, "fb": 0, "none": 0, "warn": False, "saved": {}}


def on():
    return True


def _poly_mask(pts, H, W):
    from PIL import Image, ImageDraw
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon([(float(q[0]), float(q[1])) for q in pts], fill=1)
    return np.asarray(m) > 0


def _exclude(im):
    """칠하면 안 되는 화소: 그리퍼(어두움) · 노란 블록."""
    a = im.astype(int); R, G, B = a[..., 0], a[..., 1], a[..., 2]
    dark = (R + G + B) < 150
    yellow = (R > 150) & (G > 120) & (B < 110) & (R - B > 90)
    return dark | yellow


def _paint(region, M, rgb, pick, ring, ex_mask=None):
    """21:40 칠 방식(쥐기 전 블록만, OPSD_REDFILL_PICK_MODE): fill(기본, 불투명) · alpha(OPSD_REDFILL_PICK_ALPHA 0.45 섞기, 음영·모서리 유지)
    · outline(블록 실루엣 바깥 ring px 테두리, 블록 자체는 그대로). 쥔 뒤 목적지 빨강은 늘 fill."""
    mode = "fill"
    if mode == "alpha":
        region[M] = (0.45 * rgb.astype(np.float32) + 0.55 * region[M].astype(np.float32)).astype(region.dtype)
        return int(M.sum())
    if mode == "outline":
        from scipy import ndimage as _nd
        Mf = _nd.binary_fill_holes(M)                               # 숫자(어두운 화소) 구멍을 메운 실루엣
        R = _nd.binary_dilation(Mf, iterations=ring) & ~Mf
        if ex_mask is not None and ex_mask.shape == R.shape:
            R &= ~ex_mask
        region[R] = rgb
        return int(R.sum())
    region[M] = rgb
    return int(M.sum())


_GM = {"m": None}


def _grip_mask(H, W):
    if _GM["m"] is None:
        p = os.path.join(os.path.dirname(__file__), "redfill_wrist_gripper_mask.npy")
        _GM["m"] = np.load(p).astype(bool)
    m = _GM["m"]
    if m.shape != (H, W):
        from PIL import Image as _PIg
        m = np.asarray(_PIg.fromarray(m.astype(np.uint8) * 255).resize((W, H), _PIg.NEAREST)) > 127
    return m


def _ref_capture(client, e, ex):
    """홈 자세(초반) 어깨 화면을 기준으로 저장 — 나중에 팔·블록이 가린 화소를 뺀다."""
    st = int(getattr(client, "_rz_step", -1) or -1)
    ref = client.__dict__.setdefault("_rf8_ref", {})
    if 0 <= st <= 70:
        for ky, ik in (("left", "left_image"), ("right", "right_image")):
            if ik in ex:
                ref[(e, ky)] = np.asarray(ex[ik]).astype(np.int16).copy()


def _views(client, e, ex):
    """(이름, 원본 이미지, 투영 함수) — 손목 + 보정된 어깨 카메라."""
    out = []
    wi = np.asarray(ex["wrist_image"]).astype(np.uint8)
    out.append(("wrist", wi, lambda X, H, W: client._rz_project(e, X, H, W)))
    ext = getattr(client, "_rz_ext", None) or {}
    for ky, ik in (("left", "left_image"), ("right", "right_image")):
        if ky in ext and ik in ex:
            cam = ext[ky]
            out.append((ky, np.asarray(ex[ik]).astype(np.uint8), (lambda c: (lambda X, H, W: client._rl4_proj(c, e, X, H, W)))(cam)))
    return out


def apply(client, e, ex, image, done=False):
    """image = 정책 합성 이미지(손목 위, 어깨 둘 아래). 칠한 사본을 돌려준다(계획 없으면 그대로)."""
    if not on():
        return image
    _ref_capture(client, e, ex)
    _lat = bool((getattr(client, "_ptr_latch", None) or {}).get(e))
    if not _lat:
        return image                                                   # 14:10 쥐기 전에는 칠하지 않는다
    rec = (getattr(client, "_hyb_world", None) or {}).get(e) or {}
    stg = rec.get("stages") or ([rec] if rec.get("spot") is not None else [])
    if not stg or done:
        return image
    so = getattr(client, "_stage_of", None) or {}
    ci = max(0, min(int(so.get(e, rec.get("cur_stage") or 0) or 0), len(stg) - 1))
    sp = stg[ci].get("spot")
    if sp is None:
        return image
    cx, cy = float(sp[0]), float(sp[1])
    foot = [(cx - 0.04, cy - 0.04, 0.003), (cx + 0.04, cy - 0.04, 0.003), (cx + 0.04, cy + 0.04, 0.003), (cx - 0.04, cy + 0.04, 0.003)]
    big = [(cx - 0.06, cy - 0.06, 0.003), (cx + 0.06, cy - 0.06, 0.003), (cx + 0.06, cy + 0.06, 0.003), (cx - 0.06, cy + 0.06, 0.003)]
    seeds = [(cx, cy, 0.003)] + [(cx + dx, cy + dy, 0.003) for dx, dy in ((0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02))]
    cache = client.__dict__.setdefault("_rf8", {}); ncall = client.__dict__.setdefault("_rf8_n", {}); ncall[e] = ncall.get(e, 0) + 1
    todo = []
    for ky, im, proj in _views(client, e, ex):
        H, W = im.shape[:2]
        if ky != "wrist" and (e, ci, ky) in cache and ncall[e] % 8 != 0:
            continue
        fp = [proj(X, H, W) for X in foot]; bp = [proj(X, H, W) for X in big]
        if any(q is None for q in fp + bp):
            cache[(e, ci, ky)] = (None, "none", 0.0); continue
        P = _poly_mask(fp, H, W); Pb = _poly_mask(bp, H, W)
        if P.sum() < 12:                                              # 화면 밖/너무 작음
            cache[(e, ci, ky)] = (None, "none", 0.0); continue
        pts = [proj(X, H, W) for X in seeds]
        pts = [(float(q[0]), float(q[1])) for q in pts if q is not None and 0 <= q[0] < W and 0 <= q[1] < H]
        todo.append((ky, im, P, Pb, pts))
    if todo:
        reqs = [{"image": im, "points": pts} for ky, im, P, Pb, pts in todo if pts]
        res = None
        if reqs:
            try:
                res = client._query_server({"opsd_sam_points": reqs})
            except Exception as ex_:                                   # noqa: BLE001
                if not _ST["warn"]:
                    print(f"[redfill] SAM 실패 → 발자국 대체: {type(ex_).__name__}: {ex_}", flush=True); _ST["warn"] = True
        ri = 0
        for ky, im, P, Pb, pts in todo:
            excl = _exclude(im); best = None
            if pts and res is not None:
                ms, ss = res["masks"][ri], res["scores"][ri]; ri += 1
                for m_, sc_ in zip(ms, ss):
                    m_ = np.asarray(m_).astype(bool)
                    if m_.shape != P.shape:
                        continue
                    a = m_.sum()
                    if a < 0.35 * P.sum() or a > 2.5 * P.sum():
                        continue
                    if (m_ & Pb).sum() / float(a) < 0.75:
                        continue
                    iou = (m_ & P).sum() / float((m_ | P).sum())
                    if best is None or iou > best[1]:
                        best = (m_, iou)
            elif pts:
                ri += 1
            if ky == "wrist":
                excl = excl | _grip_mask(*im.shape[:2])
            if best is not None:
                cache[(e, ci, ky)] = (best[0] & ~excl, "accepted", round(float(best[1]), 3))
            else:
                cache[(e, ci, ky)] = (P & ~excl, "fallback", 0.0)
    rgb = np.asarray([int(v) for v in ['220', '20', '20']], np.uint8)
    img = np.asarray(image).copy()
    Hw, Ww = np.asarray(ex["wrist_image"]).shape[:2]
    Hb = img.shape[0] - Hw; Wb = img.shape[1] // 2
    log = {}
    refs = client.__dict__.get("_rf8_ref", {})
    vproj = {}
    for ky in ("wrist", "left", "right"):
        M, how, iou = cache.get((e, ci, ky), (None, "none", 0.0))
        if M is None:
            log[ky] = [0, how, iou]; continue
        if ky == "wrist":
            wi = np.asarray(ex["wrist_image"]).astype(np.uint8)
            M = M & ~_exclude(wi) & ~_grip_mask(*wi.shape[:2])        # 매 프레임 다시 뺀다(캐시 마스크도 지금 그리퍼·블록 위치 기준)
            if M.sum() < 150:
                log[ky] = [int(M.sum()), how + "_small", iou]; continue
        else:
            ik = "left_image" if ky == "left" else "right_image"
            cur = np.asarray(ex[ik]).astype(np.int16)
            rf = refs.get((e, ky))
            keep = ~_exclude(cur.astype(np.uint8))
            sat = cur.max(-1) - cur.min(-1); keep &= (sat < 45)    # 회색 자리답지 않은(색 있는) 화소 제외
            if rf is not None and rf.shape == cur.shape:
                keep &= (np.abs(cur - rf).mean(-1) < 30)              # 기준(홈 자세)과 달라진 화소 = 팔·블록이 가림 → 제외
            M = M & keep
            if M.sum() < 3:
                log[ky] = [int(M.sum()), how + "_small", iou]; continue
        if ky == "wrist":
            px = _paint(img[0:Hw, 0:Ww], M[:Hw, :Ww], rgb, False, 4, ex_mask=_grip_mask(Hw, Ww) | (np.asarray(ex["wrist_image"]).astype(int).sum(-1) < 150))
        else:
            if Hb <= 0:
                continue
            from PIL import Image as _PI
            k_ = 0 if ky == "left" else 1
            Ms = np.asarray(_PI.fromarray(M.astype(np.uint8) * 255).resize((Wb, Hb), _PI.NEAREST)) > 127
            px = _paint(img[Hw:Hw + Hb, k_ * Wb:(k_ + 1) * Wb], Ms, rgb, False, 1)
        log[ky] = [px, how, iou]
        _ST["acc" if how == "accepted" else "fb"] += 1
    _ST["n"] += 1
    if _ST["n"] in (1, 10, 100, 1000, 5000):
        print(f"[redfill] env {e} 단계 {ci} {log} · 누적 칠 {_ST}", flush=True)
    vd = os.environ.get("OPSD_VIEW_DIR", "")
    if vd:
        try:
            with open(os.path.join(vd, "redfill.jsonl"), "a") as f:
                f.write(json.dumps({"env": e, "step": int(getattr(client, "_rz_step", -1) or -1), "stage": ci, "spot": [round(cx, 3), round(cy, 3)], "v": log}) + "\n")
        except Exception:                                              # noqa: BLE001
            pass
    fd = os.environ.get("OPSD_REDFILL_FRAMES", "")
    if fd:
        k = (e, ci); n_ = _ST["saved"].get(k, 0)
        if n_ < 6 and ncall[e] % 3 == 1:
            try:
                from PIL import Image as _PI2
                os.makedirs(fd, exist_ok=True)
                _PI2.fromarray(img.astype(np.uint8)).save(os.path.join(fd, f"e{e:02d}_s{ci}_{n_:02d}_step{int(getattr(client, '_rz_step', -1) or -1):04d}.png"))
                _ST["saved"][k] = n_ + 1
            except Exception:                                          # noqa: BLE001
                pass
    return img
