# SPDX-License-Identifier: Apache-2.0
"""GT 분할 마스크 관측 (2026-11-04 19:25, khy5630).

HSV 로 물체를 찾던 걸 그만둔다 — 시뮬레이터는 **물체별 마스크를 그냥 준다**.
HSV 는 두 번 엉뚱한 걸 잡았다(나무 벽결, 초록 컵). 색이 겹치는 장면
(빨강 게 + 빨강 블록)에서는 애초에 구분이 불가능하다.

ROBOLAB_SEG=1 일 때만 카메라가 instance_id_segmentation_fast 를 뽑고,
이 함수가 그중 **ROBOLAB_SEG_MATCH 와 이름이 맞는 prim** 만 True 인 마스크를 돌려준다.
기본값(ROBOLAB_SEG 없음)에서는 카메라 data_types 가 전과 같고 이 항도 안 붙는다.
"""
from __future__ import annotations

import os
import torch

_SEG = "instance_id_segmentation_fast"


def _as_torch(x):
    """Isaac Lab 3.x camera outputs are ProxyArray (warp); Isaac Lab 2.x returns torch tensors."""
    return x.torch if hasattr(x, "torch") else x
_WARNED = set()


def _ids_for(info, match: str):
    """idToLabels 에서 match 가 들어간 prim 들의 id 목록."""
    if not info:
        return []
    d = info.get('instance_id_segmentation_fast', info) if isinstance(info, dict) else None
    if d is None and isinstance(info, (list, tuple)) and info:
        d = info[0].get('instance_id_segmentation_fast', info[0]) if isinstance(info[0], dict) else None
    if not isinstance(d, dict):
        return []
    lut = d.get("idToLabels", d)
    if not isinstance(lut, dict):
        return []
    out = []
    for k, v in lut.items():
        name = v if isinstance(v, str) else (v.get("class") if isinstance(v, dict) else str(v))
        if name and match and match in str(name):
            try:
                if isinstance(k, (tuple, list)):
                    out.append(tuple(int(c) for c in k))
                elif isinstance(k, str) and k.strip().startswith("("):
                    import ast
                    out.append(tuple(int(c) for c in ast.literal_eval(k)))
                else:
                    out.append(int(k))
            except (TypeError, ValueError, SyntaxError):
                continue
    return out


def _match_ids(seg, ids):
    """[N,H,W] bool mask of pixels whose instance id (int32 [N,H,W,1]) or color (uint8 [N,H,W,4]) is in ids."""
    m = torch.zeros(seg.shape[:3], dtype=torch.bool, device=seg.device)
    colorized = seg.dim() == 4 and seg.shape[-1] >= 3 and seg.dtype == torch.uint8
    s_ = seg[..., 0] if (seg.dim() == 4 and not colorized) else seg
    for i in ids:
        if isinstance(i, tuple):
            if colorized:
                m |= (seg[..., 0] == i[0]) & (seg[..., 1] == i[1]) & (seg[..., 2] == i[2])
        elif not colorized:
            m |= (s_ == i)
    return m


def object_mask(env, sensor_cfg, match: str = ""):
    """[N, H, W, K] float — `match`(쉼표 구분) 물체별 마스크. K = 물체 수.

    여러 물체를 한 번에 받는 이유: V↔L↔A 세 고리를 재려면 **대상뿐 아니라
    방해물 마스크도** 필요하다. "red 라고 했을 때 빨강 블록을 가리면 행동이
    얼마나 바뀌나" 같은 질문은 비대상 마스크 없이는 못 던진다.
    """
    try:
        cam = env.scene[sensor_cfg.name]
        seg = _as_torch(cam.data.output['instance_id_segmentation_fast'])            # [N,H,W,1] uint32
    except Exception as e:                                 # noqa: BLE001
        if "nocam" not in _WARNED:
            print(f"[segmask] 센서/출력 없음 — 0 마스크로 진행: {type(e).__name__}: {e}", flush=True)
            _WARNED.add("nocam")
        # 모양을 모르면 rgb 에서 빌려온다
        rgb = _as_torch(env.scene[sensor_cfg.name].data.output["rgb"])
        return torch.zeros((*rgb.shape[:3], 1), dtype=torch.float32, device=rgb.device)

    names = [x.strip() for x in str(match).split(",") if x.strip()]
    info = getattr(cam.data, "info", None)
    if "diag" not in _WARNED:
        print(f"[segmask] seg tensor shape={tuple(seg.shape)} dtype={seg.dtype} · info type={type(info).__name__}", flush=True)
        _WARNED.add("diag")
    chans, missing = [], []
    s_ = seg[..., 0] if seg.dim() == 4 else seg
    for nm in names:
        _ids = _ids_for(info, nm)
        if not _ids:
            missing.append(nm)
            chans.append(torch.zeros(seg.shape[:3], dtype=torch.bool, device=seg.device))
            continue
        chans.append(_match_ids(seg, _ids))
    if chans:
        key = f"multi:{sensor_cfg.name}:{match}"
        if key not in _WARNED:
            d = info.get('instance_id_segmentation_fast', {}) if isinstance(info, dict) else {}
            lut = d.get("idToLabels", {}) if isinstance(d, dict) else {}
            px = [int(c.sum()) for c in chans]
            print(f"[segmask] {sensor_cfg.name}: {names} → 화소 {px}"
                  + (f" · 못 찾음 {missing} · 라벨예시 {list(lut.items())[:5]}" if missing else ""),
                  flush=True)
            _WARNED.add(key)
        return torch.stack(chans, dim=-1).float()

    ids = _ids_for(info, match)
    if not ids:
        key = f"noid:{sensor_cfg.name}:{match}"
        if key not in _WARNED:
            info = getattr(cam.data, "info", None)
            d = info.get('instance_id_segmentation_fast', {}) if isinstance(info, dict) else {}
            lut = d.get("idToLabels", {}) if isinstance(d, dict) else {}
            print(f"[segmask] {sensor_cfg.name}: {match!r} 에 맞는 id 없음. "
                  f"라벨 예시 {list(lut.items())[:6]}", flush=True)
            _WARNED.add(key)
        return torch.zeros((*seg.shape[:3], 1), dtype=torch.float32, device=seg.device)

    m = _match_ids(seg, ids)
    key = f"ok:{sensor_cfg.name}:{match}"
    if key not in _WARNED:
        print(f"[segmask] {sensor_cfg.name}: {match!r} → id {ids} · 화소 {int(m.sum())}", flush=True)
        _WARNED.add(key)
    return m.unsqueeze(-1).float()
