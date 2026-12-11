"""부품 배치 + 조건 → 결함 맵 (PLAN_LABELMAP_C8 §4). `experiments/generators/gen_labelmap/sampling/draw.py` 를 복사해 결함 여덟 종류로 넓혔다.

    조건 그림      `cond_from_part`  — 부품 배치 (CAD 든 라벨에서 뽑은 것이든) 를 512² 로 줄여 모델의 조건으로
    스위치         `switch_table` · `sample_switches`  — 넣을 결함 종류를 학습 자료에 나오는 조합 · 빈도대로 고른다.
                   빈도는 사람 GT 의 레이어로만 센다 (DSCNN 예측의 층은 SE 가 나온 것만 골라 넣은 것이다) — 부르는 쪽이 가른다
    그리기         `models.diffusion.sample_maps` → `decode`
    라벨 맵으로     `compose_label`  — 512² 의 결함을 1036² 로 늘려 부품 배치 위에 얹고 다듬는다 (pbf-2026.11 의 번호)

만든 라벨 맵의 클래스는 열이다: Powder (0) · Printed (1) — 부품 배치에서 그대로 — 와 결함 여덟 (2 – 9).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from .. import config_labelmap_c8 as cfg
from ..data.maps import class_counts, make_coords
from ..models.unet import build_unet

_CC8 = np.ones((3, 3), dtype=bool)


def load_model(ckpt_path: Path, device, weights: str = "ema") -> tuple[torch.nn.Module, dict]:
    """ckpt (last.pt 나 ema_step_*.pt) 의 가중치를 읽는다. (모델, ckpt 에 든 기록) 을 돌려준다.

    weights = "ema" (기본) 는 EMA 사본, "train" 은 학습용 가중치 — last.pt 에만 있다 (ema_step_*.pt 에는 EMA 사본뿐이다).
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    key = {"ema": "ema", "train": "model"}[weights]
    if key not in ck:
        raise SystemExit(f"FATAL: {Path(ckpt_path).name} 에 학습용 가중치가 없다 — last.pt 를 쓸 것 (ema_step_*.pt 에는 EMA 사본만 있다)")
    if ck["model_cfg"].get("out_ch") != cfg.N_MAP_CH:
        raise SystemExit(f"FATAL: {ckpt_path} 는 출력 {ck['model_cfg'].get('out_ch')} 채널의 모델이다 — 8 클래스판 ({cfg.N_MAP_CH} 채널) 의 ckpt 가 아니다")
    model = build_unet(ck["model_cfg"])
    model.load_state_dict(ck[key])
    return model.to(device).eval(), {"model_cfg": ck["model_cfg"], "config": ck.get("config", {}), "step": int(ck.get("step", 0))}


def part_to_grid(part: np.ndarray, size: int = cfg.MAP_SIZE) -> np.ndarray:
    """부품 배치 (bool, 어떤 크기든) → size² 의 bool (칸의 절반 이상이 부품이면 부품)."""
    f = np.asarray(Image.fromarray(part.astype(np.uint8) * 255).resize((size, size), Image.BOX), dtype=np.float32) / 255.0
    return f >= cfg.PART_FRAC


def cond_from_part(part_grid: np.ndarray, device) -> torch.Tensor:
    """size² 의 부품 배치 → 조건 그림 (1, 4, S, S). 라벨 있음 = 판 전체."""
    size = part_grid.shape[0]
    p = torch.from_numpy(part_grid.astype(np.float32)).to(device)[None, None] * 2.0 - 1.0
    return torch.cat([p, torch.ones_like(p), make_coords(size, device)], dim=1)


def switch_table(cls: torch.Tensor, chunk: int = 64) -> np.ndarray:
    """학습 레이어의 칸별 클래스 (N, S, S) → 레이어마다의 스위치 (N, 8) — 그 결함이 있는가."""
    counts = torch.cat([class_counts(cls[i:i + chunk]) for i in range(0, cls.shape[0], chunk)])
    return (counts >= cfg.MIN_SWITCH_CELLS).cpu().numpy().astype(np.int64)


def sample_switches(table: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """학습 레이어 하나를 무작위로 골라 그 레이어의 조합을 쓴다 — 조합의 빈도가 자료와 같아진다."""
    return table[rng.integers(0, len(table), size=n)]


def _drop_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    lab, n = ndi.label(mask, structure=_CC8)
    if n == 0:
        return mask
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = size >= min_px
    keep[0] = False
    return keep[lab]


def compose_label(dec: np.ndarray, part_out: np.ndarray, refine: bool = True) -> np.ndarray:
    """칸별 클래스 (S, S: 0 결함 없음 · k + 1 = GEN_CLASSES[k]) + 부품 배치 (OUT, OUT bool) → 라벨 맵 (OUT, OUT) int8, pbf-2026.11 의 번호.

    다듬기: SE · OM 은 부품 (과 그 둘레 3 px) 밖으로 나간 화소를 되돌리고, 결함마다 30 px 에 못 미치는 조각을 지운다.
    """
    out, s = part_out.shape[0], dec.shape[0]
    ix = np.minimum(np.arange(out) * s // out, s - 1)
    up = dec[ix][:, ix]
    lab = np.where(part_out, cfg.PRINTED, cfg.POWDER).astype(np.int8)
    near_part = None
    for k, c in enumerate(cfg.GEN_CLASSES):
        m = up == k + 1
        if not m.any():
            continue
        if refine:
            if c in cfg.ON_PART_CLASSES:
                if near_part is None:
                    near_part = ndi.distance_transform_edt(~part_out) <= cfg.ON_PART_MARGIN_PX
                m = m & near_part
            m = _drop_small(m, cfg.REFINE_MIN_PX)
        lab[m] = c
    return lab
