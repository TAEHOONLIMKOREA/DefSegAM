"""부품 배치 + 조건 → 결함 맵 (PLAN_PRETRAIN_FINETUNE §4). `experiments/generators/gen_label/all_8_defects/sampling/draw.py` 를 복사한 것이다 —
그리는 법 · 규칙을 참고하는 법 · 라벨 맵으로 옮기는 법이 그쪽과 같다 (두 단계의 모델이 같은 코드로 그린다). 달라진 것은 스위치의 빈도표를 토막마다 세는 것뿐이다 (1 단계의 학습 맵이 만 장을 넘는다).

    조건 그림      `cond_from_part`  — 부품 배치 (CAD 든 라벨에서 뽑은 것이든) 를 512² 로 줄여 모델의 조건으로
    스위치         `switch_table` · `sample_switches`  — 넣을 결함 종류를 그 단계의 학습 자료에 나오는 조합 · 빈도대로 고른다
                   (1 단계 = DSCNN 예측의 층, 2 단계 = 사람 GT 의 레이어)
    그리기         `models.diffusion.sample_maps` → `decode`
    규칙           `rule_masks` · `apply_rules` · `draw_maps(use_rules=True)`  — 결함 생성 규칙 (`gen_label/rules`) 을 참고해 그린다:
                   그릴 때는 결함마다 놓일 수 있는 칸 (자리) 밖에서 그 결함을 끄고, 그린 뒤에는 SE · OM 을 부품마다 같은 쪽으로 뒤집고 RS 줄을 잇고 IS · PS 를 넓은 영역 한두 군데로 모아 판의 40% · 20% 이상이 되게 (규모는 켠 결함에만) 판 가장자리에서 굽은 경계로 들어오는 모양으로 놓는다. 기본은 끔
    라벨 맵으로     `compose_label`  — 512² 의 결함을 1036² 로 늘려 부품 배치 위에 얹고 다듬는다 (pbf-2026.11 의 번호)

만든 라벨 맵의 클래스는 열이다: Powder (0) · Printed (1) — 부품 배치에서 그대로 — 와 결함 여덟 (2 – 9).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from ...rules import apply as rules          # gen_label/rules — 결함 생성 규칙 (gen_label 의 모델들이 함께 쓴다. 모델의 코드를 임포트하지 않는 폴더다)
from .. import config_pretrain_finetune as cfg
from ..data.maps import class_counts, make_coords
from ..models.diffusion import Diffusion, decode, sample_maps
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
        raise SystemExit(f"FATAL: {ckpt_path} 는 출력 {ck['model_cfg'].get('out_ch')} 채널의 모델이다 — 결함 여덟 종류 ({cfg.N_MAP_CH} 채널) 의 ckpt 가 아니다")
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


def switch_table(cls_chunks) -> np.ndarray:
    """학습 레이어의 칸별 클래스 (토막들 — (n, S, S) 의 묶음. `MapBatcher.iter_classes()`) → 레이어마다의 스위치 (N, 8) — 그 결함이 있는가."""
    counts = torch.cat([class_counts(c) for c in cls_chunks])
    return (counts >= cfg.MIN_SWITCH_CELLS).cpu().numpy().astype(np.int64)


def sample_switches(table: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """학습 레이어 하나를 무작위로 골라 그 레이어의 조합을 쓴다 — 조합의 빈도가 자료와 같아진다."""
    return table[rng.integers(0, len(table), size=n)]


def rule_masks(part_grids, device) -> torch.Tensor:
    """부품 배치 (B, S, S bool) → 규칙이 허용하는 칸 (B, 8, S, S) bool. `sample_maps(allowed=…)` 에 준다.

    자리의 규칙이다 — SE · OM 은 부품 위 · IS · PS · SP · DB 는 분말 위 · RS · RH 는 어디든. (같은 쪽은 그린 뒤 `apply_rules` 가 맞춘다.)
    """
    return torch.from_numpy(np.stack([rules.allowed_masks(np.asarray(p, dtype=bool), cfg.GEN_ABBRS) for p in part_grids])).to(device)


def apply_rules(dec: np.ndarray, part_grid: np.ndarray, side_deg: float | None = None, sw=None, extents: dict | None = None) -> np.ndarray:
    """그린 맵 (S, S: 0 결함 없음 · k + 1 = GEN_CLASSES[k]) 을 규칙대로 다듬는다 — 자리 밖의 칸을 지우거나 다시 읽고 (SP ↔ OM),
    쪽 (side_deg) 을 주면 SE · OM 을 부품마다 뒤집어 그 쪽을 보게 하고, 끊긴 RS 줄을 잇고, IS · PS 를 넓은 영역 한두 군데로 모은 뒤 (큰 영역만 남긴다)
    판의 40% (IS) · 20% (PS) 이상이 되게 넓히고 (규모의 규칙 U2 — 스위치를 켠 결함에만. sw 를 주지 않으면 맵에 있는 IS · PS 전부에 건다)
    그 영역을 판의 가장자리에서 굽은 경계로 들어오는 모양으로 다시 놓는다 (모양의 규칙 U3 — 모델이 그린 덩어리는 어느 가장자리의 어디쯤인가만 정한다).

    sw (8,) 를 주면 다시 읽는 것은 스위치를 켠 결함으로만 한다 (부품 위에 그려진 SP 를 OM 으로 읽었더니 OM 을 끈 맵에 OM 이 생기는 일을 막는다 — 그런 칸은 지운다).
    extents (dict) 를 주면 놓인 IS · PS 의 범위 ({약어: (S, S) bool} — 영역 안의 부품까지 든 한 덩어리) 를 적어 준다 (2026-12-15. 맵은 바뀌지 않는다 —
    규칙 U4 "범위 안의 부품은 드러난다" 를 거는 쪽 (`gen_dataset`) 이 `rules.exposed_zone` 과 함께 쓴다).
    """
    on = None if sw is None else tuple(a for a, v in zip(cfg.GEN_ABBRS, np.asarray(sw)) if v)
    return rules.refine(dec, np.asarray(part_grid, dtype=bool), cfg.GEN_ABBRS, side_deg=side_deg, relabel_to=on, on=on, extents=extents)


def pick_sides(n: int, rng: np.random.Generator, side: str | float | None = "auto", data: str | None = None) -> list:
    """배치 n 개의 쪽. "auto" = 배치마다 사람 GT 의 빈도대로 (같은 쪽이 아닌 레이어를 뽑으면 None), "none" · None = 쪽의 규칙을 걸지 않는다, 숫자 = 모든 배치에 그 방향 (도).

    한 빌드의 층들에는 같은 쪽을 줘야 한다 (사람 GT 에서 쪽은 공정마다 정해져 있다) — 그럴 때는 한 번 뽑아 숫자로 넘긴다.
    """
    if side is None or side == "none":
        return [None] * n
    if side == "auto":
        return [rules.pick_side(rng, data) for _ in range(n)]
    return [float(side)] * n


@torch.no_grad()
def draw_maps(model, diff: Diffusion, part_grids: np.ndarray, sw: np.ndarray, steps: int = cfg.SAMPLE_STEPS, guidance: float = cfg.SAMPLE_CFG,
              generator: torch.Generator | None = None, amp: bool = False, use_rules: bool = False, sides: list | None = None, batch: int = 8) -> np.ndarray:
    """부품 배치 (N, S, S bool) + 스위치 (N, 8) → 칸별 클래스 (N, S, S) uint8.

    use_rules = True 면 결함 생성 규칙을 참고해 그린다: 그리는 단계마다 자리 밖의 결함을 끄고 (`rule_masks`), 다 그린 뒤 다듬는다 (`apply_rules` — 같은 쪽 · RS 줄 · IS / PS 의 영역).
    sides 는 배치마다의 쪽 (`pick_sides`) — 주지 않으면 쪽의 규칙은 걸지 않는다. use_rules = False (기본) 는 규칙 없는 그리기다.
    """
    device = next(model.parameters()).device
    sides = list(sides) if sides is not None else [None] * len(part_grids)
    out = []
    for i in range(0, len(part_grids), batch):
        parts = part_grids[i:i + batch]
        cond = torch.cat([cond_from_part(p, device) for p in parts])
        s = torch.from_numpy(np.asarray(sw[i:i + batch])).long().to(device)
        allowed = rule_masks(parts, device) if use_rules else None
        dec = decode(sample_maps(model, diff, cond, s, steps=steps, guidance=guidance, generator=generator, amp=amp, allowed=allowed)).cpu().numpy()
        if use_rules:
            dec = np.stack([apply_rules(d, p, sd, w) for d, p, sd, w in zip(dec, parts, sides[i:i + batch], np.asarray(sw[i:i + batch]))])
        out.append(dec)
    return np.concatenate(out)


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
