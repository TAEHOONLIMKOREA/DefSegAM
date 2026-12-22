"""학습 묶음 만들기 — 라벨 풀의 넓이 비율 그림에 증강을 걸고, 문턱을 넘는 칸만 그 클래스로 쳐서 모델의 입력 · 정답으로 바꾼다 (PLAN_LABELMAP_C8 §3).
`experiments/generators/gen_label/only_se_rs/data/maps.py` 를 복사해 결함 여덟 종류로 넓혔다.

풀 전체 (298 장 × 10 채널 × 512², uint8 = 781 MB) 를 GPU 에 올려 두고 묶음을 GPU 에서 만든다 — DataLoader 를 쓰지 않는다.

증강 (부품 배치와 결함 맵에 똑같이): 좌우 · 상하 뒤집기, 평행 이동 ±10%, 크기 0.85 – 1.15 배. 90° 회전은 쓰지 않는다 (RS 는 가로 줄 · RH 는 세로 줄이다).
옮겨서 판 밖에서 들어온 자리는 "라벨 없음" 이다 — 손실에서 빠지고, 조건 그림의 "라벨 있음" 채널이 그 자리를 알려 준다 (판의 가장자리에서 줄이 끊긴다고 배우지 않게).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .. import config_labelmap_c8 as cfg


def make_coords(size: int, device) -> torch.Tensor:
    """(1, 2, S, S) — 칸의 세로 · 가로 자리 (−1 … 1). 판 안의 어디인지 알려 주는 조건이다 (증강과 함께 움직이지 않는다)."""
    v = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
    yy, xx = torch.meshgrid(v, v, indexing="ij")
    return torch.stack([yy, xx])[None]


def class_counts(cls: torch.Tensor) -> torch.Tensor:
    """칸별 클래스 (B, S, S) → 결함마다의 칸 수 (B, N_GEN)."""
    flat = cls.flatten(1)
    return torch.stack([(flat == k + 1).sum(1) for k in range(cfg.N_GEN)], dim=1)


def to_targets(f: torch.Tensor, coords: torch.Tensor) -> dict:
    """넓이 비율 (B, N_POOL_CH, S, S), 0 – 1 → 모델의 정답과 조건.

    x0    (B, 9, S, S) ±1   결함 없음 + 결함 여덟 (GEN_CLASSES 의 순서) — 칸마다 하나만 켜진다
    cond  (B, 4, S, S)      부품 배치 ±1 · 라벨 있음 ±1 · 세로 좌표 · 가로 좌표
    valid (B, 1, S, S) 0/1  라벨이 있는 칸
    sw    (B, 8) 0/1        이 장에 그 결함이 있는가
    cls   (B, S, S) uint8   0 결함 없음 · k + 1 = GEN_CLASSES[k]  (그림 · 점검용)
    """
    valid = f[:, cfg.F_VALID] >= cfg.VALID_FRAC
    top, arg = f[:, :cfg.N_GEN].max(dim=1)                          # 칸을 가장 넓게 덮은 결함 (같으면 앞 번호)
    hit = (top >= cfg.CELL_FRAC) & valid
    cls = torch.where(hit, arg + 1, torch.zeros_like(arg))          # (B, S, S) long
    on_part = torch.zeros_like(hit)
    for ch in cfg.ON_PART_CH:                                       # SE · OM 은 부품 위의 결함이다
        on_part |= cls == ch
    part = ((f[:, cfg.F_PART] >= cfg.PART_FRAC) | on_part) & valid
    x0 = F.one_hot(cls, cfg.N_MAP_CH).permute(0, 3, 1, 2).float() * 2.0 - 1.0
    cond = torch.cat([torch.stack([part, valid], dim=1).float() * 2.0 - 1.0, coords.expand(f.shape[0], -1, -1, -1)], dim=1)
    sw = class_counts(cls) >= cfg.MIN_SWITCH_CELLS
    return {"x0": x0, "cond": cond, "valid": valid[:, None].float(), "sw": sw.long(), "cls": cls.to(torch.uint8), "part": part, "valid_b": valid}


def reduce_frac(frac: torch.Tensor, size: int) -> torch.Tensor:
    """풀의 격자 (512²) 를 더 작은 격자로 (스모크용) — 넓이 비율이라 평균을 내면 된다."""
    s = frac.shape[-1]
    if size == s:
        return frac
    if s % size:
        raise ValueError(f"맵 크기 {size} 가 풀의 격자 {s} 를 나누지 못한다")
    return torch.cat([F.avg_pool2d(frac[i:i + 32].float(), s // size).round().to(torch.uint8) for i in range(0, frac.shape[0], 32)])


class MapBatcher:
    def __init__(self, frac: np.ndarray, device, seed: int, size: int = cfg.MAP_SIZE):
        self.device = torch.device(device)
        self.frac = reduce_frac(torch.from_numpy(np.ascontiguousarray(frac)).to(self.device), size)     # (N, N_POOL_CH, S, S) uint8
        self.n, self.size = self.frac.shape[0], size
        self.coords = make_coords(size, self.device)
        self.g = torch.Generator(device=self.device)
        self.g.manual_seed(int(seed))

    def _rand(self, *shape):
        return torch.rand(shape, device=self.device, generator=self.g)

    def _theta(self, b: int) -> torch.Tensor:
        """증강의 변환 (나오는 칸 → 읽어 올 칸). 좌표는 −1 … 1 이라 이동 10% = 0.2."""
        s = cfg.AUG_SCALE[0] + (cfg.AUG_SCALE[1] - cfg.AUG_SCALE[0]) * self._rand(b)
        tx = (self._rand(b) * 2 - 1) * 2 * cfg.AUG_SHIFT
        ty = (self._rand(b) * 2 - 1) * 2 * cfg.AUG_SHIFT
        fx = torch.where(self._rand(b) < cfg.AUG_FLIP_LR, -1.0, 1.0)
        fy = torch.where(self._rand(b) < cfg.AUG_FLIP_UD, -1.0, 1.0)
        th = torch.zeros((b, 2, 3), device=self.device)
        th[:, 0, 0], th[:, 0, 2] = fx / s, -fx * tx / s
        th[:, 1, 1], th[:, 1, 2] = fy / s, -fy * ty / s
        return th

    def sample(self, b: int, augment: bool = True) -> dict:
        idx = torch.randint(0, self.n, (b,), device=self.device, generator=self.g)
        f = self.frac[idx].float() / 255.0
        if augment:
            grid = F.affine_grid(self._theta(b), list(f.shape), align_corners=False)
            f = F.grid_sample(f, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        out = to_targets(f, self.coords)
        out["idx"] = idx
        return out

    def all_classes(self, chunk: int = 32) -> torch.Tensor:
        """증강 없이 풀 전체의 칸별 클래스 (N, S, S) uint8 — 암기 점검 · 스위치의 빈도표가 쓴다."""
        return torch.cat([to_targets(self.frac[i:i + chunk].float() / 255.0, self.coords)["cls"] for i in range(0, self.n, chunk)])
