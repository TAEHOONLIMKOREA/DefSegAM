"""단계마다의 학습 자료를 한 가지 꼴로 읽는다 (PLAN_PRETRAIN_FINETUNE §2).

    pretrain (1 단계)   DSCNN 예측의 풀 — 고른 빌드의 모든 층 (`data/dscnn_pool.py`). 사람 GT 는 학습에 쓰지 않는다
    finetune (2 단계)   사람 GT 의 풀 — 기존 GT + HBNU (`data/gt_pool.py`). DSCNN 예측은 쓰지 않는다

표본 시트의 줄로 쓸 "뺀 사람 GT 의 부품 배치" (v9 의 fold 0 의 검증 몫 65 장) 는 두 단계가 같은 것을 읽는다 — 두 단계의 시트를 같은 배치에서 견주려는 것이다.
1 단계는 그 레이어의 부품 배치와 진짜 맵을 **시트에만** 쓴다 (학습하지 않는다).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import config_pretrain_finetune as cfg
from .dscnn_pool import DscnnPool
from .gt_pool import GtPool

QUICK_LIMIT = 24                     # --quick 일 때 학습에 쓰는 레이어의 수


@dataclass
class StageData:
    stage: str
    train: np.ndarray                # 학습 레이어 — 넓이 비율 (N, N_POOL_CH, S, S) 이거나 한 바이트 (N, S, S). `data/maps.MapBatcher` 가 둘 다 받는다
    layers: list                     # 학습 레이어의 기록 (key · data · source · px)
    held_frac: np.ndarray            # 뺀 사람 GT (넓이 비율) — 표본 시트 · 점검용
    held_layers: list
    info: dict = field(default_factory=dict)     # run.json 에 적는 요약

    @property
    def human(self) -> np.ndarray:
        """학습 레이어가 사람 GT 인가 (N,) bool."""
        return np.array([m["data"] in cfg.GT_ROOTS for m in self.layers])


def load_stage(stage: str, holdout: str = cfg.DEFAULT_HOLDOUT, log=None, quick: bool = False, dscnn_classes=None, builds=None) -> StageData:
    if stage not in cfg.STAGES:
        raise ValueError(f"FATAL: stage 는 {list(cfg.STAGES)} 가운데 하나다: {stage!r}")
    limit = QUICK_LIMIT if quick else 0
    if stage == cfg.STAGE_PRETRAIN:
        pool = DscnnPool(log=log, limit=limit, classes=dscnn_classes, builds=builds)
        gt = GtPool(holdout="f0")                # 시트의 줄로만 쓴다 — 1 단계는 사람 GT 를 학습하지 않는다
        st = pool.stats()
        info = {"stage": stage, "data": "dscnn", "train": st, "held_for_sheet": len(gt.held_layers)}
        return StageData(stage, pool.packed, pool.layers, gt.held_frac, gt.held_layers, info)
    gt = GtPool(holdout=holdout, log=log, limit=limit)
    info = {"stage": stage, "data": "gt", **gt.stats()}
    return StageData(stage, gt.frac, gt.layers, gt.held_frac, gt.held_layers, info)
