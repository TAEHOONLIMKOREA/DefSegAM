"""sj_V2 설정 — 클래스 불균형 쪽의 손실 · 가중치를 바꾸는 실험 (README.md). sj_V1 (과 v6 · v7 · v9) 에 더하는 값만 둔다.

sj_V2 = 기준선의 **손실** 을 바꾼다: 클래스 가중치의 상한을 낮추고 (기준선 10), IoU 를 직접 겨냥하는 Lovász-Softmax 를 더하거나,
가중치 대신 어려운 화소만 고르는 OHEM 을 쓴다. 백본은 기본이 얼린 것 (기준선과 같다) — `--soma` 를 주면 sj_V1 의 SoMA 를 함께 건다.
학습 스크립트는 sj_V1 의 것을 그대로 부르는 얇은 껍데기다 (손실을 만드는 함수와 가중치의 상한만 이 프로세스 안에서 바꿔 끼운다).

run 이름: `<backbone>_dpt_dual_sz<img>_10cls_sjV2-<꼬리표>-s<seed>`      예: vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-frozen-w3-lov-s42
그림 폴더: `experiments/segmentation/sj_V2_imbalance/figures/<run>/v6/cv/<fold>/`
"""
from __future__ import annotations

from pathlib import Path

from ..v6_diva import config_v6 as v6cfg

VERSION = "sjV2"
PACKAGE_DIR = Path(__file__).resolve().parent
FIGURE_DIR = PACKAGE_DIR / "figures"

BASELINE_WEIGHT_CLIP = float(v6cfg.CLASS_WEIGHT_CLIP)     # 10 — 기준선 (v6) 의 값. 읽는 시점에 고정해 둔다
LOSS = "ce"                    # ce | ce+lovasz | ce+tversky | ohem | ohem+lovasz
# 클래스 가중치의 상한 — **기본은 기준선의 10 그대로다** (2026-12-19 에 3 에서 되돌렸다). 기준선에서 잰 곡선 (figures/recall_report/) 이
# "가중치를 줄여 덜 칠하면 결함 mIoU 는 +0.006 (HBNU) · +0.022 (기존 GT) 오르지만 재현율 · 객체 재현율이 그만큼 내려간다" 였고,
# 사용자가 재현율이 중요한 분야라는 점을 살피라고 했다. 덜 칠하는 쪽은 학습 없이 logit 보정 (τ) 으로도 고를 수 있다. `--weight-clip 3` 으로 돌릴 수는 있다.
WEIGHT_CLIP = BASELINE_WEIGHT_CLIP
LOVASZ_WEIGHT = 1.0            # CE : Lovász = 1 : 1 (Claude 가 고른 출발값 — JML 논문은 0.25 : 0.75)
OHEM_THRESH = 0.7              # mmseg · HRNet 의 예시 값
OHEM_MIN_KEPT = 100_000        # 장당. 1036² = 107 만 화소의 9%
# Tversky — 놓친 화소 (FN) 와 잘못 칠한 화소 (FP) 의 무게. 0.3 / 0.7 은 Salehi 2017 이 재현율 쪽으로 고른 값이다 (Claude 가 고른 출발값)
TVERSKY_WEIGHT = 1.0           # CE : Tversky = 1 : 1
TVERSKY_FP = 0.3
TVERSKY_FN = 0.7
TVERSKY_GAMMA = 1.0            # 1 = Tversky. 0.75 = Focal Tversky (Abraham & Khan 2019)


def loss_tag(loss: str, weight_clip: float | None, tversky_fn: float | None = None) -> str:
    """꼬리표의 손실 부분 — 가중치 (w<상한> | nw = 가중치 없음) + 손실 (lov · tv<FN 의 무게> · ohem)."""
    w = "nw" if weight_clip is None else f"w{weight_clip:g}"
    parts = [w]
    if loss.startswith("ohem"):
        parts.append("ohem")
    if loss.endswith("+lovasz"):
        parts.append("lov")
    if loss.endswith("+tversky"):
        parts.append(f"tv{(TVERSKY_FN if tversky_fn is None else tversky_fn):g}")
    return "-".join(parts)
