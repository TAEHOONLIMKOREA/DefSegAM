"""sj_V3 설정 — "본 적 없는 공정" 의 실험 둘 (README.md). sj_V1 (과 v6 · v7 · v9) 에 더하는 값만 둔다.

기준선 J (얼린 `dinov2_vitb14_reg` + DPT decoder · 가중 CE · 기존 GT + HBNU 를 섞어 fold 0 · seed 42) 에서 **하나씩만** 바꾼 실행 둘이다.
학습 스크립트는 sj_V1 의 것을 그대로 부르는 얇은 껍데기다 (`training/train.py` — 백본을 얼린 채로, 모델을 만드는 함수만 바꿔 끼운다).

  B  **얼린 백본을 ViT-L/14 로** — decoder 의 입력 채널 768 → 1024 · 꺼내는 층 (5, 11, 17, 23). 그 밖은 기준선 그대로.
         run  `vitl14_dpt_dual_sz1036_10cls_sjV3-J-frozen-s42`       fold `f0`  (v9 의 fold 0 — HBNU 43 · 기존 GT 22 레이어가 검증)
  D  **공정 보정의 측정** — 모델은 기준선 그대로 (ViT-B/14-reg). fold 0 의 HBNU 검증 공정 가운데 레이어가 둘 이상인 공정에서
     **앞쪽 한두 장을 학습으로 옮긴다** (`data/calib_split.py`). 남은 레이어에서 "그 공정을 한두 장 본 모델" 과 "본 적 없는 모델 (기준선 J)" 을 견준다.
         run  `vitb14_reg_dpt_dual_sz1036_10cls_sjV3-J-calib-s42`    fold `f0_calib`

그림 폴더: `experiments/segmentation/sj_V3_unseen_process/figures/<run>/v6/cv/<fold>/` (run 이름의 `_sjV3` 이 정한다 — sj_V1 의 `install()`).
"""
from __future__ import annotations

from pathlib import Path

from ..v6_diva import config_v6 as v6cfg

VERSION = "sjV3"
PACKAGE_DIR = Path(__file__).resolve().parent                 # experiments/segmentation/sj_V3_unseen_process
FIGURE_DIR = PACKAGE_DIR / "figures"
SPLIT_DIR = PACKAGE_DIR / "splits"

# ── B: 백본 ──
BACKBONE = "dinov2_vitl14"     # 2026-12-20 사용자: "ViT-L 로 구현하고 스모크 뒤 정식 실행". register 없는 판 — torch hub 캐시에 있는 것이고
                               # 선형 탐침에서 register 의 유무에 차이가 없었다 (README §2). register 있는 판 (1.2 GB 내려받기) 을 쓰지 않은 것은 Claude 가 정했다 (확인 전)
BASELINE_BACKBONE = v6cfg.DINO_BACKBONE                       # dinov2_vitb14_reg — 기준선 J (D 는 이 백본 그대로)
# decoder 로 꺼내는 block (0 부터 센다). 12 block 은 v6 의 값 (2, 5, 8, 11), 24 block 은 같은 간격 — DPT 가 ViT-L 에 쓰는 층이다
BACKBONE_LAYERS: dict[str, tuple[int, ...]] = {
    "dinov2_vitb14": (2, 5, 8, 11),
    "dinov2_vitb14_reg": (2, 5, 8, 11),
    "dinov2_vitl14": (5, 11, 17, 23),
    "dinov2_vitl14_reg": (5, 11, 17, 23),
}

# ── D: 공정 보정의 fold ──
CALIB_BASE_FOLD = 0                                           # v9 의 fold 0 에서 만든다 (기준선 J 가 그 fold 의 모델이다)
CALIB_FOLD = "f0_calib"                                       # ckpt · 그림 폴더의 이름 (`cv/f0_calib`)
CALIB_SPLIT = SPLIT_DIR / "joint_f0_calib_v1.json"
# 옮기는 레이어 — **그 공정에서 층 번호가 가장 앞선 것부터** (빌드가 진행되는 순서대로 라벨을 붙여 넣는 쓰임새). 값은 Claude 가 정했다 (확인 전):
CALIB_MIN_LAYERS = 2           # 검증 레이어가 이보다 적은 공정은 옮기지 않는다 (한 장뿐이면 채점할 레이어가 남지 않는다) — 본 적 없는 공정으로 남는다
CALIB_K_FEW = 1                # 레이어가 2 – 3 장인 공정: 한 장
CALIB_K_MANY = 2               # 레이어가 4 장 이상인 공정: 두 장
CALIB_MANY_MIN = 4
# 채점하는 부분집합 (분할 파일의 `subsets`): 옮긴 공정의 남은 레이어 · 옮기지 않은 (여전히 본 적 없는) 공정의 레이어 · 기존 GT 의 검증 몫
CALIB_SUBSETS = ("hbnu-seenproc", "hbnu-unseenproc", "legacy")


def layers_for(backbone: str) -> tuple[int, ...]:
    if backbone not in BACKBONE_LAYERS:
        raise SystemExit(f"FATAL: sj_V3 가 꺼내는 층을 아는 백본은 {sorted(BACKBONE_LAYERS)} 다: {backbone!r}")
    return BACKBONE_LAYERS[backbone]


def register_calib_fold() -> bool:
    """분할 파일이 있으면 v6 의 fold 표에 `f0_calib` 을 올린다 (이 프로세스 안에서만) → 올렸는가."""
    if not CALIB_SPLIT.is_file():
        return False
    v6cfg.CV_FOLDS[CALIB_FOLD] = ("list", str(CALIB_SPLIT))   # 절대 경로 — v6 의 `SPLIT_DIR / 이름` 이 이 경로 그대로가 된다
    return True
