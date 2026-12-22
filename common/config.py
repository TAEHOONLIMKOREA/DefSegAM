"""DefSeg-AM 공통 설정 — v1·v2 공유 상수.

경로/ORNL 라벨공간/DSCNN 재매핑/backbone·decoder/입력·출력 경로 등
v1 과 v2 가 함께 쓰는 substrate. v1 전용 하이퍼파라미터(S1_*/S2_*)는
[../experiments/segmentation/v1_12cls/config.py](../experiments/segmentation/v1_12cls/config.py), v2 전용은 [../experiments/segmentation/v2_8cls/config_v2.py](../experiments/segmentation/v2_8cls/config_v2.py).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# common/config.py → DefSeg_AM/ (repo root).
# 2026-12-10 에 3DP_VPPM/ 밖으로 나와 /home/taehoon/DefSeg_AM 이 됐다 — 그 전에는 3DP_VPPM/DefSeg_AM 이었고 PROJECT_ROOT 가 부모 (3DP_VPPM/) 였다.
REPO_ROOT = Path(__file__).resolve().parents[1]
# 데이터 루트: `PROJECT_ROOT / "Data" / "ORNL" / "DSCNN_Dataset…"` · `PROJECT_ROOT / "Data" / "HBNU"`. 이제 repo 안에 있다.
# 같은 날 두 폴더를 `Data/` 하나에 모으고 이름의 `_Data` 를 뗐다 (`ORNL_Data` → `Data/ORNL`, `HBNU_Data` → `Data/HBNU`) — 그 아래 구성은 그대로다.
PROJECT_ROOT = REPO_ROOT
# 형제 프로젝트 3DP_VPPM (VPPM) 의 루트 — ORNL Co-Registered HDF5 는 그쪽에 남아 있다. 다른 자리에 있으면 환경변수 VPPM_ROOT 로 알려 준다.
# compose 는 그 `ORNL_Data` 를 /workspace/3DP_VPPM/ORNL_Data 에 read-only 로 마운트한다 (/workspace = 두 repo 의 부모와 같은 구성).
VPPM_ROOT = Path(os.environ.get("VPPM_ROOT") or REPO_ROOT.parent / "3DP_VPPM")

# === ORNL Co-Registered HDF5 (Stage 1 KD pretrain) — 3DP_VPPM 쪽에 있다 ===
ORNL_HDF5_DIR = (
    VPPM_ROOT / "ORNL_Data"
    / "Co-Registered In-Situ and Ex-Situ Dataset"
    / "[baseline] (Peregrine v2023-11)"
)
ORNL_BUILD_FILES = {
    "B1": "2021-07-13 TCR Phase 1 Build 1.hdf5",
    "B2": "2021-04-16 TCR Phase 1 Build 2.hdf5",
    "B3": "2021-04-28 TCR Phase 1 Build 3.hdf5",
    "B4": "2021-08-03 TCR Phase 1 Build 4.hdf5",
    "B5": "2021-08-23 TCR Phase 1 Build 5.hdf5",
}
# Stage 1 split: Build 1 = val, 나머지 train (seung_dscnn 와 동일하게 Build 1 을 정성 비교 build 로 유지)
ORNL_TRAIN_BUILDS = ["B2", "B3", "B4", "B5"]
ORNL_VAL_BUILDS = ["B1"]

# === DSCNN_Dataset (Stage 2 GT finetune) — repo 안의 Data/ORNL/ ===
DSCNN_ROOT = PROJECT_ROOT / "Data" / "ORNL" / "DSCNN_Dataset"

# === ORNL 12 클래스 (HDF5 slices/segmentation_results.attrs['class_names']) ===
ORNL_CLASS_NAMES = [
    "Powder",             # 0
    "Printed",            # 1
    "Recoater Hopping",   # 2
    "Recoater Streaking", # 3
    "Incomplete Spreading", # 4
    "Swelling",           # 5
    "Debris",             # 6
    "Super-Elevation",    # 7
    "Spatter",            # 8
    "Misprint",           # 9
    "Over Melting",       # 10
    "Under Melting",      # 11
]
N_CLASSES = len(ORNL_CLASS_NAMES)
IGNORE_INDEX = -1

# Powder/Printed 만 있는 layer 를 가려내기 위한 "결함" 인덱스 (PLAN §3.1)
DEFECT_CLASS_INDICES = list(range(2, N_CLASSES))  # 2..11

# === DSCNN_Dataset 재료별 native ID → ORNL 12-class 재매핑 ===
# seung_dscnn/config.py 의 MATERIAL_TO_ORNL 와 동일 (검증된 매핑, PLAN §3.2 참조).
MATERIAL_TO_ORNL: dict[str, dict[int, int]] = {
    "v2021_LPBF": {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7,
        8: -1,  # Soot
    },
    "17-4_PH_Stainless_Steel": {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7,
        8: -1,  # Soot
        9: 10,  # Excessive Melting → Over Melting
        10: -1, # Crashing
        11: 9,  # Misprint
    },
    "GammaPrint-700": {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4,
        5: 6,   # Debris
        6: 5,   # Edge Swelling → Swelling
        7: 7,
        8: 8,   # Spatter on Powder
        9: -1, 10: -1, 11: -1,
        12: 10, # Excessive Melting → Over Melting
        13: 9,  # Misprint
        14: 11, # Localized Dark Regions → Under Melting
    },
    "Inconel_718_1": {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4,
        5: 6, 6: 5, 7: 7, 8: 8,
        9: -1, 10: -1, 11: -1,
        12: 10, 13: 9, 14: 11,
    },
    "Inconel_718_2": {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4,
        5: 5, 6: 6, 7: 7, 8: -1,
        9: 10, 10: -1, 11: 9,
    },
    "Maraging_Steel": {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4,
        5: 5, 6: 6, 7: 7,
        8: -1,  # Soot
        9: 9,   # Misprint
    },
}

# === Stage 2 학습 소스 (seung_dscnn 와 동일; LPBF 만, EBPBF/BJ 제외) ===
DSCNN_TRAIN_SOURCES = [
    {
        "name": "v2021_LPBF",
        "root": DSCNN_ROOT / "Peregrine Dataset v2021-03" / "Laser Powder Bed Fusion",
        "mapping_key": "v2021_LPBF",
    },
    {
        "name": "v2022_17-4PH",
        "root": DSCNN_ROOT / "Peregrine Dataset v2022-10.1/Laser_Powder_Bed_Fusion/EOS_M290/17-4_PH_Stainless_Steel/training",
        "mapping_key": "17-4_PH_Stainless_Steel",
    },
    {
        "name": "v2022_GammaPrint",
        "root": DSCNN_ROOT / "Peregrine Dataset v2022-10.1/Laser_Powder_Bed_Fusion/EOS_M290/GammaPrint-700/training",
        "mapping_key": "GammaPrint-700",
    },
    {
        "name": "v2022_Inc718_1",
        "root": DSCNN_ROOT / "Peregrine Dataset v2022-10.1/Laser_Powder_Bed_Fusion/EOS_M290/Inconel_718_1/training",
        "mapping_key": "Inconel_718_1",
    },
    {
        "name": "v2022_Inc718_2",
        "root": DSCNN_ROOT / "Peregrine Dataset v2022-10.1/Laser_Powder_Bed_Fusion/EOS_M290/Inconel_718_2/training",
        "mapping_key": "Inconel_718_2",
    },
    {
        "name": "v2022_Maraging",
        "root": DSCNN_ROOT / "Peregrine Dataset v2022-10.1/Laser_Powder_Bed_Fusion/AddUp_FormUp_350/Maraging_Steel/training",
        "mapping_key": "Maraging_Steel",
    },
]

# === Backbone / Decoder ===
DINO_BACKBONE = "dinov2_vits14"  # embed_dim=384, patch=14, 12 blocks
INTERMEDIATE_LAYERS = (2, 5, 8, 11)  # 0-based, 즉 3/6/9/12 번째 block (DPT 4-stage 입력)
DECODER_CHANNELS = 256

# === 입력 ===
IMG_SIZE = 1036  # = 74 patches × 14 (DINOv2 patch_size)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# === Layer 필터링 (Stage 1, PLAN §3.1) ===
ORNL_LAYER_LO_FRAC = 0.05  # 빌드 안쪽 5%
ORNL_LAYER_HI_FRAC = 0.95  # ~ 95%
# "Powder/Printed only" layer 제외 — defect mask 합이 이 이하면 drop
DEFECT_PIXEL_MIN = 1  # 결함 픽셀이 단 1개라도 있으면 keep (정확히 0인 것만 drop)

# === 추론/시각화 ===
N_INFER_LAYERS = 12  # ORNL 비교 추론 시 균등 추출할 layer 개수
NUM_WORKERS = 4

# === 출력 경로 (v1·v2 공유; run-name 으로 구분) ===
# common/config.py → DefSeg_AM/
OUTPUT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
CACHE_DIR = OUTPUT_DIR / "cache"

# === 그림 · 결과 표의 자리 (2026-12-11 부터) ===
# 루트의 figures/ 는 없다. 그림은 **그것을 만든 실험의 폴더 안** 에 쌓인다 — experiments/<묶음>/<실험>/figures/….
#   run 의 그림 · 채점        experiments/segmentation/v7_aug/figures/<run 이름>/…   (run 이름의 `_v7` 이 실험을 정한다 — run_figure_dir)
#   그 실험의 비교 · 점검      experiments/segmentation/v7_aug/figures/compare/…      (experiment_figure_dir)
#   여러 버전을 함께 놓은 비교  experiments/segmentation/figures/…                      (루트 scripts/ 가 만든다 — SEGMENTATION_FIGURE_DIR)
#   어느 생성 모델의 것도 아닌 것 experiments/generators/figures/…                     (규칙 기반 시제품 — GENERATORS_FIGURE_DIR)
# 그래서 여기에는 `FIGURE_DIR` 이 없다 — 실험마다 자기 설정에 자기 폴더를 적는다. 옛 자리와의 대응은 CLAUDE.md §6.
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
_SEGMENTATION_EXPERIMENTS = ("v1_12cls", "v2_8cls", "v3_10cls", "v4_11cls", "v5_gtonly", "v6_diva", "v7_aug", "v8_norm", "v9_staged", "dscnn")
# 생성 모델은 2026-12-13 부터 묶음이 한 겹 더 있다 — experiments/generators/<묶음>/<실험>/ (이름은 "<묶음>/<실험>" 으로 적는다).
#   gen_photo/only_ornl_gt   결함 맵 → 사진, 기존 (ORNL) GT 만 학습한 판      (옛 gen_photo — 산출물 폴더는 genaug)
#   gen_photo/ornl_hbnu_gt   결함 맵 → 사진, HBNU GT 까지 학습한 판            (옛 gen_photo_hbnu)
#   gen_label/only_se_rs     부품 배치 → 결함 맵, 결함은 SE · RS 만            (옛 gen_labelmap)
#   gen_label/all_8_defects  부품 배치 → 결함 맵, 결함 여덟 종류 전부          (옛 gen_labelmap_c8)
_GENERATOR_EXPERIMENTS = ("gen_photo/only_ornl_gt", "gen_photo/ornl_hbnu_gt", "gen_label/only_se_rs", "gen_label/all_8_defects")
EXPERIMENT_DIRS = {
    **{name: EXPERIMENTS_DIR / "segmentation" / name for name in _SEGMENTATION_EXPERIMENTS},
    **{name: EXPERIMENTS_DIR / "generators" / name for name in _GENERATOR_EXPERIMENTS},
}
SEGMENTATION_FIGURE_DIR = EXPERIMENTS_DIR / "segmentation" / "figures"
GENERATORS_FIGURE_DIR = EXPERIMENTS_DIR / "generators" / "figures"
_RUN_VERSION_RE = re.compile(r"_v([1-9])(?![0-9A-Za-z])")          # `…_10cls_v7-N-s42` 의 `_v7`
_VERSION_EXPERIMENT = {int(name[1]): name for name in _SEGMENTATION_EXPERIMENTS if name[0] == "v"}


def experiment_figure_dir(experiment: str) -> Path:
    """실험 (폴더 이름 — `v6_diva`, `dscnn`, 생성 모델은 `gen_photo/only_ornl_gt` 처럼 묶음까지) 의 그림 폴더."""
    return EXPERIMENT_DIRS[experiment] / "figures"


def experiment_of_run(run_name: str) -> str:
    """run 이름 → 그 run 을 만든 실험의 폴더 이름. `…_10cls_v7-N-s42` → `v7_aug`, `dscnn_native_…` → `dscnn`.

    v6 의 학습 · 채점 코드를 v7 · v8 · v9 가 `--run-name` 으로 부르므로, 그림의 자리는 코드가 아니라 run 이름이 정한다.
    """
    if run_name.startswith("dscnn_"):
        return "dscnn"
    found = _RUN_VERSION_RE.findall(run_name)
    if found:
        return _VERSION_EXPERIMENT[int(found[-1])]
    raise ValueError(f"run 이름 {run_name!r} 에서 실험을 알 수 없다 — `_v<N>` 이 없다 (v1 의 run 은 v1 의 설정이 자기 폴더를 쓴다)")


def run_figure_dir(run_name: str) -> Path:
    """run 의 그림 폴더 — experiments/<묶음>/<실험>/figures/<run 이름>."""
    return experiment_figure_dir(experiment_of_run(run_name)) / run_name
