"""결함 맵 생성 모델 — **DSCNN 예측 전부로 먼저 학습한 뒤 사람 GT 로 이어 학습** 하는 판의 설정 (PLAN_PRETRAIN_FINETUNE.md).

부품 배치 → 결함 여덟 종류의 맵. 모델 · 확산 과정 · 맵의 형식은 `experiments/generators/gen_label/all_8_defects/` 와 같고 (그 폴더를 복사해 고쳤다),
달라진 것은 **학습을 두 단계로 나눈 것** 이다 (2026-12-13 사용자 결정 — "DSCNN 의 모든 pseudo label 을 먼저 학습한 후에 GT 를 추가학습"):

    1 단계 (pretrain)   ORNL 빌드의 DSCNN 예측 (사람이 칠한 것이 아니라 모델의 출력 — 의사 라벨) 의 **모든 층**. 부품 배치는 CAD
    2 단계 (finetune)   사람 GT (기존 GT + HBNU) 의 라벨 맵. 1 단계의 가중치에서 출발한다

`all_8_defects` 는 DSCNN 예측 가운데 SE 가 나온 44 층만, 사람 GT 와 한 풀에 섞어 한 번에 학습했다 (그 층의 Spatter 는 받지 않았다).

의존은 `common` 과 같은 묶음의 규칙 폴더 (`gen_label/rules` — 그리기 코드만) 다. 버전 폴더 (v1 – v9) · `gen_photo/*` · `gen_label/only_se_rs` · `gen_label/all_8_defects` 를 임포트하지 않는다.
DSCNN 예측은 한 군데에서만 읽는다 — `data/dscnn_pool.py`.

"정함" 이라고 적은 값은 Claude 가 고른 것이다 (사용자가 정한 것이 아니다 — PLAN_PRETRAIN_FINETUNE.md §8 에 모았다).
`all_8_defects` 에서 그대로 가져온 값은 "(all_8_defects 와 같다)" 로 적었다 — 그 근거는 `experiments/generators/gen_label/all_8_defects/PLAN_LABELMAP_C8.md`.
"""
from __future__ import annotations

from pathlib import Path

from .....common.config import CACHE_DIR, CHECKPOINT_DIR, PROJECT_ROOT

HERE = Path(__file__).resolve().parent
NAME = "gen_label_dscnn_pretrain_gt_finetune"     # 산출물 폴더의 이름 (cache · checkpoints · logs 아래 — 폴더 이름 그대로다. 그림은 이 폴더의 figures/)
FOLDER = "experiments/generators/gen_label/dscnn_pretrain_gt_finetune"      # repo 안에서의 자리 (git 의 dirty 확인이 쓴다)

# ── 레이블 체계 (pbf-2026.11) ─────────────────────────────────────────────
SCHEMA_VERSION = "pbf-2026.11"
CLASS_KEYS = ["powder", "printed", "incomplete_spreading", "powder_slumping", "recoater_streaking", "recoater_hopping",
              "super_elevation", "spatter", "over_melting", "debris"]
CLASS_ABBRS = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
N_CLASSES = len(CLASS_ABBRS)
IGNORE_INDEX = -1                    # 미레이블
POWDER, PRINTED, IS, PS, RS, RH, SE, SP, OM, DB = range(N_CLASSES)

# ── 모델이 그리는 것 (all_8_defects 와 같다) ───────────────────────────────
# 만든 라벨 맵의 클래스는 열이다: 정상 둘 (Powder · Printed — 부품 배치에서 그대로 온다) + 결함 여덟.
GEN_CLASSES = (IS, PS, RS, RH, SE, SP, OM, DB)       # 맵의 채널 k + 1 = GEN_CLASSES[k]. 채널 0 = 결함 없음
GEN_ABBRS = tuple(CLASS_ABBRS[c] for c in GEN_CLASSES)
N_GEN = len(GEN_CLASSES)
N_MAP_CH = 1 + N_GEN                 # 결함 없음 + 결함 여덟
ON_PART_CLASSES = (SE, OM)           # 부품 위에 놓이는 결함 — 이 칸은 부품 자리로 친다
ON_PART_CH = tuple(GEN_CLASSES.index(c) + 1 for c in ON_PART_CLASSES)     # 맵의 채널 번호

# ── 학습의 단계 (2026-12-13 사용자 결정) ───────────────────────────────────
STAGE_PRETRAIN, STAGE_FINETUNE = "pretrain", "finetune"
STAGES = (STAGE_PRETRAIN, STAGE_FINETUNE)

# ── 2 단계의 자료 — 사람 GT 의 라벨 맵 (사진은 읽지 않는다) ─────────────────
GT_ROOTS = {
    "legacy": PROJECT_ROOT / "Data" / "ORNL" / f"DSCNN_Dataset_{SCHEMA_VERSION}",     # 기존 (ORNL) 사람 GT 125 레이어
    "hbnu": PROJECT_ROOT / "Data" / "HBNU" / f"HBNU_Dataset_{SCHEMA_VERSION}",        # HBNU 사람 GT 199 레이어
}
GT_EXPECTED = {"legacy": 125, "hbnu": 199}
GT_NAMES = tuple(GT_ROOTS)

# 보지 않을 레이어 (all_8_defects 와 같다) — v9 의 fold 0 의 검증 몫 65 장. 1 단계는 사람 GT 를 아예 읽지 않는다
HOLDOUT_FILE = HERE / "splits" / "holdout_f0_v1.json"
HOLDOUTS = {
    "f0": {"legacy": 103, "hbnu": 156},      # 기본 — 259 장 (풀에 드는 것은 254 장) 으로 학습
    "none": {"legacy": 125, "hbnu": 199},    # 아무것도 빼지 않는다 (배포용. 이 모델이 만든 것은 fold 0 의 판정에 쓸 수 없다)
}
DEFAULT_HOLDOUT = "f0"

# ── 1 단계의 자료 — ORNL 빌드의 DSCNN 예측, 모든 층 ─────────────────────────
# 사람이 칠한 것이 아니라 모델 (DSCNN) 의 출력이다. HDF5 의 `slices/segmentation_results` (12-class) 를 읽는다. 부품 배치는 CAD (`slices/part_ids > 0`).
DSCNN_POOL_BUILDS = ("B1", "B2", "B3", "B4", "B5")      # 풀에 넣는 빌드 — 다섯 다 (17,582 층)
# 학습에 쓰는 빌드의 기본 (정함): B1 은 저장소의 비교용 빌드라 뺀다 (v1 – v4 의 Stage 1 · v9 의 S1 · 다른 두 결함 맵 모델과 같은 규칙). `--builds` 로 바꾼다 (풀은 다시 만들지 않는다)
DSCNN_BUILDS_DEFAULT = ("B2", "B3", "B4", "B5")
# ORNL 12-class → pbf-2026.11 (`experiments/segmentation/v9_staged/config_v9.ORNL12_TO_NEW` 를 옮겨 적은 것 — all_8_defects 와 같다). -1 = 미레이블로 둔다
#   0 Powder → 0 · 1 Printed → 1 · 2 Recoater Hopping → RH · 3 Recoater Streaking → RS · 6 Debris → DB · 7 Super-Elevation → SE · 8 Spatter → SP · 10 Over Melting → OM
#   4 Incomplete Spreading: 새 체계의 IS / PS 를 가를 수 없다.  5 Swelling: 거의 모든 층에 조금씩 나와 SE 로 읽기에는 불확실하다.
#   9 Misprint · 11 Under Melting: 새 체계에 대응이 없다
ORNL12_TO_NEW: dict[int, int] = {0: 0, 1: 1, 2: 5, 3: 4, 4: -1, 5: -1, 6: 9, 7: 6, 8: 7, 9: -1, 10: 8, 11: -1}
DSCNN_MAPPED = tuple(c for c in GEN_CLASSES if c in set(ORNL12_TO_NEW.values()))      # DSCNN 예측에서 올 수 있는 결함 — RS · RH · SE · SP · OM · DB (IS · PS 는 오지 않는다)
# 1 단계에서 받아들이는 결함: **대응되는 것 전부 — Spatter 까지** (2026-12-13 사용자: "DSCNN 의 모든 pseudo label". all_8_defects 는 Spatter 를 뺐다).
# 여기에 없는 결함의 칸은 "결함 없음" 으로 읽는다. `--dscnn-classes` 로 바꾼다 (풀은 다시 만들지 않는다)
DSCNN_CLASSES_DEFAULT = DSCNN_MAPPED
DSCNN_MIN_VALID_FRAC = 0.5           # 라벨 있는 화소가 이 비율에 못 미치는 층은 풀에 넣지 않는다 (빌드의 맨 앞 · 맨 뒤의 예측이 없는 층)

# ── 부품 배치를 라벨에서 얻는 규칙 — 사람 GT (CAD 가 없다). all_8_defects 와 같다 ──
PART_CLASSES = (PRINTED,) + ON_PART_CLASSES  # 부품 자리의 바탕 — Printed ∪ SE ∪ OM
HOLE_POWDER_MAX = 0.05               # 부품 영역에 난 구멍은 분말이 거의 없는 것만 메운다 (속이 빈 단면이 많다)
# 부품을 가로지르는 결함 — 양쪽 이 거리 안에 부품이 있는 결함 화소는 부품 자리로 친다 (1036² 기준 px). "v" = 위 · 아래, "h" = 왼쪽 · 오른쪽, "both" = 네 방향 모두
GAP_PX = 12
GAP_RULES = {RS: "v", RH: "h", IS: "both", PS: "both", SP: "both", DB: "both"}
MIN_VALID_FRAC = 0.5                 # 라벨 있는 화소가 이 비율에 못 미치는 레이어는 풀에 넣지 않는다 (324 장 가운데 5 장)

# ── 해상도 (all_8_defects 와 같다) ────────────────────────────────────────
MAP_SIZE = 512                       # 모델이 그리는 격자
OUT_SIZE = 1036                      # 저장하는 맵의 크기 (분할 모델 · 사진 모델이 쓰는 격자)
# 원본 → 512² 로 줄일 때: 칸마다 그 클래스가 덮은 넓이의 비율을 구하고, 이 값 이상이면 그 클래스로 친다 (여러 클래스가 넘으면 가장 넓게 덮은 것)
CELL_FRAC = 0.35
PART_FRAC = 0.5
VALID_FRAC = 0.5
MIN_SWITCH_CELLS = 4                 # 한 장에 이만큼의 칸이 있어야 그 결함이 "있다" 고 스위치를 켠다

# ── 라벨 풀 — 단계마다 하나 ────────────────────────────────────────────────
POOL_DIR = CACHE_DIR / NAME / "pool"
# 사람 GT 의 풀: 칸의 넓이 비율 (uint8 0 – 255) 의 그림 — 채널 0 … N_GEN − 1 = GEN_CLASSES 의 순서대로 결함, 그 뒤에 부품 자리 · 라벨 있음 (all_8_defects 의 풀과 같은 형식)
F_PART, F_VALID = N_GEN, N_GEN + 1
N_POOL_CH = N_GEN + 2
GT_POOL_VERSION = 1
GT_POOL_FILE = POOL_DIR / f"gt_pool_v{GT_POOL_VERSION}_s{MAP_SIZE}.npz"
GT_POOL_META = POOL_DIR / f"gt_pool_v{GT_POOL_VERSION}_s{MAP_SIZE}.json"
# DSCNN 예측의 풀: 층이 만 칠천 장이라 넓이 비율을 채널마다 두지 않고 **칸마다 한 바이트** 로 줄여 둔다 (정함 — 비율로 두면 46 GB, 이 형식은 4.6 GB):
#   아래 4 비트 = 칸의 결함 (0 결함 없음 · k + 1 = GEN_CLASSES[k] — 문턱 CELL_FRAC 을 넘은 것 가운데 가장 넓게 덮은 것), 0x10 = 부품 자리 (CAD), 0x20 = 라벨 있음.
#   학습 묶음을 만들 때 이것을 0 / 1 의 그림으로 풀어 사람 GT 의 풀과 같은 길 (증강 → 문턱) 로 보낸다 — 증강을 걸지 않으면 넓이 비율로 둔 것과 결과가 같다
P_CLS_MASK, P_PART, P_VALID = 0x0F, 0x10, 0x20
DSCNN_POOL_VERSION = 1
DSCNN_POOL_FILE = POOL_DIR / f"dscnn_pool_v{DSCNN_POOL_VERSION}_s{MAP_SIZE}.npy"             # (N, 512, 512) uint8 — 압축하지 않는다 (일부만 읽을 수 있게)
DSCNN_POOL_STATS = POOL_DIR / f"dscnn_pool_v{DSCNN_POOL_VERSION}_s{MAP_SIZE}_layers.npz"     # 층마다의 기록 (빌드 · 층 · 클래스별 화소 수 …)
DSCNN_POOL_META = POOL_DIR / f"dscnn_pool_v{DSCNN_POOL_VERSION}_s{MAP_SIZE}.json"

# ── 모델 (all_8_defects 와 같은 U-Net — ckpt 를 서로 읽을 수 있다) ──────────
COND_CH = 4                          # 부품 배치 · 라벨 있음 · 세로 좌표 · 가로 좌표
MODEL_IN_CH = N_MAP_CH + COND_CH     # 13
BASE_CH = 32
CH_MULT = (1, 2, 4, 4, 8, 8)         # 512 → 256 → 128 → 64 → 32 → 16 에서 채널 32 · 64 · 128 · 128 · 256 · 256
N_RES_BLOCKS = 1
ATTN_RESOLUTIONS = (32, 16)
ATTN_HEADS = 4
DROPOUT = 0.1
SW_OFF, SW_ON, SW_UNKNOWN = 0, 1, 2  # 결함 종류의 스위치 값

# ── 확산 과정 (all_8_defects 와 같다) ─────────────────────────────────────
T_STEPS = 1000                       # cosine 일정, v-prediction
MIN_SNR_GAMMA = 5.0
COND_DROP = 0.15                     # 스위치를 "모름" 으로 바꾸는 비율 (guidance 용) — 여덟 개를 한꺼번에 뗀다
DEFECT_LOSS_WEIGHT = 0.0             # 결함 칸의 손실 가중 — 쓰지 않는다
SAMPLE_STEPS = 50                    # 맵을 만들 때의 단계 수 (DDIM)
SAMPLE_CFG = 2.0                     # guidance 배율 (학습 중의 표본 시트가 쓰는 값. all_8_defects 의 점검에서는 4 가 가장 고르게 맞았다)

# ── 학습 — 단계마다의 기본값 (정함) ────────────────────────────────────────
# 두 단계 모두 all_8_defects 의 풀런과 같은 설정이다 (30,000 step · lr 1e-4 · EMA 0.9999). 2 단계를 그 풀런과 같게 둔 까닭:
# 달라지는 것을 "출발 가중치 (와 학습 자료에서 DSCNN 의 SE 층 44 장이 빠진 것)" 로 좁혀 견주려는 것이다. 2,500 step 마다의 EMA 사본을 지우지 않으므로
# 1 단계에서 배운 것이 2 단계의 뒤쪽에서 지워졌다면 앞쪽의 사본을 쓴다 (표본 시트를 보고 고른다).
STAGE_DEFAULTS = {
    STAGE_PRETRAIN: {"run_name": f"pretrain_dscnn_all_s{MAP_SIZE}", "steps": 30_000, "lr": 1e-4, "warmup": 500, "sample_every": 2500, "keep_every": 2500},
    STAGE_FINETUNE: {"run_name": f"finetune_gt_s{MAP_SIZE}", "steps": 30_000, "lr": 1e-4, "warmup": 500, "sample_every": 2500, "keep_every": 2500},
}
SCRATCH_RUN_NAME = f"scratch_gt_s{MAP_SIZE}"     # 견줄 실행 — 2 단계와 같은 자료 · 설정으로, 1 단계의 가중치 없이 처음부터 (`--stage finetune --init none`)
BATCH_SIZE = 8                       # GPU 당
USE_AMP = True                       # bfloat16 autocast
WEIGHT_DECAY = 0.0
GRAD_CLIP_NORM = 1.0
EMA_DECAY = 0.9999
LOG_EVERY = 50
SAVE_EVERY = 500
SEED = 42

# 증강 — 부품 배치와 결함 맵에 똑같이 건다 (두 단계 모두. all_8_defects 와 같다). 90° 회전은 쓰지 않는다 (RS 는 가로 줄 · RH 는 세로 줄이다)
AUG_FLIP_LR = 0.5
AUG_FLIP_UD = 0.5
AUG_SHIFT = 0.10                     # 평행 이동 ± (판의 변의 비율)
AUG_SCALE = (0.85, 1.15)

# ── 맵을 다듬는 규칙 (all_8_defects 와 같다) ───────────────────────────────
REFINE_MIN_PX = 30                   # 이보다 작은 조각은 지운다 (1036² 기준)
ON_PART_MARGIN_PX = 3                # SE · OM 은 부품 위의 결함이다 — 부품에서 이보다 멀리 나간 화소는 부품 배치의 값으로 되돌린다

# ── 표본 시트 · 암기 점검 ─────────────────────────────────────────────────
# 앞의 아홉 줄 (뺀 사람 GT 의 배치 6 + ORNL 의 CAD 배치 3) 은 all_8_defects 의 시트와 같은 레이어 · 같은 순서 · 같은 처음 잡음이다 — 두 모델의 시트를 줄끼리 견줄 수 있다.
PREVIEW_HELD = 6                     # 학습에서 뺀 사람 GT 의 부품 배치 (진짜 맵과 나란히 본다) — 기존 GT · HBNU 반씩, 여덟 종류가 고루 보이게 고른다
PREVIEW_MIN_PX = 200                 # 시트의 줄을 고를 때 "그 결함이 있는 레이어" 로 치는 화소 수 (1036² 기준)
PREVIEW_CAD = (("B1", 150), ("B3", 300), ("B5", 450))   # ORNL 의 CAD 배치 (배경 캐시의 빌드 · 순번) — 캐시가 없으면 건너뛴다
PREVIEW_DSCNN_AT = 0.5               # 1 단계의 시트에 더하는 줄 — 빌드마다 한 층 (그 빌드의 층 가운데 이 자리의 것. 학습에 쓴 층이다), DSCNN 의 라벨 맵과 나란히 본다 (정함)
CANVAS_ROOT = CACHE_DIR / f"ornl_canvas_sz{OUT_SIZE}"     # `<빌드>/part_mask.npy` (CAD) 만 읽는다
NEAR_SIZE = 128                      # 암기 점검에서 맵을 견주는 격자
NEAR_COPY_IOU = 0.8                  # 가장 닮은 학습 맵과의 결함 겹침이 이 값을 넘으면 베낀 것으로 센다
NEAR_CHUNK = 2048                    # 암기 점검에서 학습 맵을 한 번에 견주는 수 (1 단계는 학습 맵이 만 장을 넘는다)

# 그림의 색 — 결함은 레이블 체계 (classes.json) 의 색, 바탕은 어둡게 (분말) · 밝은 회색 (부품)
COLORS = {"powder": (38, 38, 38), "part": (175, 175, 175), "invalid": (84, 52, 112),
          "IS": (236, 112, 170), "PS": (150, 82, 222), "RS": (232, 52, 52), "RH": (246, 206, 32),
          "SE": (0, 196, 222), "SP": (255, 0, 255), "OM": (24, 168, 92), "DB": (255, 136, 0)}

# 그림 · 점검은 이 폴더 안에 쌓인다 — experiments/generators/gen_label/dscnn_pretrain_gt_finetune/figures/<run 이름 | 점검 이름>/
FIGURE_DIR = HERE / "figures"


def ckpt_dir(run_name: str) -> Path:
    return CHECKPOINT_DIR / NAME / run_name


def fig_dir(run_name: str) -> Path:
    return FIGURE_DIR / run_name
