"""결함 맵 생성 모델 (8 클래스판) 의 설정 (PLAN_LABELMAP_C8.md) — 부품 배치 → 결함 여덟 종류의 맵.

`experiments/generators/gen_label/only_se_rs/` (결함을 RS · SE 둘만 그린다) 를 복사해 여덟 종류 전부로 넓힌 것이다 (2026-12-03 사용자 요청).
의존은 `common` 뿐이다. 버전 폴더 (v1 – v9) · `experiments/generators/gen_photo/only_ornl_gt/` · `experiments/generators/gen_label/only_se_rs/` 를 임포트하지 않는다.
DSCNN 예측은 한 군데에서만 읽는다 — SE 가 나온 층의 라벨 맵을 학습 자료에 더하는 `data/dscnn_se.py`.

"정함" 이라고 적은 값은 Claude 가 고른 것이다 (사용자가 정한 것이 아니다). 근거가 되는 측정은 PLAN_LABELMAP_C8.md 의 §2 에 있다.
`gen_label/only_se_rs` 에서 그대로 가져온 값은 "(gen_label/only_se_rs 와 같다)" 로 적었다 — 그 근거는 `experiments/generators/gen_label/only_se_rs/PLAN_LABELMAP.md`.
"""
from __future__ import annotations

from pathlib import Path

from .....common.config import CACHE_DIR, CHECKPOINT_DIR, PROJECT_ROOT

HERE = Path(__file__).resolve().parent
NAME = "gen_labelmap_c8"             # 산출물 폴더의 이름 (cache · checkpoints · logs 아래. 그림은 이 폴더의 figures/ — FIGURE_DIR)

# ── 레이블 체계 (pbf-2026.11) ─────────────────────────────────────────────
SCHEMA_VERSION = "pbf-2026.11"
CLASS_KEYS = ["powder", "printed", "incomplete_spreading", "powder_slumping", "recoater_streaking", "recoater_hopping",
              "super_elevation", "spatter", "over_melting", "debris"]
CLASS_ABBRS = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
N_CLASSES = len(CLASS_ABBRS)
IGNORE_INDEX = -1                    # 미레이블
POWDER, PRINTED, IS, PS, RS, RH, SE, SP, OM, DB = range(N_CLASSES)

# ── 모델이 그리는 것 (2026-12-03 사용자 요청: 8 개 클래스의 맵을 전부) ─────
# 만든 라벨 맵의 클래스는 열이다: 정상 둘 (Powder · Printed — 부품 배치에서 그대로 온다) + 결함 여덟.
GEN_CLASSES = (IS, PS, RS, RH, SE, SP, OM, DB)       # 맵의 채널 k + 1 = GEN_CLASSES[k]. 채널 0 = 결함 없음
GEN_ABBRS = tuple(CLASS_ABBRS[c] for c in GEN_CLASSES)
N_GEN = len(GEN_CLASSES)
N_MAP_CH = 1 + N_GEN                 # 결함 없음 + 결함 여덟
ON_PART_CLASSES = (SE, OM)           # 부품 위에 놓이는 결함 — 이 칸은 부품 자리로 친다 (사람 GT 에서 SE · OM 화소는 전부 부품 영역 안이다)
ON_PART_CH = tuple(GEN_CLASSES.index(c) + 1 for c in ON_PART_CLASSES)     # 맵의 채널 번호

# ── 학습 자료 — 사람 GT 의 라벨 맵 (사진은 읽지 않는다) ────────────────────
GT_ROOTS = {
    "legacy": PROJECT_ROOT / "Data" / "ORNL" / f"DSCNN_Dataset_{SCHEMA_VERSION}",     # 기존 (ORNL) 사람 GT 125 레이어
    "hbnu": PROJECT_ROOT / "Data" / "HBNU" / f"HBNU_Dataset_{SCHEMA_VERSION}",        # HBNU 사람 GT 199 레이어
}
GT_EXPECTED = {"legacy": 125, "hbnu": 199}

# ── 더하는 학습 자료 — ORNL 빌드의 DSCNN 예측 가운데 SE 가 나온 층 (gen_label/only_se_rs 와 같은 44 층) ──
# 2026-12-03 사용자: "사람 GT + ORNL 의 DSCNN 결과 일부" — `gen_label/only_se_rs` 가 쓰는 층 그대로로 읽었다 (정함). 고르는 규칙 · 목록이 같다.
# 사람 GT 와 한 풀에 섞어 학습한다. 이 층들은 사람이 칠한 것이 아니라 모델 (DSCNN) 의 출력이다. 부품 배치는 CAD (`slices/part_ids > 0`).
DSCNN_BUILDS = ("B2", "B3", "B4", "B5")      # B1 은 저장소의 비교용 빌드라 넣지 않는다
DSCNN_RS, DSCNN_SE = 3, 7                    # ORNL 12-class 의 번호 (층을 고르는 규칙이 쓴다)
DSCNN_SE_MIN_PX = 30                         # 그 층의 SE 가 이만큼 (1036² 로 환산한 화소) 은 있어야 "SE 가 나온 층" 이다
DSCNN_SE_ON_PART_MIN = 0.5                   # SE 화소 가운데 CAD 의 부품 위에 놓인 비율이 이만큼은 돼야 한다
DSCNN_LIST_FILE = HERE / "splits" / "dscnn_se_v1.json"      # 고른 층의 목록 (`experiments/generators/gen_label/only_se_rs/splits/` 의 것을 복사했다. data/dscnn_se.py 가 다시 만들 수 있다)
# ORNL 12-class → pbf-2026.11 (`experiments/segmentation/v9_staged/config_v9.ORNL12_TO_NEW` 를 옮겨 적은 것 — v9 의 S1 이 DSCNN 예측을 새 번호로 읽는 표). -1 = 미레이블로 둔다
#   0 Powder → 0 · 1 Printed → 1 · 2 Recoater Hopping → RH · 3 Recoater Streaking → RS · 6 Debris → DB · 7 Super-Elevation → SE · 8 Spatter → SP · 10 Over Melting → OM
#   4 Incomplete Spreading: 새 체계의 IS / PS 를 가를 수 없다.  5 Swelling: 거의 모든 층에 조금씩 나와 SE 로 읽기에는 불확실하다.
#   9 Misprint · 11 Under Melting: 새 체계에 대응이 없다
ORNL12_TO_NEW: dict[int, int] = {0: 0, 1: 1, 2: 5, 3: 4, 4: -1, 5: -1, 6: 9, 7: 6, 8: 7, 9: -1, 10: 8, 11: -1}
DSCNN_MAPPED = tuple(c for c in GEN_CLASSES if c in set(ORNL12_TO_NEW.values()))      # DSCNN 예측에서 올 수 있는 결함 — RS · RH · SE · SP · OM · DB (IS · PS 는 오지 않는다)
# DSCNN 층에서 받아들이는 결함 (정함 — PLAN_LABELMAP_C8 §2.4). 여기에 없는 결함의 화소는 그 층에서 "결함 없음" 으로 읽는다.
# Spatter 를 뺀 까닭: 이 44 층에서 DSCNN 의 Spatter 가 판의 9.2% (한 층에 중앙값 10 만 화소) 다 — 사람 GT 의 Spatter (있는 레이어의 중앙값 2,300 화소) 와 양상이 다르고,
# 넣으면 학습 자료의 Spatter 화소의 절반 이상이 DSCNN 의 것이 된다. `--dscnn-classes` 로 바꾼다 (풀은 다시 만들지 않는다 — 풀에는 대응되는 결함이 다 들어 있다)
DSCNN_CLASSES_DEFAULT = tuple(c for c in DSCNN_MAPPED if c != SP)
DATA_NAMES = ("legacy", "hbnu", "dscnn")     # 학습 자료의 출처 — 사람 GT 둘 + DSCNN 예측의 SE 층

# 보지 않을 레이어 (gen_label/only_se_rs 와 같다) — v9 의 fold 0 의 검증 몫 65 장. DSCNN 예측의 층은 빼지 않는다 (전부 학습)
HOLDOUT_FILE = HERE / "splits" / "holdout_f0_v1.json"
HOLDOUTS = {
    "f0": {"legacy": 103, "hbnu": 156},      # 기본 — 259 장으로 학습
    "none": {"legacy": 125, "hbnu": 199},    # 아무것도 빼지 않는다 (배포용. 이 모델이 만든 것은 fold 0 의 판정에 쓸 수 없다)
}
DEFAULT_HOLDOUT = "f0"

# ── 부품 배치를 라벨에서 얻는 규칙 (사람 GT 에는 CAD 가 없다) ─────────────
PART_CLASSES = (PRINTED,) + ON_PART_CLASSES  # 부품 자리의 바탕 — Printed ∪ SE ∪ OM (gen_label/only_se_rs 와 같다)
# 부품 영역에 난 구멍은 분말이 거의 없는 것만 메운다 (gen_label/only_se_rs 와 같다 — 속이 빈 단면이 많다)
HOLE_POWDER_MAX = 0.05
# 부품을 가로지르는 결함 — 그대로 두면 라벨의 부품에 틈이 생겨 "틈 = 결함" 을 배운다. 양쪽 이 거리 안에 부품이 있는 결함 화소는 부품 자리로 친다 (1036² 기준 px).
#   "v" = 같은 열의 위 · 아래 (가로 줄 — RS. gen_label/only_se_rs 와 같은 규칙. RS 화소의 6.6%)
#   "h" = 같은 행의 왼쪽 · 오른쪽 (세로 줄 — RH. HBNU 의 RH 화소의 8.4% 가 이렇게 부품을 가로지른다. 2026-12-03 측정. 정함)
#   "both" = 네 방향 모두 (덩어리 — 부품 한가운데에 놓인 것만. IS · PS · SP · DB 는 대부분 분말 위다: 네 방향 규칙에 걸리는 화소가 0.0 – 0.7%. 정함)
GAP_PX = 12
GAP_RULES = {RS: "v", RH: "h", IS: "both", PS: "both", SP: "both", DB: "both"}
MIN_VALID_FRAC = 0.5                 # 라벨 있는 화소가 이 비율에 못 미치는 레이어는 풀에 넣지 않는다 (324 장 가운데 5 장)

# ── 해상도 ────────────────────────────────────────────────────────────────
MAP_SIZE = 512                       # 모델이 그리는 격자 (gen_label/only_se_rs 와 같다)
OUT_SIZE = 1036                      # 저장하는 맵의 크기 (분할 모델 · 사진 모델이 쓰는 격자)
# 원본 → 512² 로 줄일 때: 칸마다 그 클래스가 덮은 넓이의 비율을 구하고, 이 값 이상이면 그 클래스로 친다 (여러 클래스가 넘으면 가장 넓게 덮은 것).
# 0.35 에서 여덟 클래스 모두 넓이가 원본의 1.00 – 1.16 배 · 원래 화소의 87 – 100% 를 담는다 (가장 나쁜 것이 RH — 가는 세로 줄. 2026-12-03 측정)
CELL_FRAC = 0.35
PART_FRAC = 0.5
VALID_FRAC = 0.5
MIN_SWITCH_CELLS = 4                 # 한 장에 이만큼의 칸이 있어야 그 결함이 "있다" 고 스위치를 켠다 (gen_label/only_se_rs 와 같다)

POOL_VERSION = 1
POOL_DIR = CACHE_DIR / NAME / "pool"
POOL_FILE = POOL_DIR / f"pool_v{POOL_VERSION}_s{MAP_SIZE}.npz"
POOL_META = POOL_DIR / f"pool_v{POOL_VERSION}_s{MAP_SIZE}.json"
# 풀의 채널 (칸의 넓이 비율, uint8 0 – 255): 0 … N_GEN − 1 = GEN_CLASSES 의 순서대로 결함, 그 뒤에 부품 자리 · 라벨 있음
F_PART, F_VALID = N_GEN, N_GEN + 1
N_POOL_CH = N_GEN + 2

# ── 모델 (gen_label/only_se_rs 의 U-Net — 입력 · 출력 채널과 스위치의 수만 다르다) ──
COND_CH = 4                          # 부품 배치 · 라벨 있음 · 세로 좌표 · 가로 좌표
MODEL_IN_CH = N_MAP_CH + COND_CH     # 13
BASE_CH = 32
CH_MULT = (1, 2, 4, 4, 8, 8)         # 512 → 256 → 128 → 64 → 32 → 16 에서 채널 32 · 64 · 128 · 128 · 256 · 256
N_RES_BLOCKS = 1
ATTN_RESOLUTIONS = (32, 16)
ATTN_HEADS = 4
DROPOUT = 0.1
SW_OFF, SW_ON, SW_UNKNOWN = 0, 1, 2  # 결함 종류의 스위치 값

# ── 확산 과정 (gen_label/only_se_rs 와 같다) ──────────────────────────────────────
T_STEPS = 1000                       # cosine 일정, v-prediction
MIN_SNR_GAMMA = 5.0
COND_DROP = 0.15                     # 스위치를 "모름" 으로 바꾸는 비율 (guidance 용) — 여덟 개를 한꺼번에 뗀다
DEFECT_LOSS_WEIGHT = 0.0             # 결함 칸의 손실 가중 — 쓰지 않는다 (gen_label/only_se_rs 의 시험에서 결함이 굵게 번졌다)
SAMPLE_STEPS = 50                    # 맵을 만들 때의 단계 수 (DDIM)
SAMPLE_CFG = 2.0                     # guidance 배율 (gen_label/only_se_rs 의 풀런에서는 이 값이 결함을 진짜의 1/5 만 그렸다 — 이 모델에서도 표본 시트로 확인할 것)

# ── 학습 (gen_label/only_se_rs 와 같다) ───────────────────────────────────────────
TOTAL_STEPS = 30_000                 # 출발값 (제안값). 표본 시트와 암기 점검을 보고 정한다
BATCH_SIZE = 8                       # GPU 당
USE_AMP = True                       # bfloat16 autocast
LR = 1e-4
WEIGHT_DECAY = 0.0
WARMUP_STEPS = 500
GRAD_CLIP_NORM = 1.0
EMA_DECAY = 0.9999
LOG_EVERY = 50
SAVE_EVERY = 500
SAMPLE_EVERY = 2500                  # 표본 시트 + 암기 점검
KEEP_EVERY = 2500                    # EMA 사본을 남기는 간격 (지우지 않는다)
SEED = 42

# 증강 — 부품 배치와 결함 맵에 똑같이 건다. 90° 회전은 쓰지 않는다 (RS 는 가로 줄 · RH 는 세로 줄이다)
AUG_FLIP_LR = 0.5
AUG_FLIP_UD = 0.5
AUG_SHIFT = 0.10                     # 평행 이동 ± (판의 변의 비율)
AUG_SCALE = (0.85, 1.15)

# ── 맵을 다듬는 규칙 ──────────────────────────────────────────────────────
REFINE_MIN_PX = 30                   # 이보다 작은 조각은 지운다 (1036² 기준. 여덟 클래스 모두 — 사람 GT 에서 30 px 미만 조각의 넓이는 0 – 9%)
ON_PART_MARGIN_PX = 3                # SE · OM 은 부품 위의 결함이다 — 부품에서 이보다 멀리 나간 화소는 부품 배치의 값으로 되돌린다

# ── 표본 시트 · 암기 점검 ─────────────────────────────────────────────────
PREVIEW_HELD = 6                     # 학습에서 뺀 사람 GT 의 부품 배치 (진짜 맵과 나란히 본다) — 기존 GT · HBNU 반씩, 여덟 종류가 고루 보이게 고른다
PREVIEW_MIN_PX = 200                 # 시트의 줄을 고를 때 "그 결함이 있는 레이어" 로 치는 화소 수 (1036² 기준)
PREVIEW_CAD = (("B1", 150), ("B3", 300), ("B5", 450))   # ORNL 의 CAD 배치 (배경 캐시의 빌드 · 순번) — 캐시가 없으면 건너뛴다
CANVAS_ROOT = CACHE_DIR / f"ornl_canvas_sz{OUT_SIZE}"     # `<빌드>/part_mask.npy` (CAD) 만 읽는다
NEAR_SIZE = 128                      # 암기 점검에서 맵을 견주는 격자
NEAR_COPY_IOU = 0.8                  # 가장 닮은 학습 맵과의 결함 겹침이 이 값을 넘으면 베낀 것으로 센다

# 그림의 색 — 결함은 레이블 체계 (classes.json) 의 색, 바탕은 어둡게 (분말) · 밝은 회색 (부품)
COLORS = {"powder": (38, 38, 38), "part": (175, 175, 175), "invalid": (84, 52, 112),
          "IS": (236, 112, 170), "PS": (150, 82, 222), "RS": (232, 52, 52), "RH": (246, 206, 32),
          "SE": (0, 196, 222), "SP": (255, 0, 255), "OM": (24, 168, 92), "DB": (255, 136, 0)}

RUN_NAME = f"map_c8_s{MAP_SIZE}"


# 그림 · 점검은 이 폴더 안에 쌓인다 — experiments/generators/gen_label/all_8_defects/figures/<run 이름 | 점검 이름>/ (2026-12-11. 전에는 루트의 figures/gen_labelmap_c8/)
FIGURE_DIR = Path(__file__).resolve().parent / "figures"


def ckpt_dir(run_name: str) -> Path:
    return CHECKPOINT_DIR / NAME / run_name


def fig_dir(run_name: str) -> Path:
    return FIGURE_DIR / run_name
