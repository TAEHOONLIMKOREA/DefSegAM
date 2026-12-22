"""결함 맵 생성 모델의 설정 (PLAN_LABELMAP.md) — 부품 배치 → 결함 맵.

의존은 `common` 뿐이다. 버전 폴더 (v1 – v9) 와 `experiments/generators/gen_photo/only_ornl_gt/` 를 임포트하지 않는다.
DSCNN 예측은 한 군데에서만 읽는다 — SE 가 나온 층의 라벨 맵을 학습 자료에 더하는 `data/dscnn_se.py` (2026-12-02 사용자 결정).

"정함" 이라고 적은 값은 Claude 가 고른 것이다 (사용자가 정한 것이 아니다). 근거가 되는 측정은 PLAN_LABELMAP.md 의 §2 에 있다.
"""
from __future__ import annotations

from pathlib import Path

from .....common.config import CACHE_DIR, CHECKPOINT_DIR, PROJECT_ROOT

HERE = Path(__file__).resolve().parent

# ── 레이블 체계 (pbf-2026.11) ─────────────────────────────────────────────
SCHEMA_VERSION = "pbf-2026.11"
CLASS_KEYS = ["powder", "printed", "incomplete_spreading", "powder_slumping", "recoater_streaking", "recoater_hopping",
              "super_elevation", "spatter", "over_melting", "debris"]
CLASS_ABBRS = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
N_CLASSES = len(CLASS_ABBRS)
IGNORE_INDEX = -1                    # 미레이블
POWDER, PRINTED, RS, SE, OM = 0, 1, 4, 6, 8

# ── 모델이 그리는 것 (2026-12-02 사용자 결정) ─────────────────────────────
# 만든 라벨 맵의 클래스는 넷이다: 정상 둘 (Powder · Printed — 부품 배치에서 그대로 온다) + 결함 둘 (Recoater Streaking · Super-Elevation).
# 사람 GT 의 나머지 결함 (IS · PS · RH · SP · OM · DB) 은 학습 때 "결함 없음" 으로 읽는다 — 그 화소는 부품 배치의 값 (Powder 나 Printed) 이 된다.
GEN_CLASSES = (RS, SE)               # 맵의 채널 k + 1 = GEN_CLASSES[k]. 채널 0 = 결함 없음
GEN_ABBRS = tuple(CLASS_ABBRS[c] for c in GEN_CLASSES)
N_GEN = len(GEN_CLASSES)
N_MAP_CH = 1 + N_GEN                 # 결함 없음 · RS · SE

# ── 학습 자료 — 사람 GT 의 라벨 맵 (사진은 읽지 않는다) ────────────────────
GT_ROOTS = {
    "legacy": PROJECT_ROOT / "Data" / "ORNL" / f"DSCNN_Dataset_{SCHEMA_VERSION}",     # 기존 (ORNL) 사람 GT 125 레이어
    "hbnu": PROJECT_ROOT / "Data" / "HBNU" / f"HBNU_Dataset_{SCHEMA_VERSION}",        # HBNU 사람 GT 199 레이어
}
GT_EXPECTED = {"legacy": 125, "hbnu": 199}

# ── 더하는 학습 자료 — ORNL 빌드의 DSCNN 예측 가운데 SE 가 나온 층 (2026-12-02 사용자 결정) ──
# 사람 GT 와 한 풀에 섞어 학습한다 (단계를 나누지 않는다 — 묶음마다 풀 전체에서 무작위로 뽑는다).
# 이 층들은 사람이 칠한 것이 아니라 모델 (DSCNN) 의 출력이다. 부품 배치는 CAD (`slices/part_ids > 0`) 를 쓴다 (정함 — data/dscnn_se.py 의 머리말).
DSCNN_BUILDS = ("B2", "B3", "B4", "B5")      # B1 은 저장소의 비교용 빌드라 넣지 않는다 (정함. B1 의 SE 는 한 층의 2 화소뿐이라 어차피 없다)
DSCNN_RS, DSCNN_SE = 3, 7                    # ORNL 12-class 의 번호 (Recoater Streaking · Super-Elevation)
DSCNN_SE_MIN_PX = 30                         # 그 층의 SE 가 이만큼 (1036² 로 환산한 화소) 은 있어야 "SE 가 나온 층" 이다 (정함 — 아래 REFINE_MIN_PX 와 같은 값)
# SE 화소 가운데 CAD 의 부품 위에 놓인 비율이 이만큼은 돼야 한다 (정함). SE 는 부품 위의 결함인데, 초반 층 몇 장은 판의 모서리 (부품이 없는 자리) 를
# SE 라 했다 (B3 의 4 – 12 층 다섯 장 · B4 의 6 층 — 2026-12-02 에 그림으로 확인). 그런 층을 넣으면 부품이 없는 자리에 부품이 생긴다
DSCNN_SE_ON_PART_MIN = 0.5
DSCNN_LIST_FILE = HERE / "splits" / "dscnn_se_v1.json"      # 고른 층의 목록 (data/dscnn_se.py 가 만든다)
DATA_NAMES = ("legacy", "hbnu", "dscnn")     # 학습 자료의 출처 — 사람 GT 둘 + DSCNN 예측의 SE 층

# 보지 않을 레이어 (2026-12-02 사용자 결정: 검증용으로 조금 빼 둔다) — v9 의 fold 0 의 검증 몫 65 장. DSCNN 예측의 층은 빼지 않는다 (전부 학습)
HOLDOUT_FILE = HERE / "splits" / "holdout_f0_v1.json"
HOLDOUTS = {
    "f0": {"legacy": 103, "hbnu": 156},      # 기본 — 259 장으로 학습
    "none": {"legacy": 125, "hbnu": 199},    # 아무것도 빼지 않는다 (배포용. 이 모델이 만든 것은 fold 0 의 판정에 쓸 수 없다)
}
DEFAULT_HOLDOUT = "f0"

# ── 부품 배치를 라벨에서 얻는 규칙 (사람 GT 에는 CAD 가 없다) ─────────────
PART_CLASSES = (PRINTED, SE, OM)     # 부품 위에 놓이는 클래스
# 부품 영역에 난 구멍은 메우지 않는다 — 속이 빈 단면 (관 · 틀) 이 많고, 구멍 화소의 95% 가 분말이다 (2026-12-02 점검).
# 분말이 거의 없는 구멍만 메운다 (부품 위에 놓인 다른 결함 · 미레이블 조각의 자리)
HOLE_POWDER_MAX = 0.05
# RS 줄이 부품을 가로지르면 라벨의 부품에 틈이 생긴다 (RS 화소의 6.6% — HBNU 는 줄 전체를 칠한다). 그 틈이 "여기가 RS" 라는 답이 되지 않게,
# 같은 열의 위 · 아래 이 거리 안에 부품이 있는 RS 화소는 부품 자리로 친다 (1036² 기준 px. 정함)
RS_BRIDGE_PX = 12
MIN_VALID_FRAC = 0.5                 # 라벨 있는 화소가 이 비율에 못 미치는 레이어는 풀에 넣지 않는다 (324 장 가운데 5 장)

# ── 해상도 ────────────────────────────────────────────────────────────────
MAP_SIZE = 512                       # 모델이 그리는 격자 (2026-12-02 사용자 결정 — 256² 는 가는 줄이 끊긴다)
OUT_SIZE = 1036                      # 저장하는 맵의 크기 (분할 모델 · 사진 모델이 쓰는 격자)
# 원본 → 512² 로 줄일 때: 칸마다 그 클래스가 덮은 넓이의 비율을 구하고, 이 값 이상이면 그 클래스로 친다.
# 0.35 에서 넓이가 원본의 1.05 – 1.07 배 (0.25 는 1.3 배로 부푼다, 0.5 는 가는 줄의 화소 8 – 11% 를 잃는다) — 2026-12-02 측정. 정함
CELL_FRAC = 0.35
PART_FRAC = 0.5
VALID_FRAC = 0.5
MIN_SWITCH_CELLS = 4                 # 한 장에 이만큼의 칸이 있어야 그 결함이 "있다" 고 스위치를 켠다 (정함)

POOL_VERSION = 2                     # 2 = DSCNN 예측의 SE 층을 더했다 (1 = 사람 GT 둘만)
POOL_DIR = CACHE_DIR / "gen_labelmap" / "pool"
POOL_FILE = POOL_DIR / f"pool_v{POOL_VERSION}_s{MAP_SIZE}.npz"
POOL_META = POOL_DIR / f"pool_v{POOL_VERSION}_s{MAP_SIZE}.json"
F_RS, F_SE, F_PART, F_VALID = 0, 1, 2, 3     # 풀의 채널 (칸의 넓이 비율, uint8 0 – 255)

# ── 모델 (gen_photo/only_ornl_gt 의 U-Net 을 복사해 줄인 것) ───────────────────────────
COND_CH = 4                          # 부품 배치 · 라벨 있음 · 세로 좌표 · 가로 좌표
MODEL_IN_CH = N_MAP_CH + COND_CH
BASE_CH = 32
CH_MULT = (1, 2, 4, 4, 8, 8)         # 512 → 256 → 128 → 64 → 32 → 16 에서 채널 32 · 64 · 128 · 128 · 256 · 256
N_RES_BLOCKS = 1
ATTN_RESOLUTIONS = (32, 16)          # 판의 끝에서 끝까지 이어지는 줄을 그리려면 레이어 전체를 한꺼번에 본다
ATTN_HEADS = 4
DROPOUT = 0.1                        # 자료가 259 장뿐이다 — 암기를 늦추려는 것 (정함)
SW_OFF, SW_ON, SW_UNKNOWN = 0, 1, 2  # 결함 종류의 스위치 값

# ── 확산 과정 (gen_photo/only_ornl_gt 와 같다) ─────────────────────────────────────────
T_STEPS = 1000                       # cosine 일정, v-prediction
MIN_SNR_GAMMA = 5.0
COND_DROP = 0.15                     # 스위치를 "모름" 으로 바꾸는 비율 (guidance 용)
# 결함 칸의 손실 가중 — 0 = 쓰지 않는다. 처음에는 10 을 줬다 (결함이 칸의 1% 안팎이라 "전부 결함 없음" 으로 빠질까 봐). 그런데 정답에 따라 달라지는 가중은
# 모델의 예측을 결함 쪽으로 기울인다 (결함일 확률이 1/12 만 넘어도 결함이라 답하는 것이 이득이 된다) — 2026-12-02 의 3,000 step 시험에서 줄이 굵은 덩어리로, SE 가 부품 전체로 번졌다. 그래서 뺐다
DEFECT_LOSS_WEIGHT = 0.0
SAMPLE_STEPS = 50                    # 맵을 만들 때의 단계 수 (DDIM)
SAMPLE_CFG = 2.0                     # guidance 배율

# ── 학습 ──────────────────────────────────────────────────────────────────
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
KEEP_EVERY = 2500                    # EMA 사본을 남기는 간격 (지우지 않는다 — 암기가 시작되면 그 앞의 사본을 쓴다)
SEED = 42

# 증강 — 부품 배치와 결함 맵에 똑같이 건다. 90° 회전은 쓰지 않는다 (RS 는 가로 줄이다)
AUG_FLIP_LR = 0.5
AUG_FLIP_UD = 0.5
AUG_SHIFT = 0.10                     # 평행 이동 ± (판의 변의 비율)
AUG_SCALE = (0.85, 1.15)

# ── 맵을 다듬는 규칙 ──────────────────────────────────────────────────────
REFINE_MIN_PX = 30                   # 이보다 작은 조각은 지운다 (1036² 기준)
SE_PART_MARGIN_PX = 3                # SE 는 부품 위의 결함이다 — 부품에서 이보다 멀리 나간 화소는 부품 배치의 값으로 되돌린다

# ── 표본 시트 · 암기 점검 ─────────────────────────────────────────────────
PREVIEW_HELD = 4                     # 학습에서 뺀 사람 GT 의 부품 배치 (진짜 맵과 나란히 본다) — 기존 GT · HBNU 반씩
PREVIEW_CAD = (("B1", 150), ("B3", 300), ("B5", 450))   # ORNL 의 CAD 배치 (배경 캐시의 빌드 · 순번) — 캐시가 없으면 건너뛴다
CANVAS_ROOT = CACHE_DIR / f"ornl_canvas_sz{OUT_SIZE}"     # `<빌드>/part_mask.npy` (CAD) 만 읽는다
NEAR_SIZE = 128                      # 암기 점검에서 맵을 견주는 격자 (칸을 4 × 4 로 묶는다 — 한두 칸 어긋난 베낌도 잡힌다)
NEAR_COPY_IOU = 0.8                  # 가장 닮은 학습 맵과의 결함 겹침이 이 값을 넘으면 베낀 것으로 센다

RUN_NAME = f"map_s{MAP_SIZE}"


# 그림 · 점검은 이 폴더 안에 쌓인다 — experiments/generators/gen_label/only_se_rs/figures/<run 이름 | 점검 이름>/ (2026-12-11. 전에는 루트의 figures/gen_labelmap/)
FIGURE_DIR = Path(__file__).resolve().parent / "figures"


def ckpt_dir(run_name: str) -> Path:
    return CHECKPOINT_DIR / "gen_labelmap" / run_name


def fig_dir(run_name: str) -> Path:
    return FIGURE_DIR / run_name
