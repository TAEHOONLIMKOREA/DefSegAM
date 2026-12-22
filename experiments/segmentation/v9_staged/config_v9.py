"""DefSeg-AM v9 — 설정.

지금 있는 것은 HBNU 레이블 데이터 (DIVA 내보내기) 의 자리와 변환 규칙뿐이다 (2026-11-27).
학습 · 생성 세트의 설정은 `PLAN_v9.md` 를 확정한 뒤 더한다.

클래스 체계는 v6 와 같다 (`pbf-2026.11` 10-class = 정상 2 + 결함 8). v6 의 설정을 임포트해 그대로 쓴다.
"""
from __future__ import annotations

from pathlib import Path

from ....common.config import CACHE_DIR
from ..v6_diva import config_v6 as v6cfg

VERSION = "v9"
PROJECT_ROOT = v6cfg.PROJECT_ROOT

# ---------------------------------------------------------------------------
# HBNU 레이블 데이터 — DIVA 내보내기 zip 을 푼 폴더들과, 그것을 학습용으로 옮긴 데이터셋
# ---------------------------------------------------------------------------
HBNU_DATA_DIR = PROJECT_ROOT / "Data" / "HBNU"
# zip 을 푼 폴더 (내보내기 하나에 폴더 하나). 지금의 폴더는 `HBNU_Dataset_raw(diva)` 다 — 2026-12-13 에 사용자가 붙인 이름
# (DIVA 가 붙인 zip 의 이름은 `diva_labels_<시각>_<id>` — 새로 받은 zip 을 그대로 풀어도 찾도록 그 꼴도 남겨 둔다).
HBNU_EXPORT_GLOBS = ("HBNU_Dataset_raw*", "diva_labels_*")
HBNU_PBF_ROOT = HBNU_DATA_DIR / f"HBNU_Dataset_{v6cfg.SCHEMA_VERSION}"    # 변환한 데이터셋 (v6 로더가 읽는 구성)

# DIVA 내보내기는 돌리지 않은 DIVA 화면 방향이고, 그 방향에서 리코팅 축의 기본값은 세로다 (안내서 §5.3).
# 내보내기의 index.csv 에 recoat_axis 열이 없어서 여기에 둔다. 가로인 공정이 나오면 process_code 로 예외를 적는다.
DIVA_DEFAULT_RECOAT_AXIS = "vertical"
DIVA_RECOAT_AXIS: dict[str, str] = {}

# mc_id → 기종 이름. 내보내기에 없다 — 알게 되면 채운다 (index.csv 의 machine 열, 기종별 표에 쓴다).
DIVA_MACHINE: dict[str, str] = {}

# 라벨의 크기가 두 사진과 다른 레이어는 빼지 않고 라벨을 사진 크기로 늘인다 (2026-11-27 사용자 결정. 최근접 — 클래스 번호가 섞이지 않는다).
# DIVA 가 그 공정의 전처리본을 다시 만들어 사진의 크기가 바뀐 경우다 (PR-2-1377 의 42 · 110 층: 라벨 1719×1651, 사진 1648×1554).
# 두 층에서 늘인 라벨이 사진의 부품 위에 놓이는 것을 확인했다 (42 층은 사진에 맞춰 찾은 변환과 2 px 안에서 같다).
# 가로나 세로의 비가 이 값을 넘으면 같은 그림을 다른 크기로 저장한 것이 아닐 수 있으므로 늘이지 않고 뺀다.
LABEL_RESIZE_MAX_RATIO = 1.10

# 변환할 때 레이어에 붙이는 꼬리표의 기준 (아래 EXCLUDE_FLAGS 의 것만 데이터셋에서 빠진다 — 나머지는 분할 · 학습 쪽에서 보고 정한다)
FLAG_MOSTLY_UNLABELED_FRAC = 0.5      # 미레이블 화소가 이 비율을 넘으면 `mostly_unlabeled`
FLAG_VERY_DARK_MEDIAN = 20.0          # 도포 직후 사진의 밝기 중앙값이 이 값 아래면 `very_dark`
# 그 밖의 꼬리표: `label_resized` = 라벨을 사진 크기로 늘였다, `no_printed` = Printed 가 한 화소도 없다 (부품을 칠하지 않은 라벨일 수 있다)

# 이 꼬리표가 붙은 레이어는 변환한 데이터셋에 넣지 않는다 (2026-11-27 사용자 결정: "no_printed 는 학습에서 제외").
# 데이터셋에 없으므로 학습 · 검증 · 시험 · 모양 은행 어디에서도 읽히지 않는다. 뺀 목록은 conversion.json 의 `excluded` 에 남는다.
# 지금 걸리는 것은 PR-2-1377 의 110 층 한 장이다 (부품 9 개가 Printed 가 아니라 Powder 로 칠해져 있다 — "부품 = Powder" 를 배우게 된다).
# 부품이 정말 없는 층 (Printed 0 이 맞는 층) 이 내보내기에 들어오면 그것도 여기서 빠진다 — 그때는 이 규칙을 다시 본다.
EXCLUDE_FLAGS: tuple[str, ...] = ("no_printed",)

# ---------------------------------------------------------------------------
# 교차검증 fold (2026-11-27 사용자 결정: 사람 GT 는 전부 학습에 쓰고, 떼어 두는 시험 몫 없이 교차검증으로 잰다 — PLAN_v9 §4)
# ---------------------------------------------------------------------------
SPLIT_DIR = Path(__file__).resolve().parent / "splits"
CV_K = 5

# HBNU — 공정 단위 5-fold. `data/split_hbnu.py` 가 만든 고정 목록 (fold 가 바뀌면 지난 실행과 견줄 수 없다 — 다시 만들지 않는다)
HBNU_CV_FILE = "hbnu_cv5_v1.json"
HBNU_CV_SEED = 20261127
HBNU_CV_TRIALS = 1_000_000

# 기존 사람 GT — v6 가 이미 갖고 있는 소스 안 5-fold. 125 레이어가 다섯 fold 의 검증에 꼭 한 번씩 들어간다 (22 + 27 + 26 + 25 + 25, 2026-11-27 확인).
# fold 0 이 v6 – v8 의 기준선이 쓴 `inlayer` (22 레이어) 라서, 그 fold 의 점수는 지난 실행들과 바로 견줄 수 있다.
LEGACY_CV_FOLDS: tuple[str, ...] = ("inlayer", "inlayer_k0", "inlayer_k1", "inlayer_k2", "inlayer_k3")

# v9 의 fold f = (기존 GT 의 LEGACY_CV_FOLDS[f], HBNU 의 fold f) 를 함께 뗀다. 두 데이터는 서로 다른 장비라 어느 것끼리 짝지어도 상관이 없다
assert len(LEGACY_CV_FOLDS) == CV_K

# ---------------------------------------------------------------------------
# 단계 학습 (PLAN_v9 §5) — S1 생성 세트 → S2 기존 사람 GT → S3 HBNU 사람 GT
# ---------------------------------------------------------------------------
STAGES = ("S1", "S2", "S3", "J")       # J = 기존 GT 와 HBNU 를 섞어 한 번에 (기준선 — 단계가 하나다)
DEFAULT_VARIANT = "GS"                 # 실행의 꼬리표 (= 구성). GS = 생성 → 기존 GT → HBNU (요청하신 구성), S = 생성 단계 없이, J = 섞어 한 번에

# 구성 → 단계의 순서 (PLAN_v9 §6.1). 앞 단계의 `last.pt` 가 다음 단계의 출발 가중치이고, 맨 앞 단계는 decoder 무작위 초기값에서 시작한다
CONFIGS: dict[str, tuple[str, ...]] = {"GS": ("S1", "S2", "S3"), "S": ("S2", "S3"), "J": ("J",), "JGU": ("J",), "JGD": ("J",)}

# 생성 데이터를 사람 GT 와 **섞는** 구성 (2026-12-01 사용자 제안) — J 에 그려 넣기 세트를 도메인 하나로 더한다 (단계는 J 하나, v7 의 합성 도메인 그대로).
#   JGU  세트의 라벨 가운데 넣은 자리만 쓴다 (나머지 화소는 라벨 없음 — `cache/v9_s1/<세트>__none/`)
#   JGD  나머지 화소를 DSCNN 라벨로 채운 것을 쓴다 (S1 이 배운 그 데이터셋 — `cache/v9_s1/<세트>__dscnn/`)
# 생성 데이터는 언제나 학습 쪽이다 (검증에 들어가지 않는다). 추출에서의 몫은 GEN_SHARE — v7 의 W 실행과 같은 값이다 (사람 GT 를 뽑는 횟수가 그만큼 준다)
MIX_GEN_REST: dict[str, str] = {"JGU": "none", "JGD": "dscnn"}
GEN_SHARE = 0.3
INSERT_GROUP_PREFIX = "ins_"           # 그려 넣기 세트의 index.csv 의 process_code 가 시작하는 글자 (v7 의 합성 세트는 `synth_`)
# 세트를 그린 생성 모델의 holdout 종류 (gen_photo/only_ornl_gt 의 `config_genaug.HOLDOUT_SPECS` — 세트의 manifest 의 gt_holdout) 와 fold 실행:
#   both · inlayer   HBNU 를 보지 않았다 — 어느 fold 에나 넣을 수 있다 (기존 GT 쪽은 fold 0 만 깨끗하다 — 나머지 fold 는 주의만 낸다)
#   hbnu_f0          HBNU 의 fold 0 검증 레이어만 보지 않았다 — fold 0 에만 넣을 수 있다
#   hbnu_all · gt_all  HBNU 를 전부 봤다 — fold 실행에는 넣을 수 없다 (전부 학습에만)
GEN_HOLDOUT_CLEAN_FOLD0_ONLY = ("hbnu_f0",)
GEN_HOLDOUT_SEES_ALL_HBNU = ("hbnu_all", "gt_all")
# 단계 → 학습 데이터. s1 = 그려 넣기 세트 + DSCNN 라벨, legacy = 기존 사람 GT, hbnu = HBNU 사람 GT, joint = 두 사람 GT 를 섞은 것
STAGE_DATA: dict[str, str] = {"S1": "s1", "S2": "legacy", "S3": "hbnu", "J": "joint"}

# 교차검증 fold 의 검증 목록 — fold 마다 데이터별로 한 파일 (v6 의 로더가 읽는 {"val": [...]} 형식. `data/fold_lists.py` 가 만든다)
CV_LIST_DIR = SPLIT_DIR / "cv5_v1"
CV_DATA = ("legacy", "hbnu", "joint")


def prev_stage(variant: str, stage: str) -> str | None:
    """그 구성에서 이 단계의 앞 단계 (없으면 None). 모르는 꼬리표 (스모크 등) 는 GS 의 순서로 본다."""
    chain = CONFIGS.get(variant, CONFIGS["GS"])
    if stage not in chain:
        if variant in CONFIGS:
            raise ValueError(f"구성 {variant} 에는 단계 {stage} 가 없다 (단계: {chain})")
        return None
    i = chain.index(stage)
    return chain[i - 1] if i > 0 else None


def cv_fold_name(fold: int) -> str:
    """v9 의 fold 번호 → ckpt · 그림 폴더의 이름 (`cv/f<k>`). 단계가 달라도 같은 fold 는 같은 이름이다."""
    if not (0 <= int(fold) < CV_K):
        raise ValueError(f"fold 는 0 – {CV_K - 1} 이다: {fold!r}")
    return f"f{int(fold)}"


def cv_list_file(data: str, fold: int) -> Path:
    if data not in CV_DATA:
        raise ValueError(f"데이터는 {CV_DATA} 가운데 하나다: {data!r}")
    return CV_LIST_DIR / f"{data}_{cv_fold_name(fold)}.json"


def register_cv_fold(stage: str, fold: int) -> str:
    """v6 의 fold 표에 이 단계 · fold 의 검증 목록을 올린다 (이 프로세스 안에서만) → fold 이름 (`f<k>`).

    v6 · v7 의 학습 · 채점은 fold 를 이름으로 받아 `config_v6.CV_FOLDS` 에서 찾는다. 같은 이름 `f<k>` 가 단계마다 다른 목록을 가리킨다
    (S2 = 기존 GT 의 검증 몫, S3 = HBNU 의 검증 몫, J = 둘 다) — 한 프로세스는 한 단계만 돌므로 겹치지 않는다.
    """
    data = STAGE_DATA[stage]
    if data == "s1":
        raise ValueError("S1 은 fold 가 없다 — 사람 GT 를 쓰지 않으므로 한 번만 학습한다 (PLAN_v9 §5.1)")
    path = cv_list_file(data, fold)
    if not path.is_file():
        raise FileNotFoundError(f"FATAL: fold 목록 {path} 없음 — `python -m DefSeg_AM.experiments.segmentation.v9_staged.data.fold_lists` 로 만든다")
    name = cv_fold_name(fold)
    v6cfg.CV_FOLDS[name] = ("list", str(path))          # 절대 경로 — v6 의 `SPLIT_DIR / 이름` 이 이 경로 그대로가 된다
    return name

# S1 의 재료 — gen_photo/only_ornl_gt 가 만든 그려 넣기 세트 (진짜 ORNL 사진 + 그려 넣은 SE · DB · RH. 라벨은 넣은 화소에만 있다)
INSERT_SET = "ins_v1"
INSERT_SETS_DIR = CACHE_DIR / "genaug" / "sets"
# S1 의 학습용 데이터셋 — 세트의 사진 (링크) + "넣은 것 + 나머지는 DSCNN 라벨" 로 채운 라벨. `data/dscnn_rest.py` 가 만든다
S1_DATA_DIR = CACHE_DIR / "v9_s1"
S1_RECORD = "s1_labels.json"
REST_MODES = ("dscnn", "none")         # 나머지 화소: dscnn = ORNL 이 배포한 DSCNN 예측으로 채운다, none = 미레이블로 둔다 (GS-U · JGU)
# 나머지를 미레이블로 둘 때 (none): 라벨이 이 화소 수에 못 미치는 장은 데이터셋에 넣지 않는다. 세트의 31% 는 아무것도 넣지 않은 장이라 라벨이 하나도 없다 —
# 그런 장만 모인 배치에서 loss 가 nan 이 된다 (2026-12-01 스모크에서 걸렸다). 2,000 화소 = 1036² 의 0.19%, 스모크의 224² 로 줄여도 90 화소쯤 남는다
S1_MIN_LABELED_PX = 2000

# ORNL 이 배포한 DSCNN 예측 — v1 이 만들어 둔 캐시 (`<빌드>/label.npy` = (층, 1036, 1036) int8, ORNL 12-class, -1 = 라벨 없음.
# `<빌드>/meta.npz` 의 orig_layer_idxs 가 층 번호다). **S1 에서만 읽는다** — v5 – v8 은 이것을 학습에 쓰지 않았다 (PLAN_v9 §0)
DSCNN_LABEL_DIR = CACHE_DIR / f"resized_sz{v6cfg.IMG_SIZE}"
CANVAS_DIR = CACHE_DIR / f"ornl_canvas_sz{v6cfg.IMG_SIZE}"      # 배경 캐시 (원본 밝기 사진 + CAD 파트 자리) — 점검 I4 가 파트 자리를 읽는다
# ORNL 12-class → pbf-2026.11 (PLAN_v9 §3.5). -1 = 미레이블로 둔다
#   Swelling (5): 거의 모든 층에 조금씩 나와 SE 로 가르치기에는 불확실하다.  Incomplete Spreading (4): 새 체계의 IS / PS 를 가를 수 없다.
#   Misprint (9) · Under Melting (11): 새 체계에 대응이 없다
ORNL12_TO_NEW: dict[int, int] = {0: 0, 1: 1, 2: 5, 3: 4, 4: -1, 5: -1, 6: 9, 7: 6, 8: 7, 9: -1, 10: 8, 11: -1}


def s1_root(set_name: str = INSERT_SET, rest: str = "dscnn") -> Path:
    return S1_DATA_DIR / f"{set_name}__{rest}"


def default_run_name(backbone: str = v6cfg.DINO_BACKBONE, img_size: int = v6cfg.IMG_SIZE,
                     variant: str = DEFAULT_VARIANT, seed: int = v6cfg.RANDOM_SEED, stage: str = "S3") -> str:
    """`<backbone>_dpt_dual_sz<img>_10cls_v9-<꼬리표>-s<seed>-<단계>` (예: vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S3).

    단계마다 run 이 하나다 — 앞 단계의 `last.pt` 가 다음 단계의 출발 가중치다. ckpt 와 그림 폴더는 v6 의 함수로 만든다
    (`checkpoints/<run>/full/last.pt`, `experiments/segmentation/v9_staged/figures/<run>/v6/full/…`. 교차검증 실행은 `…/cv/f<k>/`).
    """
    return f"{backbone.replace('dinov2_', '')}_dpt_dual_sz{img_size}_{v6cfg.N_CLASSES_V6}cls_{VERSION}-{variant}-s{seed}-{stage}"


def stage_fold(stage: str, fold: int | None) -> str | None:
    """그 단계의 실행이 놓이는 fold 폴더의 이름. S1 은 fold 가 있어도 `full` 이다 (한 번만 학습한다)."""
    return None if (fold is None or stage == "S1") else cv_fold_name(fold)


def stage_ckpt(backbone: str, img_size: int, variant: str, seed: int, stage: str, fold: int | None = None) -> Path:
    """그 구성 · 단계 (· fold) 의 `last.pt`."""
    return v6cfg.run_ckpt_dir(default_run_name(backbone, img_size, variant, seed, stage), stage_fold(stage, fold)) / "last.pt"
