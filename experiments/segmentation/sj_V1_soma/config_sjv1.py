"""sj_V1 설정 — 백본에 SoMA 를 건 실험 (README.md). v6 · v7 · v9 에 더하는 값만 둔다.

sj_V1 = 기준선 (얼린 DINOv2 + DPT decoder, v6 의 학습) 에서 **백본을 SoMA 로 적응시키는 것 하나** 를 바꾼 것이다.
클래스 · 데이터 · fold · 증강 · Copy-Paste · 손실 · 채점은 v6 (· v7 · v9) 의 코드를 그대로 부른다 — v8 · v9 처럼 저장소의 규칙
("버전끼리 임포트하지 않는다") 의 예외다. 그래서 v6 · v7 · v9 를 고치면 이 실험의 동작도 바뀐다.

`sj_V<N>` 은 한 대화에서 차례로 만드는 실험의 번호다 (sj_V1 = SoMA). run 이름에는 `_sjV<N>` 이 들어간다:
    `<backbone>_dpt_dual_sz<img>_10cls_sjV1-<꼬리표>-s<seed>`      예: vitb14_reg_dpt_dual_sz1036_10cls_sjV1-J-soma-s42
그림 폴더는 `experiments/segmentation/sj_V<N>_<단어>/figures/<run>/v6/<full | cv/<fold>>/` 다 (안쪽의 `v6/` 는 v6 의 코드가 만든다).
`common/config.py` 의 run 이름 → 실험 표는 `_v<N>` 만 안다. 그 파일을 고치지 않고, `install()` 이 이 프로세스 안에서만
v6 설정의 `run_figure_dir` 를 `_sjV<N>` 도 아는 것으로 바꾼다 (v8 · v9 가 `LEGACY_PBF_ROOT` 를 바꾸는 것과 같은 방식).
"""
from __future__ import annotations

import re
from pathlib import Path

from ..v6_diva import config_v6 as v6cfg

VERSION = "sjV1"
PACKAGE_DIR = Path(__file__).resolve().parent                 # experiments/segmentation/sj_V1_soma
SEGMENTATION_DIR = PACKAGE_DIR.parent
FIGURE_DIR = PACKAGE_DIR / "figures"

# ── SoMA (Yun et al., CVPR 2025 — 공식 설정을 옮긴 값. models/soma.py) ──
SOMA_RANK = 16                 # 공식: r = 16 (논문의 rank 실험에서 4 · 8 · 32 · 64 보다 좋았다)
SOMA_FIRST_BLOCK = None        # None = 논문의 규칙 (decoder 에 가장 높은 해상도로 들어가는 특징을 내는 block 까지 얼린다) → ViT-B 는 3
SOMA_TARGETS = ("qkv", "proj", "fc1", "fc2")
SOMA_BIAS = True               # 공식: 대상 층의 bias 도 학습
# rank 16 · block 3 – 11 · attention 과 MLP 층은 2026-12-19 에 사용자가 확인했다 ("AWD 는 쓰지 말고, block 3 – 11 의 attention · MLP 층에 적용하고 rank 16")
SOMA_LR_MULT = 0.5             # Claude 가 정한 값 (확인 전). 공식: head 1e-4 · 백본 0.5 배. 여기서는 decoder 의 학습률 (v6 의 2.83e-4) 의 0.5 배
# **AWD (annealing weight decay — 공식 설정의 0.05 → 1e-5 cosine) 는 쓰지 않는다** (2026-12-19 사용자 결정).
# SoMA 가중치의 weight decay 는 학습 내내 한 값이다. 그 값을 decoder 와 같은 v6 의 1e-4 로 둔 것은 Claude 가 정했다 (확인 전).
# AWD 로 돌려 보려면 `--soma-wd 0.05 --soma-wd-end 0` (처음 값과 끝 값이 다르면 cosine 으로 줄인다).
SOMA_WD_START = float(v6cfg.WEIGHT_DECAY)
SOMA_WD_END = float(v6cfg.WEIGHT_DECAY)
PRECISIONS = ("fp32", "bf16")  # 백본의 계산 정밀도. bf16 = 백본만 torch.autocast(bfloat16) — decoder · 손실은 언제나 fp32
GRAD_CHECKPOINT = True         # 1036² · 배치 4 는 fp32 에서 이것 없이 32 GB 에 들어가지 않는다 (README 의 측정)

DATA_MODES = ("legacy", "joint")   # legacy = 기존 사람 GT (v6 의 fold 이름), joint = 기존 GT + HBNU (v9 의 구성 J — fold 이름 f0 … f4)

_SJ_RUN_RE = re.compile(r"_sjV([1-9][0-9]*)(?![0-9A-Za-z])")
_orig_run_figure_dir = v6cfg.run_figure_dir


def sj_experiment_dir(version: int) -> Path:
    """sj_V<N> 의 실험 폴더 (`experiments/segmentation/sj_V<N>_<단어>/`)."""
    found = sorted(p for p in SEGMENTATION_DIR.glob(f"sj_V{int(version)}_*") if p.is_dir())
    if len(found) != 1:
        raise ValueError(f"sj_V{version} 의 폴더가 {SEGMENTATION_DIR} 에 하나가 아니다: {[p.name for p in found]}")
    return found[0]


def run_figure_dir(run_name: str) -> Path:
    """run 의 그림 폴더 — `_sjV<N>` 이 든 이름은 그 실험의 `figures/<run>`, 아니면 저장소의 규칙 (`_v<N>`) 그대로."""
    m = _SJ_RUN_RE.findall(run_name)
    if m:
        return sj_experiment_dir(int(m[-1])) / "figures" / run_name
    return _orig_run_figure_dir(run_name)


def install() -> None:
    """v6 의 코드 (학습 · 채점이 부르는 `config_v6.run_fig_dir`) 가 sj 의 run 이름을 알게 한다 — 이 프로세스 안에서만."""
    v6cfg.run_figure_dir = run_figure_dir


def default_variant(data: str, soma: bool, precision: str) -> str:
    """꼬리표의 기본값 — 데이터 (L = 기존 GT 만, J = 기존 GT + HBNU) · 백본 (soma | frozen) · (bf16 이면 그것도)."""
    tag = f"{'J' if data == 'joint' else 'L'}-{'soma' if soma else 'frozen'}"
    return tag + ("-bf16" if (soma and precision == "bf16") else "")


def default_run_name(backbone: str = v6cfg.DINO_BACKBONE, img_size: int = v6cfg.IMG_SIZE,
                     variant: str = "J-soma", seed: int = v6cfg.RANDOM_SEED) -> str:
    base = v6cfg.default_run_name(backbone, img_size)
    if not base.endswith("_v6"):
        raise RuntimeError(f"v6 의 run 이름 규칙이 바뀌었다: {base}")
    return f"{base[:-3]}_{VERSION}-{variant}-s{int(seed)}"
