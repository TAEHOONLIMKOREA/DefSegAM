"""v9 채점 — 얇은 껍데기. 채점할 데이터셋의 자리만 바꿔 **v6 의 채점을 그대로 부른다.**

전부 학습한 모델 (`checkpoints/<run>/full/last.pt`) 을 어느 데이터셋의 레이어에서 채점할지를 `--data` 로 고른다:

    hbnu     HBNU 사람 GT 199 레이어
    legacy   기존 사람 GT 125 레이어
    s1       S1 의 데이터셋 (그려 넣기 세트 + DSCNN 라벨)

**이 점수는 성능이 아니다.** 전부 학습한 모델은 이 레이어들을 학습에서 봤다 — 얼마나 맞히는지 (암기 정도) 를 보는 값이고,
모델이 멀쩡히 학습됐는지, S3 뒤에 기존 GT 를 얼마나 잊었는지를 가늠하는 데 쓴다. 본 적 없는 레이어의 점수는 교차검증 실행에서 나온다 (PLAN_v9 §6).

결과는 `experiments/segmentation/v9_staged/figures/<run>/v6/full/fit-<data>_{native,resized}_last/` 에 쓴다 (v6 의 채점이 쓰는 형식 그대로).

사용 (CWD = DefSeg_AM 의 부모 폴더):
    python -m DefSeg_AM.experiments.segmentation.v9_staged.inference.evaluate --run-name <S3 의 run> --data hbnu
    python -m DefSeg_AM.experiments.segmentation.v9_staged.inference.evaluate --run-name <S3 의 run> --data legacy --max-layers 2     # 스모크
"""
from __future__ import annotations

import argparse
import sys

from .. import config_v9 as cfg
from ..data.stage_data import stage_root, use_root

DATA_STAGE = {"s1": "S1", "legacy": "S2", "hbnu": "S3"}


def main():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--data", type=str, required=True, choices=list(DATA_STAGE))
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--set", type=str, default=cfg.INSERT_SET)
    ap.add_argument("--rest", type=str, default="dscnn", choices=cfg.REST_MODES)
    ap.add_argument("--fold", type=str, default=None)
    ap.add_argument("--tag-prefix", type=str, default=None)
    known, rest = ap.parse_known_args()
    if known.fold is not None:
        raise SystemExit("FATAL: v9 의 fold 실행은 아직 없다 — 전부 학습한 모델만 채점한다")
    root, info = stage_root(DATA_STAGE[known.data], known.set, known.rest)
    use_root(root)
    tag = known.tag_prefix or f"fit-{known.data}"
    print(f"[v9] 채점: run {known.run_name} 의 전부 학습 모델 — 데이터 {root} ({info.get('kind')}). 학습에 쓴 레이어일 수 있다 (성능이 아니다)", flush=True)
    sys.argv = [sys.argv[0], "--run-name", known.run_name, "--tag-prefix", tag] + rest

    from ...v6_diva.inference import evaluate as v6_eval
    v6_eval.main()


if __name__ == "__main__":
    main()
