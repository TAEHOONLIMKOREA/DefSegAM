"""sj_V3 학습 — 기준선 J 에서 **백본 (B)** 또는 **fold (D)** 하나만 바꾼 것 (README.md). sj_V1 의 학습 스크립트를 그대로 부르는 얇은 껍데기다.

이 프로세스 안에서만 넷을 바꾼다:
  1. sj_V1 의 학습이 모델을 만드는 함수 (`make_model`) → 얼린 백본 + **그 백본에 맞는 층** (`config_sjv3.BACKBONE_LAYERS` — ViT-L 은 5 · 11 · 17 · 23) 을 꺼내는 `DefSegModel`
  2. v6 설정의 `INTERMEDIATE_LAYERS` → 그 층 (ckpt · run.json 의 `config["intermediate_layers"]` 에 남는다 — 읽을 때 sj_V1 의 `load_model` 이 본다)
  3. fold 표에 `f0_calib` 을 올린다 (D 의 분할 — `data/calib_split.py` 가 만든 `splits/joint_f0_calib_v1.json`)
  4. sj_V1 설정의 `VERSION` → `sjV3` (run 이름 · ckpt 의 기록)
나머지 (decoder · 손실 = 가중 CE · 데이터 · 증강 · Copy-Paste · 추출 · 일정 · EMA · 채점) 는 sj_V1 의 `--no-soma` = 기준선 그대로다.

- 백본은 **언제나 얼린 채** 다 (`--no-soma` 를 넣어 부른다. SoMA 는 2026-12-19 에 접었다). `--soma…` 인자를 주면 멈춘다.
- `--backbone` 의 기본은 `dinov2_vitl14` (B). **`--backbone dinov2_vitb14_reg` 으로 fold `f0` 을 돌리면 기준선 J 와 같은 계산이다** (스모크의 기준).
- D 는 `--backbone dinov2_vitb14_reg --fold f0_calib` — 꼬리표의 기본이 `J-calib` 이 된다.

**ViT-L 의 ckpt 는 sj_V1 의 `inference.evaluate.load_model` 로 읽는다** — v6 의 `load_model` 은 기본 층 (2, 5, 8, 11) 으로 지어 오류 없이 틀린 특징을 쓴다.

사용 (CWD = DefSeg_AM 의 부모 폴더) — 풀런은 compose 로 돌린다 (docker/README.md). 둘 다 사람 GT 만 학습한다 (생성 데이터 · DSCNN 예측 없음):
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.training.train --data joint --fold f0                                   # B
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.training.train --data joint --fold f0_calib --backbone dinov2_vitb14_reg   # D
    torchrun --nproc_per_node=1 -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.training.train --data joint --fold f0 --quick                           # 스모크
그 밖의 인자는 sj_V1 의 학습 스크립트로 그대로 넘어간다 (`--seed`, `--variant`, `--total-steps` …).
"""
from __future__ import annotations

import argparse
import sys

from .....common.models.model import DefSegModel
from ...sj_V1_soma import config_sjv1 as sj1cfg
from ...sj_V1_soma.training import train as base_train
from ...v6_diva import config_v6 as v6cfg
from .. import config_sjv3 as cfg


def main():
    rest = sys.argv[1:]
    if "-h" in rest or "--help" in rest:
        print(__doc__)
        print(f"sj_V3 의 인자: --backbone {{{' | '.join(cfg.BACKBONE_LAYERS)}}} (기본 {cfg.BACKBONE})   --fold … | {cfg.CALIB_FOLD} (D 의 분할)\n"
              "아래는 sj_V1 의 학습 스크립트가 받는 인자다.\n")
    bad = [a for a in rest if a.startswith("--soma") or a in ("--no-soma", "--backbone-precision", "--no-grad-ckpt")]
    if bad:
        raise SystemExit(f"FATAL: sj_V3 는 얼린 백본만 돈다 — SoMA 쪽 인자를 주지 않는다: {bad}")

    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--backbone", type=str, default=cfg.BACKBONE)
    pre.add_argument("--fold", type=str, default=None)
    pre.add_argument("--data", type=str, default="legacy")
    pre.add_argument("--variant", type=str, default=None)
    known = pre.parse_known_args(rest)[0]
    layers = cfg.layers_for(known.backbone)
    if "--backbone" not in rest:
        rest = rest + ["--backbone", known.backbone]
    rest = rest + ["--no-soma"]

    # ── D 의 fold ──
    if cfg.register_calib_fold():
        if cfg.CALIB_FOLD not in base_train.JOINT_FOLDS:
            base_train.JOINT_FOLDS.append(cfg.CALIB_FOLD)
    elif known.fold == cfg.CALIB_FOLD:
        raise SystemExit(f"FATAL: 분할 파일 {cfg.CALIB_SPLIT} 없음 — `python -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.data.calib_split` 로 만든다")
    if known.fold == cfg.CALIB_FOLD:
        if known.data != "joint":
            raise SystemExit(f"FATAL: fold {cfg.CALIB_FOLD} 은 --data joint 의 분할이다")
        if known.variant is None:
            rest = rest + ["--variant", "J-calib"]

    # ── 이 프로세스 안에서만 바꿔 끼운다 ──
    sj1cfg.VERSION = cfg.VERSION
    v6cfg.INTERMEDIATE_LAYERS = tuple(layers)

    def make_model(args):
        model = DefSegModel(backbone_name=args.backbone, n_classes=v6cfg.N_CLASSES_V6, intermediate_layers=layers)
        n_blocks = len(model.backbone.blocks)
        if max(layers) != n_blocks - 1:
            raise SystemExit(f"FATAL: 백본 {args.backbone} 의 block 은 {n_blocks} 개인데 꺼내는 층이 {layers} 다 — 마지막 block 에서 끝나야 한다")
        return model
    base_train.make_model = make_model

    sys.argv = [sys.argv[0]] + rest
    base_train.main()


if __name__ == "__main__":
    main()
