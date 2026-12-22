"""sj_V2 학습 — 기준선의 **손실** 을 바꾼 것 (README.md). sj_V1 의 학습 스크립트를 그대로 부르는 얇은 껍데기다.

이 프로세스 안에서만 셋을 바꾼다:
  1. v6 설정의 클래스 가중치 상한 (`CLASS_WEIGHT_CLIP`, 기준선 10) → `--weight-clip` (가중치를 아예 빼려면 `--no-class-weight`)
  2. sj_V1 의 학습이 손실을 만드는 함수 (`make_criterion`) → `models/losses.py` 의 것 (`--loss`)
  3. sj_V1 설정의 `VERSION` → `sjV2` (run 이름 · ckpt 의 기록)
나머지 (데이터 · fold · 증강 · Copy-Paste · 추출 · 일정 · EMA · 채점) 는 sj_V1 · 기준선 그대로다.

- 백본은 **기본이 얼린 것** 이다 (`--no-soma` 를 넣어 부른다 — 기준선과 손실만 다르다). `--soma` 를 주면 sj_V1 의 SoMA 를 함께 건다.
- `--loss ce` (가중치 상한은 기본이 기준선의 10) = 기준선과 같은 계산이다 (스모크의 기준).
- 손실의 설정은 ckpt · run.json 의 `config["loss"]` 와 `config["class_weight_clip"]` 에 남는다.

사용 (CWD = DefSeg_AM 의 부모 폴더) — 풀런은 compose 로 돌린다 (docker/README.md):
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.training.train --data joint --fold f0 --loss ce+lovasz
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.training.train --data joint --fold f0 --loss ce+tversky --tversky-fn 0.7 --tversky-fp 0.3
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.training.train --data joint --fold f0 --loss ce --weight-clip 3
    torchrun --nproc_per_node=1 -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.training.train --data joint --fold f0 --loss ce+lovasz --quick
그 밖의 인자는 sj_V1 의 학습 스크립트로 그대로 넘어간다 (`--seed`, `--variant`, `--backbone-precision`, `--soma-rank` …).
"""
from __future__ import annotations

import argparse
import sys

from ...sj_V1_soma import config_sjv1 as sj1cfg
from ...sj_V1_soma.training import train as base_train
from ...v6_diva import config_v6 as v6cfg
from .. import config_sjv2 as cfg
from ..models.losses import LOSSES, make_criterion as build_criterion


def main():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--loss", type=str, default=cfg.LOSS, choices=list(LOSSES))
    ap.add_argument("--weight-clip", type=float, default=cfg.WEIGHT_CLIP)
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--lovasz-weight", type=float, default=cfg.LOVASZ_WEIGHT)
    ap.add_argument("--ohem-thresh", type=float, default=cfg.OHEM_THRESH)
    ap.add_argument("--ohem-min-kept", type=int, default=cfg.OHEM_MIN_KEPT)
    ap.add_argument("--tversky-weight", type=float, default=cfg.TVERSKY_WEIGHT)
    ap.add_argument("--tversky-fp", type=float, default=cfg.TVERSKY_FP, help="잘못 칠한 화소 (FP) 의 무게")
    ap.add_argument("--tversky-fn", type=float, default=cfg.TVERSKY_FN, help="놓친 화소 (FN) 의 무게 — FP 의 것보다 크면 재현율 쪽")
    ap.add_argument("--tversky-gamma", type=float, default=cfg.TVERSKY_GAMMA)
    ap.add_argument("--soma", action="store_true")
    own, rest = ap.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print(__doc__)
        print("sj_V2 의 인자: --loss {" + " | ".join(LOSSES) + f"}} (기본 {cfg.LOSS})  --weight-clip <상한> (기본 {cfg.WEIGHT_CLIP:g}, 기준선 {cfg.BASELINE_WEIGHT_CLIP:g})  "
              f"--no-class-weight  --lovasz-weight (기본 {cfg.LOVASZ_WEIGHT:g})  --ohem-thresh (기본 {cfg.OHEM_THRESH})  --ohem-min-kept (장당, 기본 {cfg.OHEM_MIN_KEPT})  "
              f"--tversky-weight (기본 {cfg.TVERSKY_WEIGHT:g})  --tversky-fp / --tversky-fn (기본 {cfg.TVERSKY_FP:g} / {cfg.TVERSKY_FN:g})  --tversky-gamma (기본 {cfg.TVERSKY_GAMMA:g})  --soma\n"
              "아래는 sj_V1 의 학습 스크립트가 받는 인자다.\n")
    if "--no-soma" in rest:
        raise SystemExit("FATAL: sj_V2 는 기본이 얼린 백본이다 — --no-soma 를 주지 않는다 (SoMA 를 걸려면 --soma)")
    if not own.soma:
        rest = rest + ["--no-soma"]

    # 꼬리표의 기본값: <J|L>-<frozen|soma[-bf16]>-<가중치>-<손실>
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--data", type=str, default="legacy")
    pre.add_argument("--backbone-precision", type=str, default="fp32")
    pre.add_argument("--variant", type=str, default=None)
    known = pre.parse_known_args(rest)[0]
    clip = None if own.no_class_weight else float(own.weight_clip)
    if known.variant is None:
        rest = rest + ["--variant", f"{sj1cfg.default_variant(known.data, own.soma, known.backbone_precision)}-{cfg.loss_tag(own.loss, clip, own.tversky_fn)}"]

    # ── 이 프로세스 안에서만 바꿔 끼운다 ──
    sj1cfg.VERSION = cfg.VERSION
    if clip is not None:
        v6cfg.CLASS_WEIGHT_CLIP = clip
    loss_cfg = {"name": own.loss, "class_weight": clip is not None, "weight_clip": clip,
                "lovasz_weight": own.lovasz_weight if own.loss.endswith("+lovasz") else None,
                "ohem": {"thresh": own.ohem_thresh, "min_kept_per_image": own.ohem_min_kept} if own.loss.startswith("ohem") else None,
                "tversky": {"weight": own.tversky_weight, "fp_weight": own.tversky_fp, "fn_weight": own.tversky_fn, "gamma": own.tversky_gamma}
                if own.loss.endswith("+tversky") else None}
    base_train.EXTRA_CONFIG["loss"] = loss_cfg

    def make_criterion(args, class_weights):
        return build_criterion(own.loss, class_weights if clip is not None else None, v6cfg.IGNORE_INDEX,
                               own.lovasz_weight, own.ohem_thresh, own.ohem_min_kept,
                               own.tversky_weight, own.tversky_fp, own.tversky_fn, own.tversky_gamma)
    base_train.make_criterion = make_criterion

    sys.argv = [sys.argv[0]] + rest
    base_train.main()


if __name__ == "__main__":
    main()
