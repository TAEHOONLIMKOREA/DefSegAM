"""sj_V3 추가 학습 (F) — **이미 학습한 모델의 decoder 에서 이어**, 새 공정의 앞 레이어가 학습에 든 분할로 짧게 더 학습한다 (2026-12-20).

D (`training/train.py --fold f0_calib`) 는 "새 공정의 앞 레이어 한두 장에 라벨이 있으면 그 공정의 나머지가 오르는가" 를 처음부터 다시 학습해 (10,000 step · 2시간) 쟀다.
현장에서는 공정마다 처음부터 다시 학습할 수 없다 — 이 스크립트는 같은 것을 **기준선 J 의 가중치에서 이어 짧게** 한다:

  1. 모델을 만든 뒤 출발 가중치 (`--init-run` 의 `cv/<--init-fold>/last.pt` — 기본은 기준선 J 의 fold 0, EMA 가중치) 의 decoder 를 읽어 넣는다
  2. 분할은 D 와 같은 `f0_calib` (fold 0 의 학습 레이어 259 장 + 검증 공정 9 개의 앞 레이어 14 장)
  3. 일정만 짧다 — 기본 1,500 step · warmup 50 · 학습률 1e-4 (기준선은 10,000 step · 2.83e-4). 채점은 250 step 마다.
나머지 (백본 = 얼린 ViT-B/14 reg · 손실 = 가중 CE · 증강 · Copy-Paste · 추출 · EMA) 는 기준선 그대로다 (sj_V1 의 `--no-soma` 학습을 부른다).

**출발 모델이 이 분할의 검증 레이어를 학습에서 봤으면 멈춘다** (기준선 J 의 fold 0 은 보지 않았다 — 검증 51 장은 fold 0 의 검증 65 장의 부분집합이다).
optimizer · EMA · step 은 새로 시작한다 (EMA 는 출발 가중치에서 시작한다). 무엇에서 이었는지는 run 폴더의 `init_from.json` 에 남는다.

사용 (CWD = DefSeg_AM 의 부모 폴더). 사람 GT 만 학습한다 (생성 데이터 · DSCNN 예측 없음):
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.training.finetune --data joint
    torchrun --nproc_per_node=1 -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.training.finetune --data joint --quick      # 스모크
그 밖의 인자는 sj_V1 의 학습 스크립트로 넘어간다 (`--seed`, `--total-steps`, `--lr`, `--variant` …).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from .....common.models.model import DefSegModel
from ...sj_V1_soma import config_sjv1 as sj1cfg
from ...sj_V1_soma.training import train as base_train
from ...v6_diva import config_v6 as v6cfg
from .. import config_sjv3 as cfg

INIT_RUN = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"      # 기준선 J
INIT_FOLD = "f0"
DEFAULTS = {"--total-steps": "1500", "--warmup-steps": "50", "--lr": "1e-4", "--eval-every": "250", "--variant": "J-calibft"}


def main():
    rest = sys.argv[1:]
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    bad = [a for a in rest if a.startswith("--soma") or a in ("--no-soma", "--backbone-precision", "--no-grad-ckpt")]
    if bad:
        raise SystemExit(f"FATAL: sj_V3 는 얼린 백본만 돈다 — SoMA 쪽 인자를 주지 않는다: {bad}")
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--init-run", type=str, default=INIT_RUN)
    pre.add_argument("--init-fold", type=str, default=INIT_FOLD)
    pre.add_argument("--backbone", type=str, default=cfg.BASELINE_BACKBONE)
    pre.add_argument("--fold", type=str, default=cfg.CALIB_FOLD)
    pre.add_argument("--data", type=str, default="legacy")
    pre.add_argument("--quick", action="store_true")
    known, rest = pre.parse_known_args(rest)
    if known.data != "joint":
        raise SystemExit("FATAL: 추가 학습은 --data joint 의 분할로 돈다")
    if not cfg.register_calib_fold():
        raise SystemExit(f"FATAL: 분할 파일 {cfg.CALIB_SPLIT} 없음")
    if cfg.CALIB_FOLD not in base_train.JOINT_FOLDS:
        base_train.JOINT_FOLDS.append(cfg.CALIB_FOLD)
    layers = cfg.layers_for(known.backbone)

    init_ckpt = v6cfg.run_ckpt_dir(known.init_run, known.init_fold) / "last.pt"
    init_run_json = v6cfg.run_fig_dir(known.init_run, known.init_fold) / "run.json"
    if not init_ckpt.exists():
        raise SystemExit(f"FATAL: 출발 가중치 없음 — {init_ckpt}")
    # 출발 모델이 이 분할의 검증 레이어를 봤으면 멈춘다
    val_keys = set(json.loads(cfg.CALIB_SPLIT.read_text())["val"]) if known.fold == cfg.CALIB_FOLD else set()
    seen = set(json.loads(init_run_json.read_text()).get("train_samples") or []) if init_run_json.exists() else None
    if seen is None:
        raise SystemExit(f"FATAL: 출발 모델의 학습 목록을 확인할 수 없다 — {init_run_json} 없음")
    leak = sorted(val_keys & seen)
    if leak and not known.quick:
        raise SystemExit(f"FATAL: 출발 모델 {known.init_run} 이 이 분할의 검증 레이어 {len(leak)} 장을 학습에서 봤다 (예: {leak[:3]})")

    for k, v in DEFAULTS.items():
        if k not in rest and not (known.quick and k != "--variant"):
            rest = rest + [k, v]
    rest = rest + ["--data", "joint", "--fold", known.fold, "--backbone", known.backbone, "--no-soma"] + (["--quick"] if known.quick else [])

    sj1cfg.VERSION = cfg.VERSION
    v6cfg.INTERMEDIATE_LAYERS = tuple(layers)

    def make_model(args):
        model = DefSegModel(backbone_name=args.backbone, n_classes=v6cfg.N_CLASSES_V6, intermediate_layers=layers)
        ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        c = ckpt.get("config", {}) or {}
        if c.get("backbone") != args.backbone or tuple(c.get("intermediate_layers") or layers) != tuple(layers):
            raise SystemExit(f"FATAL: 출발 가중치의 백본 · 층 ({c.get('backbone')} · {c.get('intermediate_layers')}) 이 이 실행 ({args.backbone} · {list(layers)}) 과 다르다")
        model.load_trainable_state_dict(ckpt["model_state"])
        if os.environ.get("RANK", "0") == "0":
            print(f"[finetune] 출발 가중치: {init_ckpt}  (weights={ckpt.get('weights', '?')}, step={ckpt.get('step', '?')})", flush=True)
            try:
                fig = v6cfg.run_fig_dir(args.run_name or sj1cfg.default_run_name(args.backbone, args.img_size, args.variant, args.seed), args.fold)
                fig.mkdir(parents=True, exist_ok=True)
                (fig / "init_from.json").write_text(json.dumps({
                    "init_run": known.init_run, "init_fold": known.init_fold, "init_ckpt": str(init_ckpt), "init_weights": ckpt.get("weights"), "init_step": ckpt.get("step"),
                    "note": "decoder 의 출발 가중치. optimizer · EMA · step 은 새로 시작했다 (sj_V3 training/finetune.py)"}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            except Exception as e:                                # 기록을 못 남겨도 학습은 돈다
                print(f"[finetune] init_from.json 을 쓰지 못했다: {e}", flush=True)
        return model
    base_train.make_model = make_model

    sys.argv = [sys.argv[0]] + rest
    base_train.main()


if __name__ == "__main__":
    main()
