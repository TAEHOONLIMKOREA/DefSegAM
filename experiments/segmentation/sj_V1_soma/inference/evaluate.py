"""sj_V1 채점 — sj 의 ckpt (SoMA 가 든 것 · 안 든 것) 를 읽어 **본 적 없는 사람 GT 레이어** 에서 채점한다.

채점하는 계산은 v6 의 함수 그대로다 (`score_model` · `dump_scores` — 원본 해상도와 1036², TTA · 후처리 없음). 여기서 하는 일은 둘이다:

1. `load_model` — ckpt 의 `config["soma"]` 를 보고 같은 SoMA 모델을 지어 (저장된 처음 값 A_init · B_init 으로 — SVD 를 다시 하지 않는다)
   decoder 와 SoMA 가중치를 읽어 넣는다. SoMA 가 없는 ckpt 는 v6 의 `load_model` 로 읽는다. 백본의 정밀도 (fp32 | bf16) 도 학습 때와 같게 둔다.
2. 검증 몫 고르기 — v9 의 교차검증 목록 (`v9_staged/splits/cv5_v1/<hbnu | legacy>_f<k>.json`) 의 fold k 를 두 데이터에서 다 잰다:
       HBNU 의 fold k 검증 몫 (fold 0 = 43 레이어)        기존 GT 의 fold k 검증 몫 (fold 0 = 22 레이어 = v6 의 `inlayer`)
   **실행이 학습에서 본 레이어가 그 목록에 있으면 멈춘다** (실행의 `run.json` 의 `train_samples` 와 겹치는지 본다) — 본 적 없는 레이어의 점수만 낸다.

결과: experiments/segmentation/sj_V1_soma/figures/<run>/v6/cv/<fold>/val-f<k>-<hbnu | legacy>_{native,resized}_last/{metrics.json, …}
      (v9 의 교차검증 채점과 같은 이름 · 같은 형식 — 기준선의 표와 바로 견준다)

사용 (CWD = DefSeg_AM 의 부모 폴더, GPU 한 대 · 1 – 2분):
    python -m DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate --run-name <run> --fold f0                 # joint 로 배운 실행
    python -m DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate --run-name <run> --fold inlayer            # 기존 GT 만 배운 실행
    python -m DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate --run-name <run> --fold loso_L21 --own-val # 그 실행이 뗀 검증 몫 (v6 의 채점 그대로)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .....common import config as common_cfg
from .....common.models.model import DefSegModel, round_to_patch
from ...v6_diva import config_v6 as v6cfg
from ...v6_diva.inference import evaluate as v6_eval
from ...v6_diva.inference.evaluate import RESOLUTIONS, dump_scores, score_model
from ...v9_staged import config_v9 as v9cfg
from ...v9_staged.data.stage_data import data_samples
from .. import config_sjv1 as cfg
from ..models.model_soma import SomaDefSegModel

EVAL_DATA = ("hbnu", "legacy")
_DEFAULT_LAYERS = tuple(int(v) for v in common_cfg.INTERMEDIATE_LAYERS)      # DefSegModel 의 기본값 — v6 의 `load_model` 이 짓는 층
_v6_load_model = v6_eval.load_model


def load_model(ckpt_path: Path, device: torch.device, n_classes: int = v6cfg.N_CLASSES_V6):
    """ckpt → (모델, ckpt dict). `config["soma"]` 가 있으면 SoMA 모델, 없으면 v6 의 읽기 그대로 (얼린 백본)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    c = ckpt.get("config", {}) or {}
    soma = c.get("soma")
    if not soma:
        # [sjV3, 2026-12-20] 꺼내는 층이 기본 (2, 5, 8, 11) 과 다른 백본 (ViT-L 은 5, 11, 17, 23) 은 그 층으로 짓는다.
        # v6 의 읽기는 언제나 기본 층으로 짓는다 — ViT-L 의 ckpt 를 그렇게 읽으면 **오류 없이 틀린 층의 특징을 쓴다** (decoder 의 모양이 같아서).
        layers = tuple(int(v) for v in (c.get("intermediate_layers") or ()))
        if not layers or layers == _DEFAULT_LAYERS:
            return _v6_load_model(ckpt_path, device, n_classes)
        if c.get("n_classes") != n_classes or c.get("schema") != v6cfg.SCHEMA_VERSION:
            raise ValueError(f"{ckpt_path}: n_classes={c.get('n_classes')} schema={c.get('schema')} — {v6cfg.SCHEMA_VERSION} {n_classes}-class 의 ckpt 가 아니다")
        model = DefSegModel(backbone_name=c.get("backbone", v6cfg.DINO_BACKBONE), n_classes=n_classes, intermediate_layers=layers).to(device)
        if max(layers) >= len(model.backbone.blocks):
            raise ValueError(f"{ckpt_path}: 꺼내는 층 {layers} 이 백본 {c.get('backbone')} 의 block 수 {len(model.backbone.blocks)} 를 넘는다")
        model.load_trainable_state_dict(ckpt["model_state"])
        model.eval()
        print(f"loaded {ckpt_path}  (version={c.get('version', '?')}, weights={ckpt.get('weights', '?')}, step={ckpt.get('step', '?')}, "
              f"img_size={c.get('img_size', '?')})  백본={c.get('backbone')}  꺼내는 층={list(layers)}")
        return model, ckpt
    if c.get("n_classes") != n_classes or c.get("schema") != v6cfg.SCHEMA_VERSION:
        raise ValueError(f"{ckpt_path}: n_classes={c.get('n_classes')} schema={c.get('schema')} — {v6cfg.SCHEMA_VERSION} {n_classes}-class 의 ckpt 가 아니다")
    state = ckpt["model_state"]
    model = SomaDefSegModel(
        backbone_name=c.get("backbone", v6cfg.DINO_BACKBONE), n_classes=n_classes,
        soma_rank=soma["rank"], soma_first_block=soma["first_block"], soma_targets=tuple(soma["targets"]),
        soma_bias=soma["bias"], soma_component=soma.get("component", "minor"),
        backbone_precision=soma.get("precision", "fp32"), soma_init_state=state,
    ).to(device)
    model.load_trainable_state_dict(state)
    model.eval()
    d = model.soma_drift()
    print(
        f"loaded {ckpt_path}  (version={c.get('version', '?')}, weights={ckpt.get('weights', '?')}, step={ckpt.get('step', '?')}, "
        f"img_size={c.get('img_size', '?')})  SoMA rank={soma['rank']} block {soma['first_block']}– "
        f"정밀도={soma.get('precision', 'fp32')}  ‖ΔW‖/‖W‖ 평균 {d['mean']:.4f} · 최대 {d['max']:.4f}"
    )
    return model, ckpt


def eval_dir(run_fig_dir: Path, cv_fold: int, data: str, resolution: str) -> Path:
    return run_fig_dir / f"val-{v9cfg.cv_fold_name(cv_fold)}-{data}_{resolution}_last"


def main():
    cfg.install()
    ap = argparse.ArgumentParser(description="sj_V1 — 한 실행의 last.pt 를 본 적 없는 사람 GT 레이어 (v9 의 fold 목록) 에서 채점")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--fold", type=str, required=True, help="그 실행의 fold 폴더 이름 (f0 … f4 | inlayer | loso_L21 …) — checkpoints/<run>/cv/<fold>/last.pt")
    ap.add_argument("--cv-fold", type=int, default=0, choices=list(range(v9cfg.CV_K)), help="채점할 검증 몫 — v9 의 fold 번호 (기본 0)")
    ap.add_argument("--data", type=str, nargs="+", default=list(EVAL_DATA), choices=list(EVAL_DATA))
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--max-layers", type=int, default=None, help="스모크용: 앞 N 레이어만")
    ap.add_argument("--skip-existing", action="store_true", help="두 해상도의 metrics.json 이 이미 있는 데이터는 건너뛴다")
    ap.add_argument("--own-val", action="store_true",
                    help="v9 의 목록 대신 그 실행이 뗀 검증 몫을 v6 의 채점 그대로 잰다 (기존 GT 만 배운 실행 — loso_L21 처럼 v9 의 목록과 다른 fold)")
    args, rest = ap.parse_known_args()

    if args.own_val:                                    # v6 의 evaluate 를 그대로 — 모델 읽기만 바꿔 끼운다
        v6_eval.load_model = load_model
        sys.argv = [sys.argv[0], "--run-name", args.run_name, "--fold", args.fold, "--img-size", str(args.img_size)] \
            + (["--max-layers", str(args.max_layers)] if args.max_layers is not None else []) + rest
        v6_eval.main()
        return
    if rest:
        ap.error(f"모르는 인자: {rest}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = v6cfg.run_ckpt_dir(args.run_name, args.fold) / "last.pt"
    fig_dir = v6cfg.run_fig_dir(args.run_name, args.fold)
    if not ckpt_path.is_file():
        ap.error(f"ckpt 없음: {ckpt_path}")
    run_json = fig_dir / "run.json"
    if not run_json.is_file():
        ap.error(f"실행 기록 없음: {run_json} — 그 실행이 어느 레이어를 학습했는지 확인할 수 없다")
    rj = json.loads(run_json.read_text(encoding="utf-8"))
    seen = set(rj["train_samples"])

    todo = [d for d in args.data
            if not (args.skip_existing and all((eval_dir(fig_dir, args.cv_fold, d, r) / "metrics.json").is_file() for r in RESOLUTIONS))]
    if not todo:
        print(f"[sj] {args.run_name} {v6cfg.run_tag(args.fold)}: fold {args.cv_fold} 의 채점이 이미 있다 — 건너뛴다")
        return

    model, ckpt = load_model(ckpt_path, device)
    img_size = round_to_patch(args.img_size, model.patch_size)
    c = ckpt.get("config", {}) or {}
    for data in todo:
        keys = json.loads(v9cfg.cv_list_file(data, args.cv_fold).read_text(encoding="utf-8"))["val"]
        leaked = sorted(set(keys) & seen)
        if leaked:
            raise SystemExit(f"FATAL: {args.run_name} {v6cfg.run_tag(args.fold)} 는 fold {args.cv_fold} 의 {data} 검증 레이어 {len(leaked)} 장을 학습에서 봤다 "
                             f"({leaked[:3]} …) — 본 적 없는 레이어의 점수가 아니다")
        by_key = {s.key: s for s in data_samples(data)}
        missing = [k for k in keys if k not in by_key]
        if missing:
            raise SystemExit(f"FATAL: fold {args.cv_fold} 의 {data} 검증 목록의 표본이 데이터셋에 없다: {missing[:5]} …")
        samples = [by_key[k] for k in keys]
        if args.max_layers is not None:
            samples = samples[: args.max_layers]
        tag = f"val-{v9cfg.cv_fold_name(args.cv_fold)}-{data}"
        print(f"[sj] {args.run_name} {v6cfg.run_tag(args.fold)} → fold {args.cv_fold} 의 {data} 검증 {len(samples)} 레이어 | img_size={img_size} | out={fig_dir}/{tag}_*")
        res = score_model(model, samples, img_size, device, RESOLUTIONS)[""]
        for r in RESOLUTIONS:
            meta = {
                "kind": "sj-cv", "checkpoint": str(ckpt_path), "ckpt_version": c.get("version"), "ckpt_weights": ckpt.get("weights"),
                "ckpt_step": ckpt.get("step"), "run_name": args.run_name, "variant": c.get("variant"), "train_data": c.get("data"),
                "soma": c.get("soma"), "cv_fold": args.cv_fold, "fold": args.fold, "data": data, "tag": f"{tag}_{r}_last",
                "img_size": img_size, "tta": False, "postprocess": False, "resolution": r,
                "n_layers": len(samples), "samples": [s.key for s in samples],
            }
            print(f"\n################ {args.run_name} · fold {args.cv_fold} · {data} · {'원본 해상도' if r == 'native' else f'{img_size}²'} ################")
            dump_scores(res[r]["total"], res[r]["by_group"], eval_dir(fig_dir, args.cv_fold, data, r), list(v6cfg.CLASS_NAMES_V6), None, meta,
                        title=f"{args.run_name} {v6cfg.run_tag(args.fold)} / {tag} (human GT, {r})")


if __name__ == "__main__":
    main()
