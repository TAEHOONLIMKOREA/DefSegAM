"""v9 교차검증의 채점 — 한 구성 · 단계 · fold 의 `last.pt` 를 그 fold 의 **검증 몫 둘** (HBNU · 기존 GT) 에서 채점한다 (PLAN_v9 §5.3 · §7).

    HBNU 의 fold k 검증 몫 (37 – 43 레이어)      목표 장비에서의 성능 — 주 지표
    기존 GT 의 fold k 검증 몫 (22 – 27 레이어)   기존 소스에서의 성능 — S3 뒤에 얼마나 잊었는가

어느 단계의 모델이든 두 곳에서 다 잰다. 그 fold 의 실행은 두 검증 몫을 모두 학습에서 보지 않았다:
    S1 (fold 없음 — `full/last.pt`)  사람 GT 를 하나도 보지 않았다          S2 (`cv/f<k>`)  기존 GT 의 검증 몫을 뗐고 HBNU 는 본 적이 없다
    S3 (`cv/f<k>`)  HBNU 의 검증 몫을 뗐고, 출발 가중치인 S2 가 기존 GT 의 검증 몫을 뗐다          J (`cv/f<k>`)  둘 다 뗐다

채점은 v6 의 함수 그대로다 (`score_model` · `dump_scores` — 원본 해상도와 1036², TTA · 후처리 없음). 달라지는 것은 표본을 고르는 법뿐이다:
v6 의 채점은 실행의 `run.json` 에서 검증 표본을 읽는데, 여기서는 **다른 데이터의 검증 몫** 도 재야 하므로 `splits/cv5_v1/<데이터>_f<k>.json` 에서 읽는다.
학습이 뗀 레이어가 그 목록과 같은지도 확인한다 (그 실행의 `run.json` — 다르면 멈춘다).

결과: experiments/segmentation/v9_staged/figures/<run>/v6/<full | cv/f<k>>/val-f<k>-<hbnu | legacy>_{native,resized}_last/{metrics.json, confusion_counts.npy, …}  (v6 의 채점과 같은 형식)

사용 (CWD = DefSeg_AM 의 부모 폴더, GPU 한 대 · 1 – 2분):
    python -m DefSeg_AM.experiments.segmentation.v9_staged.inference.evaluate_cv --variant GS --stage S3 --fold 0
    python -m DefSeg_AM.experiments.segmentation.v9_staged.inference.evaluate_cv --variant GS --stage S1 --fold 0          # S1 은 full/last.pt 를 fold 0 의 검증 몫에서
    # v6 · v7 의 fold 실행 (기존 GT 만 학습한 것) 을 HBNU 의 검증 몫에서 — fold 0 의 기존 GT 쪽이 v6 의 inlayer 다 (2026-12-15)
    python -m DefSeg_AM.experiments.segmentation.v9_staged.inference.evaluate_cv --run-name vitb14_reg_dpt_dual_sz1036_10cls_v7-N-s43 --fold 0 --data hbnu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .....common.models.model import round_to_patch
from ...v6_diva import config_v6 as v6cfg
from ...v6_diva.inference.evaluate import RESOLUTIONS, dump_scores, load_model, score_model
from .. import config_v9 as cfg
from ..data.stage_data import data_samples

EVAL_DATA = ("hbnu", "legacy")


def eval_tag(fold: int, data: str) -> str:
    return f"val-{cfg.cv_fold_name(fold)}-{data}"


def eval_dir(run_fig_dir: Path, fold: int, data: str, resolution: str) -> Path:
    return run_fig_dir / f"{eval_tag(fold, data)}_{resolution}_last"


def main():
    ap = argparse.ArgumentParser(description="v9 교차검증 — 한 구성 · 단계 · fold 의 모델을 그 fold 의 검증 몫 (HBNU · 기존 GT) 에서 채점")
    ap.add_argument("--variant", type=str, default=None, help="구성 (꼬리표): GS · S · J")
    ap.add_argument("--stage", type=str, default=None, choices=cfg.STAGES)
    ap.add_argument("--run-name", type=str, default=None,
                    help="v9 의 구성 대신 v6 · v7 의 실행을 채점한다 (--variant · --stage 를 주지 않는다). 기존 GT 의 같은 fold 로 배운 ckpt 를 읽는다")
    ap.add_argument("--fold", type=int, required=True, choices=list(range(cfg.CV_K)))
    ap.add_argument("--data", type=str, nargs="+", default=list(EVAL_DATA), choices=list(EVAL_DATA))
    ap.add_argument("--seed", type=int, default=v6cfg.RANDOM_SEED)
    ap.add_argument("--backbone", type=str, default=v6cfg.DINO_BACKBONE)
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--max-layers", type=int, default=None, help="스모크용: 앞 N 레이어만")
    ap.add_argument("--skip-existing", action="store_true", help="두 해상도의 metrics.json 이 이미 있는 데이터는 건너뛴다")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = round_to_patch(args.img_size, 14)
    if args.run_name:                                   # v6 · v7 의 실행 — 기존 GT 만 배웠으므로 단계 S2 와 같은 자리다
        if args.variant or args.stage:
            ap.error("--run-name 은 --variant · --stage 와 함께 주지 않는다")
        run_name, args.stage = args.run_name, "S2"
        fold_dir = cfg.LEGACY_CV_FOLDS[args.fold]
    else:
        if not (args.variant and args.stage):
            ap.error("--variant 와 --stage (또는 --run-name) 를 준다")
        run_name = cfg.default_run_name(args.backbone, img_size, args.variant, args.seed, args.stage)
        fold_dir = cfg.stage_fold(args.stage, args.fold)
    ckpt_path = v6cfg.run_ckpt_dir(run_name, fold_dir) / "last.pt"
    fig_dir = v6cfg.run_fig_dir(run_name, fold_dir)
    if not ckpt_path.is_file():
        ap.error(f"ckpt 없음: {ckpt_path} — 그 구성 · 단계 · fold 의 학습을 먼저 돈다")

    todo = [d for d in args.data
            if not (args.skip_existing and all((eval_dir(fig_dir, args.fold, d, r) / "metrics.json").is_file() for r in RESOLUTIONS))]
    if not todo:
        print(f"[v9-cv] {run_name} {v6cfg.run_tag(fold_dir)}: fold {args.fold} 의 채점이 이미 있다 — 건너뛴다")
        return

    # 학습이 뗀 레이어가 fold 목록과 같은가 (그 단계가 fold 로 배운 것일 때. 스모크의 run.json 은 일부만 담고 있어 보지 않는다)
    run_json = fig_dir / "run.json"
    if fold_dir is not None and run_json.is_file() and args.max_layers is None:
        rj = json.loads(run_json.read_text(encoding="utf-8"))
        want = sorted(json.loads(cfg.cv_list_file(cfg.STAGE_DATA[args.stage], args.fold).read_text(encoding="utf-8"))["val"])
        if not (rj.get("args", {}) or {}).get("quick") and sorted(rj["val_samples"]) != want:
            raise SystemExit(f"FATAL: {run_json} 의 검증 레이어 ({len(rj['val_samples'])}) 가 fold {args.fold} 의 목록 ({len(want)}) 과 다르다")

    model, ckpt = load_model(ckpt_path, device)
    img_size = round_to_patch(args.img_size, model.patch_size)
    for data in todo:
        keys = json.loads(cfg.cv_list_file(data, args.fold).read_text(encoding="utf-8"))["val"]
        by_key = {s.key: s for s in data_samples(data)}
        missing = [k for k in keys if k not in by_key]
        if missing:
            raise SystemExit(f"FATAL: fold {args.fold} 의 {data} 검증 목록의 표본이 데이터셋에 없다: {missing[:5]} …")
        samples = [by_key[k] for k in keys]
        if args.max_layers is not None:
            samples = samples[: args.max_layers]
        tag = eval_tag(args.fold, data)
        print(f"[v9-cv] {run_name} {v6cfg.run_tag(fold_dir)} → fold {args.fold} 의 {data} 검증 {len(samples)} 레이어 | img_size={img_size} | out={fig_dir}/{tag}_*")
        res = score_model(model, samples, img_size, device, RESOLUTIONS)[""]
        for r in RESOLUTIONS:
            meta = {
                "kind": "v9-cv", "checkpoint": str(ckpt_path),
                "ckpt_version": (ckpt.get("config", {}) or {}).get("version"), "ckpt_weights": ckpt.get("weights"), "ckpt_step": ckpt.get("step"),
                "run_name": run_name, "variant": args.variant, "stage": args.stage, "cv_fold": args.fold, "fold": fold_dir,
                "data": data, "tag": f"{tag}_{r}_last", "img_size": img_size, "tta": False, "postprocess": False, "resolution": r,
                "n_layers": len(samples), "samples": [s.key for s in samples],
            }
            print(f"\n################ {args.variant or run_name} {args.stage} · fold {args.fold} · {data} · {'원본 해상도' if r == 'native' else f'{img_size}²'} ################")
            dump_scores(res[r]["total"], res[r]["by_group"], eval_dir(fig_dir, args.fold, data, r), list(v6cfg.CLASS_NAMES_V6), None, meta,
                        title=f"{run_name} {v6cfg.run_tag(fold_dir)} / {tag} (human GT, {r})")


if __name__ == "__main__":
    main()
