"""sj_V3 채점 (D) — 공정 보정의 분할 (`splits/joint_f0_calib_v1.json`) 의 부분집합 셋에서 한 실행의 `last.pt` 를 채점한다.

    hbnu-seenproc     학습으로 한두 장을 옮긴 공정의 **남은 레이어** (23 장 · 9 공정)
    hbnu-unseenproc   옮기지 않은 공정의 레이어 (6 장 · 6 공정) — 어느 모델도 그 공정을 본 적이 없다
    legacy            기존 GT 의 fold 0 검증 몫 (22 장)

같은 부분집합을 두 모델에서 잰다 — **그 분할로 학습한 실행 (`…_sjV3-J-calib-…`, fold `f0_calib`)** 과 **견줄 실행 (기준선 J · sj_V3 의 ViT-L — fold `f0`)**.
견줄 실행은 fold 0 의 HBNU 검증 공정을 한 장도 보지 않았으므로 `hbnu-seenproc` 에서의 차이가 "그 공정을 한두 장 본 것" 의 값이다.
**실행이 학습에서 본 레이어가 부분집합에 있으면 멈춘다** (실행의 `run.json` 의 `train_samples` 와 겹치는지 본다).

채점하는 계산은 v6 의 함수 그대로다 (`score_model` · `dump_scores` — 원본 해상도와 1036², TTA · 후처리 없음). 모델은 sj_V1 의 `load_model` 로 읽는다 (ViT-L 의 층).

결과:  sj_V3 의 실행 →  experiments/segmentation/sj_V3_unseen_process/figures/<run>/v6/cv/<fold>/val-calib-<부분집합>_{native,resized}_last/
       그 밖의 실행 (기준선 J 등) →  experiments/segmentation/sj_V3_unseen_process/figures/calib_reference/<run>/<fold>/val-calib-<부분집합>_{native,resized}_last/
       (남의 실험 폴더에 쓰지 않는다.) 폴더마다 `metrics.json` (v6 의 형식) 과 공정별 혼동 행렬 `confusion_by_group.npz`.

사용 (CWD = DefSeg_AM 의 부모 폴더, GPU 한 대 · 1 – 2분):
    python -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.inference.evaluate_calib --run-name vitb14_reg_dpt_dual_sz1036_10cls_sjV3-J-calib-s42 --fold f0_calib
    python -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.inference.evaluate_calib --run-name vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J --fold f0        # 견줄 실행
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .....common.models.model import round_to_patch
from ...sj_V1_soma import config_sjv1 as sj1cfg
from ...sj_V1_soma.inference.evaluate import load_model
from ...v6_diva import config_v6 as v6cfg
from ...v6_diva.inference.evaluate import RESOLUTIONS, dump_scores, score_model
from ...v9_staged.data.stage_data import data_samples
from .. import config_sjv3 as cfg


def out_base(run_name: str, fold: str, out_root: Path | None) -> Path:
    if out_root is not None:
        return Path(out_root) / run_name / fold
    if f"_{cfg.VERSION}-" in run_name:
        return v6cfg.run_fig_dir(run_name, fold)
    return cfg.FIGURE_DIR / "calib_reference" / run_name / fold


def eval_dir(base: Path, subset: str, resolution: str) -> Path:
    return base / f"val-calib-{subset}_{resolution}_last"


def main():
    sj1cfg.install()
    ap = argparse.ArgumentParser(description="sj_V3 (D) — 한 실행의 last.pt 를 공정 보정의 분할의 부분집합에서 채점")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--fold", type=str, required=True, help="그 실행의 fold 폴더 이름 (f0_calib | f0 …) — checkpoints/<run>/cv/<fold>/last.pt")
    ap.add_argument("--subsets", type=str, nargs="+", default=list(cfg.CALIB_SUBSETS), choices=list(cfg.CALIB_SUBSETS))
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--max-layers", type=int, default=None, help="스모크용: 앞 N 레이어만")
    ap.add_argument("--out-root", type=str, default=None, help="결과를 쓸 곳을 바꾼다 (<out-root>/<run>/<fold>/…) — 스모크용")
    ap.add_argument("--skip-existing", action="store_true", help="두 해상도의 metrics.json 이 이미 있는 부분집합은 건너뛴다")
    args = ap.parse_args()

    if not cfg.CALIB_SPLIT.is_file():
        ap.error(f"분할 파일 없음: {cfg.CALIB_SPLIT} — data/calib_split.py 로 만든다")
    split = json.loads(cfg.CALIB_SPLIT.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = v6cfg.run_ckpt_dir(args.run_name, args.fold) / "last.pt"
    run_json = v6cfg.run_fig_dir(args.run_name, args.fold) / "run.json"
    if not ckpt_path.is_file():
        ap.error(f"ckpt 없음: {ckpt_path}")
    if not run_json.is_file():
        ap.error(f"실행 기록 없음: {run_json} — 그 실행이 어느 레이어를 학습했는지 확인할 수 없다")
    seen = set(json.loads(run_json.read_text(encoding="utf-8"))["train_samples"])
    seen_groups = {k.split("/")[0] for k in seen}
    base = out_base(args.run_name, args.fold, Path(args.out_root) if args.out_root else None)

    todo = [s for s in args.subsets
            if not (args.skip_existing and all((eval_dir(base, s, r) / "metrics.json").is_file() for r in RESOLUTIONS))]
    if not todo:
        print(f"[sjV3] {args.run_name} {v6cfg.run_tag(args.fold)}: 공정 보정 부분집합의 채점이 이미 있다 — 건너뛴다")
        return

    model, ckpt = load_model(ckpt_path, device)
    img_size = round_to_patch(args.img_size, model.patch_size)
    c = ckpt.get("config", {}) or {}
    by_key = {s.key: s for d in ("hbnu", "legacy") for s in data_samples(d)}
    for subset in todo:
        keys = list(split["subsets"][subset])
        leaked = sorted(set(keys) & seen)
        if leaked:
            raise SystemExit(f"FATAL: {args.run_name} {v6cfg.run_tag(args.fold)} 는 부분집합 {subset} 의 레이어 {len(leaked)} 장을 학습에서 봤다 "
                             f"({leaked[:3]} …) — 본 적 없는 레이어의 점수가 아니다")
        missing = [k for k in keys if k not in by_key]
        if missing:
            raise SystemExit(f"FATAL: 부분집합 {subset} 의 표본이 데이터셋에 없다: {missing[:5]} …")
        samples = [by_key[k] for k in keys]
        if args.max_layers is not None:
            samples = samples[: args.max_layers]
        n_proc_seen = sum(1 for s in samples if s.group in seen_groups)       # 그 레이어의 공정 (기존 GT 는 소스) 을 학습에서 본 레이어의 수
        tag = f"val-calib-{subset}"
        print(f"[sjV3] {args.run_name} {v6cfg.run_tag(args.fold)} → {subset} {len(samples)} 레이어 "
              f"(그 공정 · 소스의 다른 레이어를 학습에서 본 것 {n_proc_seen} 장) | img_size={img_size} | out={base}/{tag}_*")
        res = score_model(model, samples, img_size, device, RESOLUTIONS)[""]
        for r in RESOLUTIONS:
            meta = {
                "kind": "sj-calib", "checkpoint": str(ckpt_path), "ckpt_version": c.get("version"), "ckpt_weights": ckpt.get("weights"),
                "ckpt_step": ckpt.get("step"), "run_name": args.run_name, "variant": c.get("variant"), "train_data": c.get("data"),
                "backbone": c.get("backbone"), "intermediate_layers": c.get("intermediate_layers"),
                "fold": args.fold, "split": split["name"], "subset": subset, "tag": f"{tag}_{r}_last",
                "n_layers_process_seen_in_training": n_proc_seen,
                "img_size": img_size, "tta": False, "postprocess": False, "resolution": r,
                "n_layers": len(samples), "samples": [s.key for s in samples],
            }
            print(f"\n################ {args.run_name} · {subset} · {'원본 해상도' if r == 'native' else f'{img_size}²'} ################")
            out = eval_dir(base, subset, r)
            dump_scores(res[r]["total"], res[r]["by_group"], out, list(v6cfg.CLASS_NAMES_V6), None, meta,
                        title=f"{args.run_name} {v6cfg.run_tag(args.fold)} / {tag} (human GT, {r})")
            np.savez_compressed(out / "confusion_by_group.npz", **{g: np.asarray(cm) for g, cm in res[r]["by_group"].items()})


if __name__ == "__main__":
    main()
