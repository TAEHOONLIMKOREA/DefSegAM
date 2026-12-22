"""v9 학습 — 단계 하나를 돈다. 얇은 껍데기다: 데이터셋의 자리와 출발 가중치만 정해 주고 **v7 의 학습을 그대로 부른다** (PLAN_v9 §5).

    S1  생성 세트 (진짜 ORNL 사진 + 그려 넣은 SE · DB · RH, 나머지 화소는 DSCNN 라벨)
    S2  기존 사람 GT (125 레이어)
    S3  HBNU 사람 GT (199 레이어)
    J   두 사람 GT 를 섞은 것 (기준선 — 단계를 나누지 않는다)

구성 (꼬리표 `--variant`) 이 단계의 순서와 출발 가중치를 정한다 (`config_v9.CONFIGS`):
    GS  S1 → S2 → S3     요청하신 구성
    S   S2 → S3          생성 단계 없이
    J   J                섞어 한 번에
    JGU · JGD   J        J 에 생성 데이터 (그려 넣기 세트) 를 도메인 하나로 더 섞는다 — v7 의 합성 도메인 그대로 (추출의 몫 `--gen-share`, 기본 0.3).
                         JGU 는 세트의 라벨 가운데 넣은 자리만, JGD 는 나머지 화소를 DSCNN 라벨로 채운 것을 쓴다. 생성 데이터는 언제나 학습 쪽이다
맨 앞 단계는 decoder 무작위 초기값에서, 그 뒤의 단계는 앞 단계의 `last.pt` (EMA 사본) 에서 시작한다.

단계마다 달라지는 것은 **데이터와 출발 가중치뿐이다.** 모델 · 해상도 · 증강 · 손실 · 학습률 · 길이 (10,000 step) 는 v6 와 같다.
넘기는 것은 가중치뿐이고, 학습률 일정 · optimizer · EMA 는 단계마다 새로 시작한다. 클래스 가중치와 추출 비중은 그 단계의 데이터로 다시 구한다.

**fold (`--fold 0 … 4`) — 교차검증 실행** (PLAN_v9 §4 · §6.1). 그 fold 의 검증 몫을 빼고 학습한다:
    S2 는 기존 GT 의 fold k 검증 몫을, S3 은 HBNU 의 fold k 검증 몫을, J 는 둘 다를 뗀다 (`splits/cv5_v1/` 의 목록). S1 은 fold 가 없다 (사람 GT 를 쓰지 않는다).
    실행은 `checkpoints/<run>/cv/f<k>/` 에 놓이고, 출발 가중치는 같은 fold 의 앞 단계에서 찾는다 (앞 단계가 S1 이면 `full/`).
`--fold` 를 주지 않으면 전부 학습이다 (배포할 모델 — 검증 몫이 없어 학습 중의 검증 점수가 없다).

**`--reuse <ckpt>`** — 이 단계를 학습하지 않고 이미 있는 모델을 그 결과로 삼는다 (링크를 건다). 구성 S 의 fold 0 의 S2 가 v6 의 `inlayer` 실행과
같은 학습이라 (기존 GT 103 레이어, 무작위 초기값, seed 42) 다시 돌지 않으려는 것이다 (PLAN_v9 §6.1). 그 모델의 검증 레이어가 이 fold 의 것과 같은지 확인한다.

껍데기가 하는 일:
  1. 단계의 데이터셋을 이 프로세스의 사람 GT 로 삼는다 (`data/stage_data.py`)
  2. fold 가 있으면 그 단계 · fold 의 검증 목록을 v6 의 fold 표에 `f<k>` 로 올린다
  3. 출발 가중치를 정한다 — `--init auto` (기본) | `none` | ckpt 경로. v7 의 학습이 모델을 만드는 자리에 "만든 뒤 가중치를 읽어 넣는" 함수를 끼운다
  4. run 이름을 `<backbone>_dpt_dual_sz<img>_10cls_v9-<꼬리표>-s<seed>-<단계>` 로 준다
  5. 그림 폴더에 `stage.json` 을 남긴다 (단계 · fold · 데이터 · 출발 가중치)
  6. 나머지 인자를 그대로 넘겨 `DefSeg_AM.experiments.segmentation.v7_aug.training.train` 의 `main()` 을 부른다. S1 은 Copy-Paste 를 끈다

산출물 (v6 · v7 과 같은 배치):
    checkpoints/<run>/<full | cv/f<k>>/{last.pt, last_raw.pt, (fold 실행은 best.pt 도)}
    experiments/segmentation/v9_staged/figures/<run>/v6/<full | cv/f<k>>/{run.json, curve.csv, result.json, stage.json}

사용 (CWD = DefSeg_AM 의 부모 폴더) — 풀런은 compose 로 돌린다 (docker/README.md):
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.v9_staged.training.train --stage S3                              # 전부 학습
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.v9_staged.training.train --stage S3 --variant S --fold 0         # 교차검증
    torchrun --nproc_per_node=4 -m DefSeg_AM.experiments.segmentation.v9_staged.training.train --stage J --variant J --fold 0
    torchrun --nproc_per_node=1 -m DefSeg_AM.experiments.segmentation.v9_staged.training.train --stage S3 --init none --quick          # 스모크
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from .....common.models.model import round_to_patch
from ...v6_diva import config_v6 as v6cfg
from .. import config_v9 as cfg
from ..data.stage_data import install_joint, stage_root, use_root

DINO_PATCH = 14          # DINOv2 의 patch 크기 — v7 의 학습이 img_size 를 이 배수로 맞춘다 (run 이름에 그 값이 들어간다)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def resolve_init(init: str, stage: str, backbone: str, img_size: int, variant: str, seed: int, fold: int | None) -> Path | None:
    """`--init` → 출발 가중치의 파일 (없으면 None = decoder 무작위 초기값)."""
    if init == "none":
        return None
    if init == "auto":
        prev = cfg.prev_stage(variant, stage)
        if prev is None:
            return None
        path = cfg.stage_ckpt(backbone, img_size, variant, seed, prev, fold)
        if not path.is_file():
            raise SystemExit(f"FATAL: 단계 {stage} 의 출발 가중치 {path} 없음 — 단계 {prev} 를 먼저 학습한다. "
                             f"(앞 단계 없이 시작하려면 --init none, 다른 모델에서 시작하려면 --init <ckpt 경로>)")
        return path
    path = Path(init)
    if not path.is_file():
        raise SystemExit(f"FATAL: --init 의 파일 {path} 없음")
    return path


def install_init(v7_train, init_path: Path, backbone: str) -> dict:
    """v7 의 학습이 모델을 만들 때 `init_path` 의 가중치를 읽어 넣게 한다 → 그 ckpt 의 요약."""
    import torch

    from .....common.models.model import DefSegModel

    ck = torch.load(init_path, map_location="cpu", weights_only=False)
    c = ck.get("config", {}) or {}
    if c.get("n_classes") != v6cfg.N_CLASSES_V6 or c.get("schema") != v6cfg.SCHEMA_VERSION:
        raise SystemExit(f"FATAL: {init_path} 는 {v6cfg.SCHEMA_VERSION} {v6cfg.N_CLASSES_V6}-class 의 ckpt 가 아니다 "
                         f"(n_classes={c.get('n_classes')}, schema={c.get('schema')})")
    if c.get("backbone") not in (None, backbone):
        raise SystemExit(f"FATAL: {init_path} 의 backbone ({c.get('backbone')}) 이 지금의 것 ({backbone}) 과 다르다")
    state = ck["model_state"]

    def build(*args, **kwargs):
        model = DefSegModel(*args, **kwargs)
        want = set(model.trainable_state_dict().keys())
        if set(state.keys()) != want:
            miss, extra = sorted(want - set(state.keys()))[:3], sorted(set(state.keys()) - want)[:3]
            raise SystemExit(f"FATAL: {init_path} 의 가중치 이름이 모델과 다르다 (없는 것 {miss}, 남는 것 {extra})")
        model.load_trainable_state_dict(state)
        return model

    v7_train.DefSegModel = build
    return {"path": str(init_path), "sha256": _sha256(init_path), "weights": ck.get("weights"), "step": ck.get("step"),
            "version": c.get("version"), "variant": c.get("variant"), "n_tensors": len(state)}


def reuse_as_stage(src: Path, stage: str, fold: int | None, run_name: str, variant: str, seed: int) -> None:
    """이미 있는 모델 `src` 를 이 단계의 결과로 삼는다 — `last.pt` 를 그 파일로 가는 링크로 둔다 (학습하지 않는다)."""
    import torch

    if not src.is_file():
        raise SystemExit(f"FATAL: --reuse 의 파일 {src} 없음")
    ck = torch.load(src, map_location="cpu", weights_only=False)
    c = ck.get("config", {}) or {}
    if c.get("n_classes") != v6cfg.N_CLASSES_V6 or c.get("schema") != v6cfg.SCHEMA_VERSION:
        raise SystemExit(f"FATAL: {src} 는 {v6cfg.SCHEMA_VERSION} {v6cfg.N_CLASSES_V6}-class 의 ckpt 가 아니다")
    if c.get("init_from") not in (None, "none"):
        raise SystemExit(f"FATAL: {src} 는 다른 모델에서 이어 학습한 것이다 (init_from={c.get('init_from')}) — 무작위 초기값에서 배운 모델만 다시 쓴다")
    src_val = None
    if fold is not None:                             # 그 모델이 뗀 검증 레이어가 이 fold 의 것과 같아야 한다
        want = sorted(json.loads(cfg.cv_list_file(cfg.STAGE_DATA[stage], fold).read_text(encoding="utf-8"))["val"])
        parts = src.resolve().parts                  # …/checkpoints/<run>/cv/<fold>/last.pt → <그 run 의 실험>/figures/<run>/v6/cv/<fold>/run.json
        i = len(parts) - 1 - parts[::-1].index("checkpoints")
        run_json = v6cfg.run_figure_dir(parts[i + 1]) / "v6" / Path(*parts[i + 2:-1]) / "run.json"
        if not run_json.is_file():
            raise SystemExit(f"FATAL: {src} 의 실행 기록 {run_json} 없음 — 그 모델이 어느 레이어를 뗐는지 확인할 수 없다")
        src_val = sorted(json.loads(run_json.read_text(encoding="utf-8"))["val_samples"])
        if src_val != want:
            raise SystemExit(f"FATAL: {src} 가 뗀 검증 레이어 ({len(src_val)}) 가 fold {fold} 의 것 ({len(want)}) 과 다르다 — 다시 쓸 수 없다")
    ckpt_dir = v6cfg.run_ckpt_dir(run_name, cfg.stage_fold(stage, fold))
    fig_dir = v6cfg.run_fig_dir(run_name, cfg.stage_fold(stage, fold))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    link = ckpt_dir / "last.pt"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(src.resolve(), ckpt_dir.resolve()))     # 상대 링크 — 호스트와 컨테이너에서 모두 풀린다
    (fig_dir / "stage.json").write_text(json.dumps({
        "version": cfg.VERSION, "stage": stage, "variant": variant, "seed": seed, "fold": fold, "run_name": run_name,
        "reused_from": {"path": str(src), "sha256": _sha256(src), "weights": ck.get("weights"), "step": ck.get("step"),
                        "version": c.get("version"), "seed": c.get("seed"), "n_val": None if src_val is None else len(src_val)},
        "note": "이 단계는 학습하지 않았다 — last.pt 는 reused_from 의 모델로 가는 링크다 (같은 데이터 · 같은 fold · 무작위 초기값에서 배운 모델)",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[v9] 단계 {stage}" + (f" fold {fold}" if fold is not None else "") + f" — 학습하지 않고 {src} 를 쓴다 "
          f"({ck.get('weights')}, step {ck.get('step')}) → {link}", flush=True)


def main():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--stage", type=str, required=True, choices=cfg.STAGES)
    ap.add_argument("--init", type=str, default="auto", help="auto (그 구성의 앞 단계의 last.pt) | none (무작위 초기값) | ckpt 경로")
    ap.add_argument("--variant", type=str, default=cfg.DEFAULT_VARIANT, help="꼬리표 (= 구성: GS · S · J) — run 이름에 붙고 단계의 순서를 정한다")
    ap.add_argument("--fold", type=int, default=None, choices=list(range(cfg.CV_K)), help="교차검증의 fold — 그 fold 의 검증 몫을 빼고 학습한다. 없으면 전부 학습")
    ap.add_argument("--reuse", type=str, default=None, help="학습하지 않고 이 ckpt 를 이 단계의 결과로 삼는다 (링크)")
    ap.add_argument("--set", type=str, default=cfg.INSERT_SET, help="S1 (과 구성 JGU · JGD) 의 그려 넣기 세트")
    ap.add_argument("--rest", type=str, default="dscnn", choices=cfg.REST_MODES, help="S1 의 나머지 화소의 라벨 (구성 JGU · JGD 는 꼬리표가 정한다)")
    ap.add_argument("--gen-share", type=float, default=cfg.GEN_SHARE, help="구성 JGU · JGD: 추출에서 생성 데이터의 몫")
    # 아래는 run 이름을 정하려고 읽기만 한다 — 그대로 v7 의 학습에 넘긴다
    ap.add_argument("--seed", type=int, default=v6cfg.RANDOM_SEED)
    ap.add_argument("--backbone", type=str, default=v6cfg.DINO_BACKBONE)
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synth-set", type=str, default=None)
    ap.add_argument("--no-copy-paste", action="store_true")
    known, rest = ap.parse_known_args()
    if known.synth_set:
        raise SystemExit("FATAL: --synth-set 은 v7 의 것이다 — v9 의 생성 데이터는 S1 의 데이터셋으로 들어간다 (--set)")
    if known.fold is not None and known.stage == "S1":
        raise SystemExit("FATAL: S1 은 fold 가 없다 — 사람 GT 를 쓰지 않으므로 한 번만 학습한다 (--fold 를 빼고 돈다)")
    if known.variant in cfg.CONFIGS and known.stage not in cfg.CONFIGS[known.variant]:
        raise SystemExit(f"FATAL: 구성 {known.variant} 에는 단계 {known.stage} 가 없다 (단계: {cfg.CONFIGS[known.variant]})")

    root, info = stage_root(known.stage, known.set, known.rest)
    use_root(root)
    img_size = round_to_patch(224 if known.quick else known.img_size, DINO_PATCH)
    run_name = known.run_name or cfg.default_run_name(known.backbone, img_size, known.variant, known.seed, known.stage)
    fold_name = cfg.register_cv_fold(known.stage, known.fold) if known.fold is not None else None
    # 구성 JGU · JGD — 생성 데이터를 섞는다. S1 이 쓰는 것과 같은 데이터셋 (세트의 사진 + 라벨) 을 v7 의 합성 도메인으로 넣는다
    gen_rest = cfg.MIX_GEN_REST.get(known.variant) if known.stage == "J" else None
    gen_root, gen_info = stage_root("S1", known.set, gen_rest) if gen_rest is not None else (None, None)
    if gen_rest == "none" and json.loads((gen_root / cfg.S1_RECORD).read_text(encoding="utf-8")).get("min_labeled_px") is None:
        raise SystemExit(f"FATAL: {gen_root} 는 라벨 없는 장을 빼기 전에 만든 것이다 (그런 장만 모인 배치에서 loss 가 nan 이 된다) — "
                         f"다시 만든다: python -m DefSeg_AM.experiments.segmentation.v9_staged.data.dscnn_rest --set {known.set} --rest none --overwrite")
    # 누출 막기 — 세트를 그린 생성 모델이 이 fold 의 HBNU 검증 레이어를 봤으면 fold 실행에 넣지 않는다 (그 fold 의 점수를 믿을 수 없게 된다)
    gen_holdout = None
    if gen_root is not None:
        gen_holdout = (json.loads((gen_root / cfg.S1_RECORD).read_text(encoding="utf-8")).get("insert_set") or {}).get("gt_holdout")
        if known.fold is not None and (gen_holdout in cfg.GEN_HOLDOUT_SEES_ALL_HBNU
                                       or (gen_holdout in cfg.GEN_HOLDOUT_CLEAN_FOLD0_ONLY and known.fold != 0)):
            raise SystemExit(f"FATAL: 세트 {known.set} 를 그린 생성 모델 (holdout={gen_holdout}) 은 fold {known.fold} 의 HBNU 검증 레이어를 봤다 — "
                             f"이 fold 의 실행에 넣을 수 없다. 전부 학습 (--fold 없이) 에는 쓸 수 있다")

    if known.reuse is not None:
        reuse_as_stage(Path(known.reuse), known.stage, known.fold, run_name, known.variant, known.seed)
        return

    # 출발 가중치는 quick 이든 아니든 "풀런의 앞 단계" 에서 찾는다 — 스모크는 --init none 이나 경로로 준다
    init_path = resolve_init(known.init, known.stage, known.backbone, round_to_patch(known.img_size, DINO_PATCH),
                             known.variant, known.seed, known.fold)
    main_rank = int(os.environ.get("RANK", "0")) == 0

    argv = [sys.argv[0], "--variant", known.variant, "--run-name", run_name, "--seed", str(known.seed),
            "--backbone", known.backbone, "--img-size", str(known.img_size)]
    if fold_name is not None:
        argv += ["--fold", fold_name]
    no_cp = known.no_copy_paste or known.stage == "S1"     # S1 은 그려 넣기가 Copy-Paste 를 대신한다 (PLAN_v9 §5.1)
    if no_cp:
        argv += ["--no-copy-paste"]
    if known.quick:
        argv += ["--quick"]
    if gen_root is not None:
        argv += ["--synth-set", str(gen_root), "--synth-share", str(known.gen_share)]
    sys.argv = argv + rest

    from ...v7_aug.training import train as v7_train          # 여기서 불러야 위의 FATAL 이 torch 를 올리기 전에 난다
    if gen_root is not None:
        from ...v7_aug import config_v7 as v7cfg
        v7cfg.SYNTH_GROUP_PREFIX = cfg.INSERT_GROUP_PREFIX      # 그려 넣기 세트의 그룹 이름은 `ins_<빌드>` 다 (이 프로세스 안에서만)
    n_joint = install_joint(v7_train) if known.stage == "J" else None
    init_info = install_init(v7_train, init_path, known.backbone) if init_path is not None else None

    if main_rank:
        n_val = len(json.loads(cfg.cv_list_file(cfg.STAGE_DATA[known.stage], known.fold).read_text(encoding="utf-8"))["val"]) if known.fold is not None else 0
        print(f"[v9] 단계 {known.stage} — 데이터 {root}  ({info.get('kind')})" + (f"  두 폴더의 표본 {n_joint}" if n_joint else ""), flush=True)
        print(f"[v9] 출발 가중치: " + (f"{init_path} ({init_info['weights']}, step {init_info['step']})" if init_info else "없음 (decoder 무작위 초기값)"), flush=True)
        if gen_root is not None:
            print(f"[v9] 생성 데이터를 섞는다: {gen_root}  ({gen_info['n_layers']} 장, 나머지 화소 = "
                  + ("DSCNN 라벨" if gen_rest == "dscnn" else "라벨 없음 — 넣은 자리만") + f")  추출의 몫 {known.gen_share}", flush=True)
            if known.fold not in (None, 0):
                print(f"[v9] 주의: 이 세트의 모양 · 생성 모델은 기존 GT 가운데 fold 0 의 검증 레이어만 보지 않았다 — fold {known.fold} 의 기존 GT 점수는 조금 낙관적일 수 있다", flush=True)
        print(f"[v9] run_name={run_name}  " + (f"fold {known.fold} (검증 {n_val} 레이어를 뺀다 — cv/{fold_name})" if known.fold is not None else "전부 학습 (검증 몫 없음)")
              + f"  Copy-Paste={'끔' if no_cp else '켬'}  (학습 코드는 v7 의 것 그대로)", flush=True)
        fig_dir = v6cfg.run_fig_dir(run_name, fold_name)
        fig_dir.mkdir(parents=True, exist_ok=True)
        old_link = v6cfg.run_ckpt_dir(run_name, fold_name) / "last.pt"
        if old_link.is_symlink():                    # --reuse 가 건 링크가 남아 있으면 지운다 — 그대로 저장하면 링크가 가리키는 모델을 덮어쓴다
            old_link.unlink()
        (fig_dir / "stage.json").write_text(json.dumps({
            "version": cfg.VERSION, "stage": known.stage, "variant": known.variant, "seed": known.seed, "run_name": run_name,
            "fold": known.fold, "fold_list": str(cfg.cv_list_file(cfg.STAGE_DATA[known.stage], known.fold)) if known.fold is not None else None,
            "data_root": str(root), "data": info, "init_from": init_info, "copy_paste": not no_cp, "quick": bool(known.quick),
            "generated": None if gen_root is None else {"root": str(gen_root), "rest": gen_rest, "share": known.gen_share, **gen_info},
            "note": "v7 의 학습 코드가 쓰는 ckpt · run.json 의 init_from 은 None 으로 적힌다 — 출발 가중치는 이 파일이 정본이다",
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    v7_train.main()


if __name__ == "__main__":
    main()
