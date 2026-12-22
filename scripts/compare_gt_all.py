"""사람 GT 의 레이어에서 **DSCNN 재구현** 과 DefSeg-AM **v4 – v9** 의 예측을 정답과 나란히 본다.

    열:  visible/0 | visible/1 | 사람 GT | DSCNN (재구현) | v4 | v5 | v6 | v7 | v8 | v9

`experiments/segmentation/dscnn/scripts/compare_gt.py` (DSCNN · v4 – v7) 에 v8 · v9 의 열을 더한 것이다. 여러 버전을 함께 읽으므로 저장소 루트의 `scripts/` 에 둔다
(그림을 그리는 함수 · 채점은 v6 · v7 의 것을, DSCNN 의 추론은 `experiments/segmentation/dscnn/` 의 것을 불러 쓴다). 사람 GT 가 없는 ORNL 빌드의 비교는 `compare_ornl_all.py`.

`--data` 로 데이터를 고른다. 모델은 두 데이터에서 같다 (fold 로 배운 모델은 `--fold` 의 것 — 기본 inlayer):

  legacy (기본)  기존 사람 GT (DSCNN 데이터셋) 가운데 그 fold 가 떼어 둔 검증 레이어 (inlayer 면 22 장 — 8 소스)
                 보지 않음: DSCNN 재구현 · v5 · v6 · v7 · v8     보았다: v4 (전수 학습) · v9 (S2 에서 기존 GT 를 전부 배운 뒤 S3 에서 HBNU 만 배웠다)
  hbnu           HBNU 사람 GT 199 레이어 전부 (`Data/HBNU/HBNU_Dataset_pbf-2026.11`)
                 보지 않음: DSCNN 재구현 · v4 · v5 · v6 · v7 · v8 (HBNU 를 배운 적이 없다)     보았다: v9 의 S3 (199 레이어를 전부 배웠다)

입력:
  - v8 의 열에는 **밝기를 맞춘 사진** 을 넣는다. legacy 는 그 실행이 학습에 쓴 보정 세트 (`cache/v8_norm/<이름>/`) 의 사진,
    hbnu 는 같은 규칙을 장비 (`mc_id`) 마다 건 것 — 그 장비의 두 사진 전체 화소의 중앙값을 115 로 옮긴다 (라벨을 쓰지 않는다. 보정 세트가 밝기 맞춤 `B` 일 때만).
  - DSCNN 재구현은 원본 해상도를 타일로 잘라 넣는다. legacy 는 ckpt 에 적힌 소스별 ū · 타일, hbnu 는 학습에 없던 소스의 규칙대로
    ū = 그 장비의 사진 평균, 타일 = 225 × (사진의 긴 변) / 1834 (논문에 없는 장비에 쓴 "베드의 12%" 를 사진 크기에 맞춰 옮긴 것 — 여기서 정한 값이다).
  - DSCNN 은 ORNL 이 배포한 예측이 아니라 논문의 구조를 다시 짜서 기존 사람 GT 로 학습한 모델이다.
    `--dscnn-tags` 로 실행을 고른다 ("" = 논문의 클래스 가중치, "sqrtw" = v6 의 가중치. 여럿 주면 열이 그만큼 생긴다).
  - 그림은 모두 1036² 로 맞춘다 (타일은 518²). 점수는 원본 해상도 (주 지표) 와 1036² 로 낸다. TTA · 후처리 없음.

출력 (experiments/segmentation/figures/compare_gt_all/<fold>_val<N>_<which>/  또는  experiments/segmentation/figures/compare_gt_all/hbnu_all<N>_<which>/):
    pages/page_XX.png            비교 그림 — 한 줄이 한 레이어
    overview.png                 legacy: 소스마다 한 장 (정답에 결함 클래스가 가장 많은 레이어) · hbnu: 결함 클래스마다 한 장 (그 클래스의 화소가 가장 많은 레이어)
    summary.md · summary.json    모델마다 클래스별 IoU (두 해상도), 놓침 · 잘못 짚음, 레이어별 found

사용 (CWD = DefSeg_AM 의 부모 폴더, GPU 한 대 — legacy 40초, hbnu 6분):
    python -m DefSeg_AM.scripts.compare_gt_all
    python -m DefSeg_AM.scripts.compare_gt_all --data hbnu
    python -m DefSeg_AM.scripts.compare_gt_all --dscnn-tags "" sqrtw --v9-stages S2 S3
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..common.data.image_utils import resize_image_uint8, resize_label
from ..common.models.model import round_to_patch
from ..experiments.segmentation.dscnn import config_dscnn as dscfg
from ..experiments.segmentation.dscnn.data.tiles import make_layer
from ..experiments.segmentation.dscnn.inference.evaluate import resolve_mean_and_tile
from ..experiments.segmentation.dscnn.inference.predict import load_dscnn, predict_layer
from ..experiments.segmentation.v6_diva import config_v6 as v6cfg
from ..experiments.segmentation.v6_diva.data.data_gt_v6 import enumerate_samples_v6, load_sample_native
from ..experiments.segmentation.v6_diva.inference import compare_ornl as co
from ..experiments.segmentation.v6_diva.inference.baselines import NONE_ID, old_to_new_lut
from ..experiments.segmentation.v6_diva.inference.evaluate import load_model, predict_pair, select_samples
from ..experiments.segmentation.v7_aug import config_v7 as v7cfg
from ..experiments.segmentation.v7_aug.scripts.compare_gt_v7 import render_page, scores, stamp
from ..experiments.segmentation.v7_aug.scripts.compare_ornl_v7 import baseline_ckpt
from ..experiments.segmentation.v8_norm import config_v8 as v8cfg
from ..experiments.segmentation.v8_norm.data.photo_norm import apply_norm, median_from_hist
from ..experiments.segmentation.v9_staged import config_v9 as v9cfg

AB = v6cfg.CLASS_ABBRS_V6
NC = v6cfg.N_CLASSES_V6
OUT_ROOT = v6cfg.SEGMENTATION_FIGURE_DIR / "compare_gt_all"     # 여러 버전을 함께 놓은 비교 — experiments/segmentation/figures/
SEEN, UNSEEN = "seen", "unseen"
DATA = ("legacy", "hbnu")
NEW_SOURCE_TILE = (225, 1834)        # DSCNN 재구현의 타일 — 학습에 없던 장비: 225 px @ 1834 px (베드의 12%) 를 사진의 긴 변에 맞춰 옮긴다


def add_model_args(ap: argparse.ArgumentParser) -> None:
    """모델을 고르는 인자 — `compare_ornl_all.py` 도 함께 쓴다."""
    ap.add_argument("--fold", type=str, default="inlayer", choices=list(v6cfg.CV_FOLDS), help="fold 로 배운 모델 (DSCNN 재구현 · v5 – v8) 의 fold")
    ap.add_argument("--which", type=str, default="last", choices=["last", "best"])
    ap.add_argument("--dscnn-tags", type=str, nargs="*", default=[""], help='DSCNN 재구현 실행의 꼬리표들 ("" = 논문의 가중치, sqrtw = v6 의 가중치)')
    ap.add_argument("--dscnn-seed", type=int, default=dscfg.RANDOM_SEED)
    ap.add_argument("--backbone", type=str, default=v6cfg.DINO_BACKBONE)
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--ref-seed", type=int, default=v6cfg.RANDOM_SEED, help="v6 · v7 · v8 · v9 실행의 seed")
    ap.add_argument("--v7-variant", type=str, default="W")
    ap.add_argument("--v8-variant", type=str, default=v8cfg.MODE_B)
    ap.add_argument("--v9-variant", type=str, default=v9cfg.DEFAULT_VARIANT)
    ap.add_argument("--v9-stages", type=str, nargs="*", default=["S3"], choices=list(v9cfg.STAGES), help="v9 의 어느 단계의 모델을 열로 넣나")
    ap.add_argument("--v5-checkpoint", type=str, default=None, help="기본: 같은 fold 의 v5 — Soot 를 Spatter 로 배운 실행이 있으면 그것")
    ap.add_argument("--v4-checkpoint", type=str, default=str(v6cfg.CHECKPOINT_DIR / v6cfg.V4_RUN_NAME / "stage2_best.pt"))


def build_columns(args, device, data: str) -> tuple[list[dict], dict]:
    """모델의 열 목록 (ckpt 가 없는 모델은 뺀다) 과 v8 의 보정 세트 정보 {name, root, mode} (v8 이 없으면 빈 dict).

    data = "legacy" | "hbnu" | "ornl" — 열 아래의 설명과 "이 레이어를 보았는가" 가 데이터마다 다르다.
    """
    fold, which = args.fold, args.which
    legacy, ornl = data == "legacy", data == "ornl"
    gt = "GT" if legacy or ornl else "legacy GT"                     # hbnu 에서는 "기존 GT 로 배웠다" 를 분명히 적는다
    cols: list[dict] = []

    for tag in args.dscnn_tags:
        run = dscfg.default_run_name(args.dscnn_seed, tag)
        p = dscfg.run_ckpt_dir(run, fold) / f"{which}.pt"
        if not p.is_file():
            print(f"[compare] DSCNN 재구현의 ckpt 없음 ({p}) — 그 열을 뺀다")
            continue
        net, ck = load_dscnn(p, device)
        w = "paper class weights" if not tag else ("v6 class weights" if tag == "sqrtw" else tag)
        cols.append(dict(
            key="dscnn_re" + (f"-{tag}" if tag else ""), kind="dscnn", net=net, cfg=ck.get("config", {}) or {}, ckpt=p, seen=UNSEEN,
            title="DSCNN (re-impl.)", sub=(f"our re-implementation, GT only, {w}" if ornl else f"Scime 2020 net, {gt} only, {w}"),
            name="DSCNN 재구현" + (" (논문의 가중치)" if not tag else f" ({'v6 의 가중치' if tag == 'sqrtw' else tag})"),
            val_json=dscfg.run_fig_dir(run, fold) / "run.json", step=ck.get("step"), input="raw",
        ))

    def add(key, p, ncls, old, seen, title, sub, name, inp="raw", val_json=None):
        if p is None or not Path(p).is_file():
            print(f"[compare] {key} ckpt 없음 ({p}) — 그 열을 뺀다")
            return None
        net, ck = load_model(Path(p), device, n_classes=ncls)
        c = dict(key=key, kind="defseg", net=net, cfg=ck.get("config", {}) or {}, ckpt=Path(p), old=old, seen=seen,
                 title=title, sub=sub, name=name, input=inp, val_json=val_json, step=ck.get("step"))
        cols.append(c)
        return c

    sub4 = {"legacy": "serving model — TRAINED ON THESE LAYERS", "hbnu": "serving model (DSCNN labels + legacy GT)",
            "ornl": "serving model, DSCNN-pretrained on B2–B5"}[data]
    add("v4", args.v4_checkpoint, v6cfg.N_CLASSES_V4, True, SEEN if legacy else UNSEEN, "DefSeg-AM v4", sub4, "v4 (서빙 모델)",
        inp="stretched" if ornl else "raw")                          # ORNL 사진은 v4 가 학습 때 본 대로 레이어마다 밝기를 늘려 넣는다

    if args.v5_checkpoint:
        p5 = Path(args.v5_checkpoint)
    else:
        cands = [v6cfg.CHECKPOINT_DIR / f"{v6cfg.V5_RUN_NAME}-soot2sp" / "cv" / fold / f"{which}.pt",
                 v6cfg.CHECKPOINT_DIR / v6cfg.V5_RUN_NAME / "cv" / fold / f"{which}.pt"]
        p5 = next((p for p in cands if p.is_file()), cands[-1])
    c5 = add("v5", p5, v6cfg.N_CLASSES_V4, True, UNSEEN, "DefSeg-AM v5", f"{gt} only, 11 classes", "v5")
    if c5 is not None and c5["cfg"].get("soot_mode") == "spatter":
        c5["sub"], c5["name"] = f"{gt} only, 11 classes, Soot → Spatter", "v5 (Soot → Spatter)"

    run6 = v6cfg.default_run_name(args.backbone, args.img_size)
    add("v6", baseline_ckpt(args.backbone, args.img_size, fold, args.ref_seed, which), NC, False, UNSEEN,
        "DefSeg-AM v6", f"{gt} only, pbf-2026.11", "v6", val_json=v6cfg.run_fig_dir(run6, fold) / "run.json")

    run7 = v7cfg.default_run_name(args.backbone, args.img_size, args.v7_variant, args.ref_seed)
    c7 = add("v7", v6cfg.run_ckpt_dir(run7, fold) / f"{which}.pt", NC, False, UNSEEN,
             f"DefSeg-AM v7-{args.v7_variant}", f"{gt} + generated layers", f"v7-{args.v7_variant}",
             val_json=v6cfg.run_fig_dir(run7, fold) / "run.json")
    if c7 is not None:
        gen = ((c7["cfg"].get("synth") or {}).get("name")) or "none"
        c7["sub"], c7["name"] = f"{gt} + generated layers ({gen})", f"v7-{args.v7_variant} (생성 세트 {gen})"

    norm: dict = {}
    run8 = v8cfg.default_run_name(args.backbone, args.img_size, args.v8_variant, args.ref_seed)
    p8 = v6cfg.run_ckpt_dir(run8, fold) / f"{which}.pt"
    rec8 = v6cfg.run_fig_dir(run8, fold) / v8cfg.RUN_NORM_JSON
    if not p8.is_file():
        print(f"[compare] v8 ckpt 없음 ({p8}) — 그 열을 뺀다")
    elif not rec8.is_file():
        print(f"[compare] v8 의 보정 세트 기록 없음 ({rec8}) — 어떤 사진을 넣어야 할지 몰라 그 열을 뺀다")
    else:
        rec = json.loads(rec8.read_text(encoding="utf-8"))
        mode = (rec.get("norm") or {}).get("mode")
        if not legacy and mode != v8cfg.MODE_B:
            print(f"[compare] v8 의 보정이 '{mode}' 다 — 새 데이터에는 밝기 맞춤 (B) 만 걸 수 있어 그 열을 뺀다")
        else:
            norm = {"name": rec["norm_set"], "root": v8cfg.resolve_norm_root(rec["norm_set"]), "mode": mode}
            sub8 = f"{gt} only, brightness-matched input" + (f" ({rec['norm_set']})" if legacy else "")
            add("v8", p8, NC, False, UNSEEN, f"DefSeg-AM v8-{args.v8_variant}", sub8,
                f"v8-{args.v8_variant} (밝기 맞춤" + (f", 보정 세트 {rec['norm_set']})" if legacy else ")"),
                inp="v8", val_json=v6cfg.run_fig_dir(run8, fold) / "run.json")

    v9 = {   # 단계 → 데이터 → (열 아래의 설명, 이 레이어를 보았는가)
        "S3": {"legacy": ("staged: generated → THESE LAYERS → HBNU GT", SEEN), "hbnu": ("staged — TRAINED ON THESE LAYERS (stage 3)", SEEN),
               "ornl": ("staged: generated (B2–B5 photos) → GT → HBNU GT", UNSEEN)},
        "S2": {"legacy": ("stage 2 — TRAINED ON THESE LAYERS", SEEN), "hbnu": ("stage 2: generated → legacy GT (no HBNU)", UNSEEN),
               "ornl": ("stage 2: generated (B2–B5 photos) → GT", UNSEEN)},
        "S1": {"legacy": ("stage 1: generated set + DSCNN labels", UNSEEN), "hbnu": ("stage 1: generated set + DSCNN labels", UNSEEN),
               "ornl": ("stage 1: B2–B5 photos + ORNL DSCNN labels", UNSEEN)},
    }
    v9_name = {"S3": "S3 (배포 모델: 생성 → 기존 GT 전부 → HBNU)", "S2": "S2 (생성 → 기존 GT 전부)", "S1": "S1 (생성 세트 + DSCNN 라벨)"}
    for st in args.v9_stages:
        run9 = v9cfg.default_run_name(args.backbone, args.img_size, args.v9_variant, args.ref_seed, st)
        sub, seen = v9[st][data]
        add(f"v9-{st}", v6cfg.run_ckpt_dir(run9, None) / "last.pt", NC, False, seen,       # 전부 학습한 모델 — fold 실행이 없다
            f"DefSeg-AM v9 ({st})", sub, f"v9-{args.v9_variant} {v9_name[st]}")
    return cols, norm


def new_source_tile(hw: tuple[int, int]) -> int:
    return int(round(NEW_SOURCE_TILE[0] * max(hw) / NEW_SOURCE_TILE[1]))


def brightness_stats(hist: np.ndarray) -> dict:
    """256 칸 히스토그램 → DSCNN 의 ū (평균) 와 v8 의 밝기 맞춤 (중앙값을 기준 밝기로 옮기는 값)."""
    med = median_from_hist(hist)
    return {"mean": float((hist * np.arange(256)).sum() / max(int(hist.sum()), 1)), "median": med, "shift": v8cfg.REF_BRIGHTNESS - med}


def _machines(root: Path) -> dict[str, str]:
    with (root / "index.csv").open(encoding="utf-8-sig", newline="") as fh:
        return {r["id"]: f"mc{r['mc_id']}" for r in csv.DictReader(fh)}


def _val_keys(run_json: Path) -> list[str] | None:
    return sorted(json.loads(run_json.read_text())["val_samples"]) if run_json.is_file() else None


def main():
    ap = argparse.ArgumentParser(description="사람 GT 의 레이어에서 DSCNN 재구현 · DefSeg-AM v4 – v9 를 정답과 나란히")
    ap.add_argument("--data", type=str, default="legacy", choices=list(DATA), help="legacy = 기존 사람 GT 의 검증 레이어, hbnu = HBNU 사람 GT 전부")
    add_model_args(ap)
    ap.add_argument("--rows-per-page", type=int, default=5)
    ap.add_argument("--max-layers", type=int, default=None, help="스모크용: 앞 N 레이어만")
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()
    legacy = args.data == "legacy"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cols, norm = build_columns(args, device, args.data)
    if not cols:
        ap.error("모델이 하나도 없다")
    keys = [c["key"] for c in cols]
    patch = next((c["net"].patch_size for c in cols if c["kind"] == "defseg"), 14)
    img_size = round_to_patch(args.img_size, patch)
    lut = old_to_new_lut("se", device)
    palette = torch.tensor(list(v6cfg.DIVA_COLORS) + [v6cfg.UNLABELED_COLOR], dtype=torch.float32, device=device)

    if legacy:
        run6 = v6cfg.default_run_name(args.backbone, args.img_size)
        samples, _, _ = select_samples(enumerate_samples_v6(), args.fold, None,
                                       fold_run_json=v6cfg.run_fig_dir(run6, args.fold) / "run.json", img_size=img_size)
        val_keys = sorted(s.key for s in samples)
        for c in cols:                               # fold 로 배운 모델이 뗀 레이어가 여기서 보는 레이어와 같은가
            vk = _val_keys(c["val_json"]) if c.get("val_json") else None
            if vk is not None and vk != val_keys:
                raise SystemExit(f"FATAL: {c['key']} 의 검증 레이어가 v6 의 것과 다르다 ({c['val_json']}) — 같은 레이어에서 견줄 수 없다")
        machine_of: dict[str, str] = {}
        norm_by_id = {s.sample_id: s for s in enumerate_samples_v6(norm["root"])} if norm else {}
    else:
        samples = enumerate_samples_v6(v9cfg.HBNU_PBF_ROOT)
        machine_of = _machines(v9cfg.HBNU_PBF_ROOT)
        norm_by_id = {}
    if args.max_layers is not None:
        samples = samples[: args.max_layers]
    n = len(samples)

    # ----- 미리 한 번 훑는다: 요약 그림에 넣을 레이어를 고르고, hbnu 는 장비마다의 밝기 통계를 낸다 (라벨을 쓰지 않는 통계) -----
    t0 = time.time()
    px = np.zeros((n, NC), dtype=np.int64)                           # 1036² 에서의 클래스별 정답 화소 수
    hists: dict[str, np.ndarray] = {}
    for i, s in enumerate(samples):
        i0, i1, ann = load_sample_native(s)
        r = resize_label(ann, img_size)
        px[i] = np.bincount(r[r >= 0].astype(np.int64), minlength=NC)[:NC]
        if not legacy:
            h = hists.setdefault(machine_of[s.sample_id], np.zeros(256, dtype=np.int64))
            for a in (i0, i1):
                h += np.bincount(a.ravel(), minlength=256)
    stats = {m: brightness_stats(h) for m, h in hists.items()}
    n_cls = (px[:, 2:] > 0).sum(axis=1)
    over_idx: list[int] = []
    if legacy:                                       # 소스마다 한 장 — 정답에 결함 클래스가 가장 많은 (같으면 결함 화소가 많은) 레이어
        for g in dict.fromkeys(s.group for s in samples):
            cand = [i for i, s in enumerate(samples) if s.group == g]
            over_idx.append(max(cand, key=lambda i: (n_cls[i], px[i, 2:].sum(), -i)))
    else:                                            # 결함 클래스마다 한 장 — 그 클래스의 화소가 가장 많은 레이어 (이미 고른 레이어는 건너뛴다)
        for c in range(2, NC):
            for i in np.argsort(-px[:, c], kind="stable"):
                if px[i, c] == 0:
                    break
                if int(i) not in over_idx:
                    over_idx.append(int(i))
                    break
    over_rows: dict[int, dict] = {}
    print(f"[gt-all] 훑기 {n} 레이어 ({time.time() - t0:.0f}s)" + (f" — 장비별 밝기 {json.dumps(stats)}" if stats else ""))

    out_dir = Path(args.out_dir) if args.out_dir else OUT_ROOT / (f"{args.fold}_val{n}_{args.which}" if legacy else f"hbnu_all{n}_{args.which}")
    (out_dir / "pages").mkdir(parents=True, exist_ok=True)
    for p in sorted((out_dir / "pages").glob("page_*.png")):
        p.unlink()
    print(f"[gt-all] {n} 레이어 ({args.data}) | 모델 {keys} | out={out_dir}")

    columns = [("visible/0", "after melting"), ("visible/1", "after spreading"), ("Human GT", "pbf-2026.11 labels")] + [(c["title"], c["sub"]) for c in cols]
    unseen = " · ".join(c["key"] for c in cols if c["seen"] == UNSEEN)
    seen = " · ".join(c["key"] for c in cols if c["seen"] == SEEN)
    what = (f"Validation layers of fold '{args.fold}' of the legacy human GT (DSCNN dataset)" if legacy
            else f"All {n} layers of the HBNU human GT (other machines than the legacy GT; fold-trained models are those of fold '{args.fold}')")
    notes = [
        f"{what}. Never saw these layers: {unseen or 'none'}.  Trained on them (reference only, not a held-out result): {seen or 'none'}.  All tiles shown at {img_size}².",
        "DSCNN here is NOT ORNL's released model: the network of Scime et al. (2020) re-implemented and trained from scratch on the legacy human GT only, predicting at native resolution.",
        "Numbers on each prediction: found = share of GT defect pixels given the right class; false alarm = share of GT Powder / Printed pixels predicted as a defect. No TTA, no post-processing.",
    ]
    if any(c["key"] == "v8" for c in cols):
        notes.append(f"v8 is fed the brightness-matched photos it was trained on (set '{norm['name']}'); the two photos shown are the originals." if legacy else
                     "v8 is fed brightness-matched photos (per machine: median of all pixels moved to 115, " +
                     ", ".join(f"{m} {st['shift']:+.0f}" for m, st in stats.items()) + "); the two photos shown are the originals.")
    if legacy and any(c["key"] == "v9-S3" for c in cols):
        notes.append("v9 (S3) learned all legacy GT layers in stage 2 and was then trained on HBNU GT only (other machines) — its result here shows what it kept of the legacy data.")
    notes = tuple(notes)

    cms = {r: {k: np.zeros((NC, co.N_BINS), dtype=np.int64) for k in keys} for r in ("native", "resized")}
    per_layer, page_rows, page_no, t0 = [], [], 0, time.time()
    n_pages = int(np.ceil(n / args.rows_per_page))
    mean_tile: dict[tuple[str, str], tuple[float, int]] = {}
    model_list = " · ".join(keys)
    head = f"Human-GT validation layers ({args.fold})" if legacy else "HBNU human-GT layers"
    for i, s in enumerate(samples):
        i0, i1, ann = load_sample_native(s)
        j0 = j1 = None
        if any(c["key"] == "v8" for c in cols):
            if legacy:
                j0, j1, _ = load_sample_native(norm_by_id[s.sample_id])
                if j0.shape != i0.shape or j1.shape != i1.shape:
                    raise SystemExit(f"FATAL: 보정 세트의 사진 크기가 원본과 다르다 ({s.key})")
            else:
                sh = stats[machine_of[s.sample_id]]["shift"]
                j0, j1 = apply_norm(i0, sh), apply_norm(i1, sh)
        gt_n = torch.from_numpy(ann.astype(np.int64)).to(device)
        gt_r = torch.from_numpy(resize_label(ann, img_size).astype(np.int64)).to(device)
        valid_n, valid_r = gt_n >= 0, gt_r >= 0

        def photos(_g=s.group):
            out = []
            for x in samples:
                if x.group == _g:
                    a, b, _ = load_sample_native(x)
                    out += [a, b]
            return out

        r0, r1 = resize_image_uint8(i0, img_size), resize_image_uint8(i1, img_size)
        gt_show = torch.where(valid_r, gt_r, torch.full_like(gt_r, NONE_ID))
        tiles = [co.tile_gray(co.display_u8(r0), device), co.tile_gray(co.display_u8(r1), device), co.tile_label(gt_show, palette)]
        rec = {"key": s.key, "classes": [AB[c] for c in range(2, NC) if px[i, c] > 0]}
        for c in cols:
            if c["kind"] == "dscnn":
                if legacy:
                    mk = (c["key"], s.group)
                    if mk not in mean_tile:
                        mean_tile[mk] = resolve_mean_and_tile(s.group, c["cfg"], photos)
                    mean, t = mean_tile[mk]
                else:
                    mean, t = stats[machine_of[s.sample_id]]["mean"], new_source_tile(i0.shape)
                pn = predict_layer(c["net"], make_layer(i0, i1, None, key=s.key, group=s.group, t=t, mean=mean, device=device))
                pr = torch.from_numpy(resize_label(pn.cpu().numpy(), img_size).astype(np.int64)).to(device)
            else:
                a, b = (j0, j1) if c["input"] == "v8" else (i0, i1)
                both = predict_pair(c["net"], a, b, img_size, device, ("native", "resized"))
                pn, pr = both["native"], both["resized"]
                if c["old"]:
                    pn, pr = lut[pn], lut[pr]
            cms["native"][c["key"]] += co._bincount2(gt_n[valid_n], pn[valid_n], NC, co.N_BINS)
            cm = co._bincount2(gt_r[valid_r], pr[valid_r], NC, co.N_BINS)
            cms["resized"][c["key"]] += cm
            sc = scores(cm)
            rec[c["key"]] = {"found": sc["found"], "false_alarm": sc["false_alarm"]}
            txt = (f"found {100 * sc['found']:.0f}%" if sc["found"] is not None else "no GT defect") + f" · false alarm {100 * (sc['false_alarm'] or 0):.1f}%"
            tiles.append(stamp(co.tile_label(pr, palette), txt))
            del pn, pr
        per_layer.append(rec)
        row = {"label": f"{v6cfg.SOURCE_SHORT.get(s.group, s.group)} · {s.layer}", "tiles": tiles}
        if i in over_idx:
            over_rows[i] = row
        page_rows.append(row)
        if len(page_rows) == args.rows_per_page or i + 1 == n:
            page_no += 1
            render_page(page_rows, columns, f"{head} — ground truth vs {model_list}    page {page_no} / {n_pages}", notes,
                        out_dir / "pages" / f"page_{page_no:02d}.png")
            page_rows = []
        print(f"[gt-all] {i + 1}/{n}  {s.key}  ({time.time() - t0:.0f}s)")

    how = "one layer per source" if legacy else "one layer per defect class (the layer with most GT pixels of that class)"
    render_page([over_rows[i] for i in over_idx], columns, f"{head} — {how}: ground truth vs {model_list}", notes, out_dir / "overview.png")

    res = {r: {k: scores(cms[r][k]) for k in keys} for r in cms}
    doc = {"data": args.data, "n_layers": n, "fold": args.fold, "img_size": img_size, "models": keys,
           "checkpoints": {c["key"]: co._rel(c["ckpt"]) for c in cols},
           "saw_these_layers": {c["key"]: c["seen"] == SEEN for c in cols},
           "steps": {c["key"]: c.get("step") for c in cols},
           "v8_norm_set": norm.get("name") if legacy else None, "brightness_by_machine": stats or None,
           "dscnn_new_source_tile": None if legacy else f"{NEW_SOURCE_TILE[0]} × (긴 변) / {NEW_SOURCE_TILE[1]}",
           "overview_layers": [samples[i].key for i in over_idx], "scores": res, "per_layer": per_layer,
           "note": "native = 원본 해상도 (주 지표), resized = 1036². saw_these_layers 가 true 인 모델은 이 레이어를 학습에 썼다. v5 는 PS 를 낼 수 없다 (클래스 체계에 없다). v8 에는 밝기를 맞춘 사진을 넣었다."}
    (out_dir / "summary.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")

    f3 = lambda v: "–" if v is None else f"{v:.3f}"
    pc = lambda v: "–" if v is None else f"{100 * v:.1f}%"
    nm = {c["key"]: c["name"] + (" †" if c["seen"] == SEEN else "") for c in cols}
    title = (f"# 사람 GT 검증 {n} 레이어 — DSCNN 재구현과 DefSeg-AM v4 – v9 의 비교 ({args.fold})" if legacy
             else f"# HBNU 사람 GT {n} 레이어 — DSCNN 재구현과 DefSeg-AM v4 – v9 의 비교")
    L = [title, "",
         "DSCNN 재구현 = Scime et al. (2020) 의 구조를 다시 짜서 **기존 사람 GT** 로 무작위 초기값에서 학습한 모델 (ORNL 이 배포한 DSCNN 의 예측이 아니다).",
         "**† 가 붙은 모델은 이 레이어를 학습에서 보았다** — 떼어 둔 레이어의 점수가 아니므로 나머지와 같은 줄에서 견주지 않는다. TTA · 후처리 없음.", ""]
    if not legacy:
        L += [f"fold 로 배운 모델 (DSCNN 재구현 · v5 – v8) 은 `{args.fold}` 의 것이다 (기존 GT 103 레이어로 배웠다). † 가 없는 모델은 모두 HBNU 를 배운 적이 없다 — **장비가 다른 데이터** 에서의 결과다.", ""]
    L += ["| 모델 | 이 레이어 | ckpt |", "|---|---|---|",
          *[f"| {c['name']} | {'**학습에서 보았다**' if c['seen'] == SEEN else '보지 않았다'} | `{co._rel(c['ckpt'])}` |" for c in cols], ""]
    if legacy and any(c["key"] == "v9-S3" for c in cols):
        L += ["v9 의 S3 은 S2 에서 기존 GT 125 레이어를 전부 배운 뒤 (이 레이어 포함) S3 에서 HBNU GT 만 10,000 step 배운 모델이다 — 여기의 값은 \"기존 GT 를 얼마나 기억하는가\" 다.", ""]
    if any(c["key"] == "v8" for c in cols):
        L += [f"v8 에는 학습에 쓴 보정 세트 (`{norm['name']}`) 의 사진을 넣었다." if legacy else
              "v8 에는 밝기를 맞춘 사진을 넣었다 — 장비마다 두 사진 전체 화소의 중앙값을 115 로 옮긴다 (라벨을 쓰지 않는다): "
              + ", ".join(f"{m} 중앙값 {st['median']:.0f} → {st['shift']:+.0f}" for m, st in stats.items()) + ".", ""]
    if not legacy and any(c["kind"] == "dscnn" for c in cols):
        L += ["DSCNN 재구현의 입력: ū = 그 장비의 사진 평균 (" + ", ".join(f"{m} {st['mean']:.1f}" for m, st in stats.items())
              + f"), 타일 = {NEW_SOURCE_TILE[0]} × (사진의 긴 변) / {NEW_SOURCE_TILE[1]} — 학습에 없던 장비라 여기서 정한 값이다.", ""]
    for r, head_r in (("native", "원본 해상도 (주 지표)"), ("resized", f"{img_size}²")):
        L += [f"## 클래스별 IoU — {head_r}", "", "| 모델 | " + " | ".join(AB) + " | 결함 mIoU |", "|---|" + "---:|" * (NC + 1)]
        for k in keys:
            L.append(f"| {nm[k]} | " + " | ".join(f3(v) for v in res[r][k]["iou"]) + f" | {f3(res[r][k]['defect_miou'])} |")
        L += ["", f"## 결함을 찾은 정도 — {head_r}", "", "| 모델 | 맞힘 (found) | 정상으로 냄 (놓침) | 잘못 짚음 (정상 → 결함) | 화소 정확도 |", "|---|---:|---:|---:|---:|"]
        for k in keys:
            L.append(f"| {nm[k]} | {pc(res[r][k]['found'])} | {pc(res[r][k]['miss'])} | {pc(res[r][k]['false_alarm'])} | {pc(res[r][k]['pixel_acc'])} |")
        L.append("")
    L += ["맞힘 = 정답이 결함인 화소 가운데 같은 클래스로 낸 비율. v5 는 PS 를 IS 로 내므로 (PS 가 클래스 체계에 없다) 맞힘이 낮게 나온다.", "",
          f"## 레이어별 — 결함을 맞힌 비율 ({img_size}²)", "", "| 레이어 | 정답에 있는 결함 | " + " | ".join(nm[k] for k in keys) + " |", "|---|---|" + "---:|" * len(keys)]
    for r in per_layer:
        L.append(f"| {r['key']} | {' · '.join(r['classes']) or '없음'} | " + " | ".join(pc(r[k]["found"]) for k in keys) + " |")
    L += ["", "그림: `pages/page_XX.png` — 한 줄이 한 레이어, 열은 사진 두 장 · 정답 · 모델들의 예측. `overview.png` — "
          + ("소스마다 한 장." if legacy else "결함 클래스마다 한 장 (그 클래스의 화소가 가장 많은 레이어).")]
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:26 + 2 * len(cols)]))
    print(f"[gt-all] 끝 → {out_dir}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
