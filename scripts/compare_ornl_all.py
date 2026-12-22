"""ORNL 빌드의 무작위 레이어에서 **ORNL 이 배포한 DSCNN 예측** · DSCNN 재구현 · DefSeg-AM **v4 – v9** 를 나란히 본다 (참고용).

    열:  visible/0 | visible/1 | DSCNN (ORNL, HDF5) | DSCNN 재구현 | v4 | v5 | v6 | v7 | v8 | v9

`experiments/segmentation/dscnn/scripts/compare_ornl.py` (DSCNN 두 열 · v4 – v7) 에 v8 · v9 의 열을 더한 것이다. 모델을 고르는 인자와 ckpt 는 `compare_gt_all.py` 와 같다
(그쪽의 `build_columns` 를 부른다). 레이어 뽑기 · 읽기 · 타일 · 수치는 v6 의 `inference/compare_ornl.py` 의 함수를 그대로 부른다 — 같은 seed 면 v6 · v7 · dscnn 의 비교와 같은 레이어다.

**ORNL 빌드에는 사람 GT 가 없다.** 여기서 나오는 것은 정확도가 아니라 모델끼리의 비교다. 기준 열은 ORNL 이 HDF5 에 넣어 배포한 DSCNN 의 예측
(`slices/segmentation_results`) 이고, 모델마다 그것과 얼마나 같은지 (화소 일치 · 클래스별 IoU) 를 표로 낸다 — **일치가 높다고 맞는 것은 아니다** (DSCNN 도 예측이다).
"DSCNN" 이 두 열이다: DSCNN (ORNL) = 배포된 예측 (가중치 비공개), DSCNN 재구현 = 논문의 구조를 다시 짜서 사람 GT 만으로 학습한 모델.

이 빌드의 사진을 학습에서 본 모델: v4 (Stage 1 — B2 – B5 의 사진과 DSCNN 예측), v9 (S1 — B2 – B5 의 사진에 결함을 그려 넣고 나머지를 DSCNN 예측으로 라벨).
v7 의 생성 세트도 B3 – B5 의 사진 위에 그린 것이다. **B1 은 어느 모델도 학습에서 보지 않았다.**

입력:
  - v5 · v6 · v7 · v9: 원본 밝기, 1036². v4: 레이어마다 밝기를 늘린 사진 (학습 때 본 대로).
  - v8: 밝기를 맞춘 사진 — 그 빌드에서 뽑은 레이어의 두 사진 전체 화소의 중앙값을 115 로 옮긴다 (라벨을 쓰지 않는다. 보정이 밝기 맞춤 `B` 일 때만).
  - DSCNN 재구현: 원본 밝기 · 원본 해상도 (1842²), 타일 178 (`config_dscnn.TILE_SIZE_ORNL`), ū = 그 빌드에서 뽑은 레이어의 사진 평균.

출력 (experiments/segmentation/figures/compare_ornl_all/<fold>_random<N>_<which>/):
    pages/page_XX_<build>.png   비교 그림 — 한 쪽에 한 빌드
    overview.png                 빌드마다 한 장 (DSCNN (ORNL) 이 결함으로 낸 화소가 가장 많은 레이어)
    layers.json                  뽑은 레이어
    summary.md · summary.json    모델마다 클래스별 예측 화소 비율, CAD 파트 마스크와의 겹침, RS 선, DSCNN (ORNL) · v6 와의 일치

사용 (CWD = DefSeg_AM 의 부모 폴더, GPU 한 대 · 2 – 3분):
    python -m DefSeg_AM.scripts.compare_ornl_all                       # 빌드마다 4 레이어
    python -m DefSeg_AM.scripts.compare_ornl_all --n-per-build 8 --v9-stages S1 S2 S3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..common.models.model import round_to_patch
from ..experiments.segmentation.dscnn import config_dscnn as dscfg
from ..experiments.segmentation.dscnn.inference.predict import photo_mean, predict_photos
from ..experiments.segmentation.v6_diva import config_v6 as v6cfg
from ..experiments.segmentation.v6_diva.inference import compare_ornl as co
from ..experiments.segmentation.v6_diva.inference.baselines import NONE_ID, old_to_new_lut
from ..experiments.segmentation.v6_diva.inference.evaluate import predict_pair
from ..experiments.segmentation.v8_norm.data.photo_norm import apply_norm
from .compare_gt_all import add_model_args, brightness_stats, build_columns

AB = v6cfg.CLASS_ABBRS_V6
NC = v6cfg.N_CLASSES_V6
OUT_ROOT = v6cfg.SEGMENTATION_FIGURE_DIR / "compare_ornl_all"   # 여러 버전을 함께 놓은 비교 — experiments/segmentation/figures/
ORNL = "dscnn_ornl"                              # ORNL 이 배포한 예측의 열 이름


def main():
    ap = argparse.ArgumentParser(description="ORNL 무작위 레이어에서 DSCNN (ORNL) · DSCNN 재구현 · DefSeg-AM v4 – v9 예측 비교 (참고용)")
    add_model_args(ap)
    ap.add_argument("--tile-size", type=int, default=dscfg.TILE_SIZE_ORNL, help="DSCNN 재구현의 타일 한 변 (ORNL 사진 1842²)")
    ap.add_argument("--builds", type=str, nargs="+", default=list(v6cfg.ORNL_BUILD_FILES), choices=list(v6cfg.ORNL_BUILD_FILES))
    ap.add_argument("--n-per-build", type=int, default=4)
    ap.add_argument("--layer-seed", type=int, default=v6cfg.RANDOM_SEED, help="레이어를 뽑는 seed (v6 · v7 · dscnn 의 비교와 같은 값이 기본)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cols, _ = build_columns(args, device, "ornl")
    if not cols:
        ap.error("모델이 하나도 없다")
    by_key = {c["key"]: c for c in cols}
    models = [ORNL] + [c["key"] for c in cols]
    patch = next((c["net"].patch_size for c in cols if c["kind"] == "defseg"), 14)
    img_size = round_to_patch(args.img_size, patch)
    lut = old_to_new_lut("se", device)
    palette = torch.tensor(list(v6cfg.DIVA_COLORS) + [v6cfg.UNLABELED_COLOR], dtype=torch.float32, device=device)
    has_v8 = "v8" in by_key

    builds = {}
    for b in args.builds:
        t0 = time.time()
        builds[b] = co.pick_layers(b, args.n_per_build, args.layer_seed)
        print(f"[ornl-all] {b}: {builds[b]['n_layers']} 레이어 가운데 {builds[b]['layers']}  ({time.time() - t0:.0f}s)")
    items = [(b, li) for b, info in builds.items() for li in info["layers"]]
    n_layers = len(items)

    out_dir = Path(args.out_dir) if args.out_dir else OUT_ROOT / f"{args.fold}_random{n_layers}_{args.which}"
    (out_dir / "pages").mkdir(parents=True, exist_ok=True)
    for p in sorted((out_dir / "pages").glob("page_*.png")):
        p.unlink()
    (out_dir / "layers.json").write_text(json.dumps({"seed": args.layer_seed, "builds": builds}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[ornl-all] {n_layers} 레이어 | 모델 {models} | out={out_dir}")

    columns = [("visible/0", "after melting"), ("visible/1", "after spreading"),
               ("DSCNN (ORNL)", "predictions stored in the ORNL HDF5 files")] + [(c["title"], c["sub"]) for c in cols]
    vs = " · ".join(k for k in models[1:])
    co.PAGE_NOTE = (                                 # 쪽 아래의 설명 — v6 모듈의 글을 이 그림에 맞게 바꾼다 (실행 중에만)
        f"No human ground truth exists for these builds — columns 3–{len(columns)} are all model predictions. The two DSCNN columns are different models: "
        "column 3 = the predictions ORNL shipped in the HDF5 files (their network, weights not public); "
        "column 4 = the DSCNN network of Scime et al. (2020) re-implemented here and trained from scratch on the human GT only.",
        "Old classes are shown with pbf-2026.11 ids: Swelling → SE, old Incomplete Spreading → IS, Misprint / Under Melting → no class. "
        f"Inputs: DSCNN re-impl. reads raw brightness at native resolution in {args.tile_size}-px tiles (mean from this build's sampled layers); "
        "v5 · v6 · v7 · v9 raw brightness at 1036²; v4 the per-layer stretched photos"
        + ("; v8 photos shifted so the build's median brightness is 115." if has_v8 else "."),
        "Photos of these builds seen in training: v4 (stage 1, B2–B5 with ORNL's DSCNN labels) and v9 (stage 1, B2–B5 with inserted defects + DSCNN labels); B1 by none. "
        "No TTA, no post-processing. Photos are 3×3 averages, contrast-stretched for display only; each label pixel shows the most common non-powder class "
        "of its 3×3 block (Powder if under 3 of 9 pixels).",
    )

    loader = DataLoader(co.OrnlLayers(items), batch_size=None, shuffle=False, num_workers=args.workers,
                        collate_fn=co._identity, prefetch_factor=2 if args.workers > 0 else None)
    nm = len(models)
    counts = np.zeros((n_layers, nm, co.N_BINS), dtype=np.int64)
    cross_o = np.zeros((n_layers, nm, NC, co.N_BINS), dtype=np.int64)        # DSCNN (ORNL) × 모델 — ORNL 쪽이 "대응 없음" 인 화소는 뺀다
    cross_6 = np.zeros((n_layers, nm, NC, co.N_BINS), dtype=np.int64)        # v6 × 모델
    part = np.zeros((n_layers, nm, 2, co.N_BINS), dtype=np.int64)
    rs_rows = np.zeros((n_layers, nm, 3), dtype=np.float64)
    means: dict[str, dict] = {}
    n_pages = sum(1 for info_b in builds.values() if info_b["layers"])
    buf, page_no, over, t0 = [], 0, [], time.time()
    for i, item in enumerate(loader):
        buf.append(item)
        b = item["build"]
        if i + 1 < n_layers and items[i + 1][0] == b:               # 한 빌드를 다 모은 뒤에 돈다 (ū · 밝기 맞춤을 그 빌드의 사진에서 낸다)
            continue
        raws = [x[k] for x in buf for k in ("raw0", "raw1")]
        hist = np.zeros(256, dtype=np.int64)
        for a in raws:
            hist += np.bincount(a.ravel(), minlength=256)
        st = brightness_stats(hist)
        st["mean"] = photo_mean(raws)                                # DSCNN 재구현의 ū — dscnn 의 비교와 같은 함수로
        means[b] = st
        page_rows, best = [], None
        for j, it in enumerate(buf):
            idx = i + 1 - len(buf) + j
            li = int(it["layer"])
            raw0, raw1 = it["raw0"], it["raw1"]
            d = torch.from_numpy(it["dscnn"].astype(np.int64)).to(device)
            pred = {ORNL: torch.where(d < 0, torch.full_like(d, NONE_ID), d)}
            for c in cols:
                if c["kind"] == "dscnn":
                    pred[c["key"]] = predict_photos(c["net"], raw0, raw1, t=args.tile_size, mean=st["mean"], device=device, key=f"{b}/{li}")
                    continue
                if c["input"] == "stretched":
                    a0, a1 = it["str0"], it["str1"]
                elif c["input"] == "v8":
                    a0, a1 = apply_norm(raw0, st["shift"]), apply_norm(raw1, st["shift"])
                else:
                    a0, a1 = raw0, raw1
                p = predict_pair(c["net"], a0, a1, img_size, device, ("native",))["native"]
                pred[c["key"]] = lut[p] if c["old"] else p
            on_part = torch.from_numpy(it["part"]).to(device).long()
            ok = pred[ORNL] != NONE_ID
            for k, m in enumerate(models):
                counts[idx, k] = torch.bincount(pred[m].reshape(-1), minlength=co.N_BINS).cpu().numpy()
                cross_o[idx, k] = co._bincount2(pred[ORNL][ok], pred[m][ok], NC, co.N_BINS)
                if "v6" in pred:
                    cross_6[idx, k] = co._bincount2(pred["v6"], pred[m], NC, co.N_BINS)
                part[idx, k] = co._bincount2(on_part, pred[m], 2, co.N_BINS)
                rs_rows[idx, k] = co.rs_row_stats(pred[m])
            tiles = [co.tile_gray(co.display_u8(raw0), device), co.tile_gray(co.display_u8(raw1), device)]
            tiles += [co.tile_label(pred[m], palette) for m in models]
            row = {"build": b, "label": f"{b} · layer {li}", "tiles": tiles}
            page_rows.append(row)
            n_def = int(counts[idx, 0, 2:NC].sum())                  # DSCNN (ORNL) 이 결함으로 낸 화소 수
            if best is None or n_def > best[0]:
                best = (n_def, row)
            print(f"[ornl-all] {idx + 1}/{n_layers}  {b} layer {li}  ū={st['mean']:.1f}  밝기 맞춤 {st['shift']:+.0f}  ({time.time() - t0:.0f}s)")
        over.append(best[1])
        page_no += 1
        co.render_page(page_rows, columns, f"ORNL {b} — random layers: DSCNN (ORNL) vs {vs}    page {page_no} / {n_pages}",
                       out_dir / "pages" / f"page_{page_no:02d}_{b}.png")
        buf = []
    co.render_page(over, columns, f"ORNL builds — one layer per build (most DSCNN (ORNL) defect pixels): DSCNN (ORNL) vs {vs}", out_dir / "overview.png")

    # ----- 수치 -----
    tot = counts.sum(axis=(0, 2))
    share = counts.sum(axis=0) / tot[:, None]                                # (모델, 11)
    doc = {
        "note": "사람 GT 가 없는 사진이다 — 모델끼리의 비교이지 점수가 아니다. dscnn_ornl = ORNL 이 배포한 예측, dscnn_re = DSCNN 재구현 (사람 GT 만). "
                "dscnn_ornl_vs 는 ORNL 의 예측이 '대응 없음' (Misprint · Under Melting) 인 화소를 뺀 일치다.",
        "n_layers": n_layers, "builds": {b: v["layers"] for b, v in builds.items()}, "layer_seed": args.layer_seed, "fold": args.fold,
        "models": models, "checkpoints": {c["key"]: co._rel(c["ckpt"]) for c in cols}, "steps": {c["key"]: c.get("step") for c in cols},
        "img_size": img_size, "dscnn_re_tile_size": args.tile_size, "brightness_by_build": means,
        "class_share": {m: {**{AB[c]: float(share[k, c]) for c in range(NC)}, "no_class": float(share[k, NONE_ID])} for k, m in enumerate(models)},
        "defect_share": {m: float(share[k, 2:NC].sum()) for k, m in enumerate(models)},
        "cad": {m: co.part_overlap(part[:, k].sum(axis=0)) for k, m in enumerate(models)},
        "rs": {m: co.rs_summary(rs_rows[:, k]) for k, m in enumerate(models)},
        "dscnn_ornl_vs": {m: co.agreement(cross_o[:, k].sum(axis=0)) for k, m in enumerate(models) if m != ORNL},
        "by_build": {},
    }
    if "v6" in by_key:
        doc["v6_vs"] = {m: co.agreement(cross_6[:, k].sum(axis=0)) for k, m in enumerate(models) if m != "v6"}
    bi = np.array([b for b, _ in items])
    for b in builds:
        s = counts[bi == b].sum(axis=0)
        s = s / s.sum(axis=1, keepdims=True)
        doc["by_build"][b] = {m: {AB[c]: float(s[k, c]) for c in range(2, NC)} for k, m in enumerate(models)}
        doc["by_build"][b]["_dscnn_ornl_agreement"] = {
            m: co.agreement(cross_o[bi == b][:, k].sum(axis=0))["pixel_agreement"] for k, m in enumerate(models) if m != ORNL}
    (out_dir / "summary.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")

    pct = lambda v: "–" if v is None else (f"{100 * v:.2f}" if v >= 0.0005 else ("0" if v == 0 else "<0.05"))
    f3 = lambda v: "–" if v is None else f"{v:.3f}"
    names = {ORNL: "DSCNN (ORNL 배포 예측)", **{c["key"]: c["name"] for c in cols}}
    L = [f"# ORNL 무작위 {n_layers} 레이어 — DSCNN (ORNL) · DSCNN 재구현 · DefSeg-AM v4 – v9 의 예측 비교", "",
         "**사람 GT 가 없는 사진이다.** 아래는 모델끼리의 비교이지 점수가 아니다 — DSCNN (ORNL) 과의 일치가 높다고 맞는 것이 아니다 (그것도 예측이다).", "",
         "\"DSCNN\" 이 둘이다. **DSCNN (ORNL)** 은 ORNL 이 HDF5 에 넣어 배포한 예측이고 (가중치 비공개), **DSCNN 재구현** 은 같은 논문의 구조를 다시 짜서 사람 GT 만으로 학습한 모델이다.",
         "이 빌드의 사진을 학습에서 본 모델: v4 (Stage 1, B2 – B5 + DSCNN 예측) · v9 (S1, B2 – B5 에 결함을 그려 넣고 나머지는 DSCNN 예측). B1 은 어느 모델도 보지 않았다.", "",
         "| 모델 | ckpt | 입력 |", "|---|---|---|"]
    inp = {"raw": "원본 밝기, 1036²", "stretched": "레이어마다 밝기를 늘린 사진, 1036²", "v8": "밝기를 맞춘 사진 (빌드의 중앙값 → 115), 1036²"}
    for c in cols:
        how = f"원본 밝기 · 원본 해상도, 타일 {args.tile_size}, ū = 빌드에서 뽑은 레이어의 평균" if c["kind"] == "dscnn" else inp[c["input"]]
        L.append(f"| {c['name']} | `{co._rel(c['ckpt'])}` | {how} |")
    L += ["", f"- 레이어: 빌드마다 {args.n_per_build} 장 (seed {args.layer_seed}) — " + ", ".join(f"{b} {v['layers']}" for b, v in builds.items()),
          "- 빌드별 밝기 (뽑은 레이어의 두 사진): " + ", ".join(f"{b} 평균 {v['mean']:.1f} · 중앙값 {v['median']:.0f} (v8 에는 {v['shift']:+.0f})" for b, v in means.items()), "",
          "## DSCNN (ORNL) 과 각 모델의 일치", "",
          "화소 일치 = 두 예측이 같은 클래스를 낸 화소의 비율. 클래스별 값은 두 예측 사이의 IoU 다 (정답과의 IoU 가 아니다). ORNL 의 예측이 새 체계에 대응이 없는 화소 (Misprint · Under Melting) 는 뺐다.", "",
          "| 견준 모델 | 화소 일치 | " + " | ".join(AB) + " |", "|---|---:|" + "---:|" * NC]
    for m in models[1:]:
        a = doc["dscnn_ornl_vs"][m]
        L.append(f"| {names[m]} | {a['pixel_agreement']:.4f} | " + " | ".join(f3(v) for v in a["iou"]) + " |")
    L += ["", "### 빌드별 화소 일치", "", "| 모델 | " + " | ".join(builds) + " |", "|---|" + "---:|" * len(builds)]
    for m in models[1:]:
        L.append(f"| {names[m]} | " + " | ".join(f"{doc['by_build'][b]['_dscnn_ornl_agreement'][m]:.4f}" for b in builds) + " |")
    L += ["", "## 클래스별 예측 화소 비율 (%)", "",
          "| 모델 | " + " | ".join(AB) + " | 대응 없음 | 결함 합 |", "|---|" + "---:|" * (NC + 2)]
    for k, m in enumerate(models):
        L.append(f"| {names[m]} | " + " | ".join(pct(share[k, c]) for c in range(NC)) + f" | {pct(share[k, NONE_ID])} | {pct(share[k, 2:NC].sum())} |")
    L += ["", "## CAD 파트 마스크와의 겹침 · RS 선", "",
          "| 모델 | 파트 IoU | 파트 밖을 Printed 로 낸 비율 (%) | RS 가 있는 행에서 덮은 폭 (중앙값) | RS 행 수 (레이어 중앙값) | 끝까지 이은 행 |", "|---|---:|---:|---:|---:|---:|"]
    for m in models:
        c, r = doc["cad"][m], doc["rs"][m]
        L.append(f"| {names[m]} | {f3(c['part_iou'])} | {pct(c['off_part_printed_rate'])} | {f3(r['row_cover_median'])} | {r['rows_median']:.0f} | {r['full_width_rows']} |")
    if "v6" in by_key:
        L += ["", "## v6 와 각 모델의 일치", "", "| 견준 모델 | 화소 일치 | " + " | ".join(AB) + " |", "|---|---:|" + "---:|" * NC]
        for m in models:
            if m != "v6":
                a = doc["v6_vs"][m]
                L.append(f"| {names[m]} | {a['pixel_agreement']:.4f} | " + " | ".join(f3(v) for v in a["iou"]) + " |")
    L += ["", f"그림: `pages/page_XX_<빌드>.png` — 한 줄이 한 레이어, 열은 사진 두 장과 {nm} 모델의 예측. `overview.png` — 빌드마다 한 장."]
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[ornl-all] 끝 → {out_dir}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
