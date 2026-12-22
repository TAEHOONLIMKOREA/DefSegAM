"""S1 의 학습용 데이터셋 — 그려 넣기 세트의 라벨에서 비어 있는 화소를 DSCNN 라벨로 채운다 (PLAN_v9 §3.5).

    cd <DefSeg_AM 의 부모 폴더>
    DefSeg_AM/venv/bin/python -m DefSeg_AM.experiments.segmentation.v9_staged.data.dscnn_rest                 # ins_v1 → cache/v9_s1/ins_v1__dscnn/
    DefSeg_AM/venv/bin/python -m DefSeg_AM.experiments.segmentation.v9_staged.data.dscnn_rest --rest none     # 나머지를 미레이블로 둔 것 (GS-U)

그려 넣기 세트 (`cache/genaug/sets/<세트>/`, gen_photo/only_ornl_gt 가 만든다) 에는 **넣은 것만** 라벨이 있다. 여기서 한 장의 라벨을 이렇게 만든다:

    다시 그리지 않은 화소   ORNL 이 배포한 DSCNN 예측 (v1 캐시의 label.npy) 을 새 번호로 옮긴 값 (`config_v9.ORNL12_TO_NEW`)
    다시 그린 화소          세트의 라벨 그대로 — 넣은 결함은 그 클래스, 빈 그리기의 안쪽은 정상, 둘레의 띠는 미레이블 (-1)

다시 그린 화소에는 DSCNN 라벨을 쓰지 않는다 — 그 예측은 그리기 전의 사진을 본 것이다.

만드는 폴더는 v6 의 로더가 그대로 읽는 구성이다 (`visible/` 은 세트의 사진으로 가는 상대 링크, `annotations/` · `index.csv` · `classes.json`).
`s1_labels.json` 에 대응표 · 클래스별 화소 수 · 점검 (관문 I4) 을 남긴다.

**DSCNN 예측을 학습 라벨로 쓰는 것은 v9 의 S1 뿐이다** (v5 – v8 은 쓰지 않았다 — 사용자의 결정, PLAN_v9 §0).

점검 I4 (PLAN_v9 §3.8): DSCNN 의 Printed 가 CAD 의 파트 자리 안에 있는가 — 두 캐시 (사진 · 라벨) 의 층과 좌표가 맞게 짝지어졌는지를 본다.
  재는 값은 "DSCNN 이 Printed 라 한 화소 가운데 CAD 파트 (3 px 넓힌 것) 안에 있는 비율" 이다. 맞게 짝지어졌으면 0.99 이상이고,
  40 px 어긋나거나 좌우가 뒤집히면 0.10 – 0.37 로 떨어진다 (2026-11-27, 빌드마다 12 장에서 잰 값).
  계획에 적었던 IoU 0.75 는 기준으로 쓸 수 없었다 — 층과 좌표가 맞아도 0.27 – 0.88 이다 (DSCNN 이 파트의 일부를 Under Melting · Spatter 로 부르고,
  파트가 화면의 1% 인 얇은 형상에서는 경계 한두 화소가 IoU 를 크게 깎는다). IoU 는 기록만 한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

from .....common.config import ORNL_CLASS_NAMES
from ...v6_diva import config_v6 as v6cfg
from .. import config_v9 as cfg

N = v6cfg.N_CLASSES_V6
ABBR = v6cfg.CLASS_ABBRS_V6
I4_MIN_INSIDE = 0.95                   # DSCNN 의 Printed 가운데 CAD 파트 (3 px 넓힌 것) 안에 있는 비율 (빌드 평균) 이 이보다 낮으면 멈춘다
_SQ = np.ones((3, 3), dtype=bool)
_LUT = np.full(256, -1, dtype=np.int8)                 # ORNL 12-class (int8, -1 포함) → 새 번호. 색인은 uint8 로 본 값
for _k, _v in cfg.ORNL12_TO_NEW.items():
    _LUT[_k] = _v

_G: dict = {}                          # worker 가 연 memmap


def _read_touched(root: Path, sid: str) -> np.ndarray:
    z = np.load(root / "touched" / f"{sid}.npz")
    h, w = (int(v) for v in z["shape"])
    return np.unpackbits(z["touched"])[:h * w].reshape(h, w).astype(bool)


def _label_row(build: str, orig_layer: int) -> tuple[np.ndarray, int]:
    """DSCNN 라벨 캐시에서 그 빌드의 (memmap, 층의 위치)."""
    if build not in _G:
        d = cfg.DSCNN_LABEL_DIR / build
        idx = np.load(d / "meta.npz")["orig_layer_idxs"]
        _G[build] = (np.load(d / "label.npy", mmap_mode="r"), idx)
    lab, idx = _G[build]
    k = int(np.searchsorted(idx, orig_layer))
    if k >= len(idx) or int(idx[k]) != int(orig_layer):
        raise RuntimeError(f"FATAL: DSCNN 라벨 캐시 {build} 에 층 {orig_layer} 가 없다")
    return lab, k


def _one(job: dict) -> dict:
    src, out, sid, rest = Path(job["src"]), Path(job["out"]), job["id"], job["rest"]
    ann = np.load(src / "annotations" / f"{sid}.npy")
    touched = _read_touched(src, sid)
    if ann.shape != touched.shape:
        raise RuntimeError(f"FATAL: {sid} 의 라벨과 다시 그린 자리의 크기가 다르다")
    if (ann[~touched] != v6cfg.IGNORE_INDEX).any():
        raise RuntimeError(f"FATAL: {sid} — 다시 그리지 않은 화소에 세트의 라벨이 적혀 있다")
    rec = {"id": sid, "build": job["build"], "inserted_px": np.bincount(ann[ann >= 0].astype(np.int64), minlength=N)[:N].tolist()}
    if rest == "dscnn":
        lab, k = _label_row(job["build"], job["orig_layer"])
        d12 = np.asarray(lab[k])
        if d12.shape != ann.shape:
            raise RuntimeError(f"FATAL: {sid} — DSCNN 라벨의 크기 {d12.shape} 가 세트의 {ann.shape} 와 다르다")
        mapped = _LUT[d12.view(np.uint8)]
        final = np.where(touched, ann, mapped).astype(np.int8)
        rec["dscnn12_px"] = np.bincount(d12[d12 >= 0].astype(np.int64), minlength=12)[:12].tolist()
        if job.get("part") is not None:                                    # 점검 I4 — 이 장의 CAD 파트 자리와 DSCNN 의 Printed
            part = np.load(job["part"], mmap_mode="r")[job["row"]] > 0
            pr = d12 == 1
            u = int((pr | part).sum())
            rec["printed_iou"] = float((pr & part).sum() / u) if u else None
            wide = ndimage.binary_dilation(part, structure=_SQ, iterations=3)
            rec["printed_inside"] = float((pr & wide).sum() / pr.sum()) if pr.any() else None
    else:
        final = ann.astype(np.int8)
    rec["px"] = np.bincount(final[final >= 0].astype(np.int64), minlength=N)[:N].tolist()
    rec["unlabeled_px"] = int((final < 0).sum())
    rec["touched_px"] = int(touched.sum())
    if rest == "none" and int(sum(rec["px"])) < int(job["min_labeled"]):
        rec["dropped"] = True                        # 라벨이 (거의) 없는 장은 쓰지 않는다 — 배울 것이 없고, 그런 장만 모인 배치에서 loss 가 nan 이 된다
        return rec
    tmp = out / "annotations" / f".{sid}.tmp.npy"
    np.save(tmp, final)
    tmp.replace(out / "annotations" / f"{sid}.npy")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="S1 의 학습용 데이터셋 — 그려 넣기 세트 + 나머지 화소의 라벨")
    ap.add_argument("--set", default=cfg.INSERT_SET, help="그려 넣기 세트의 이름 (cache/genaug/sets/ 아래)")
    ap.add_argument("--rest", default="dscnn", choices=cfg.REST_MODES, help="나머지 화소: dscnn = DSCNN 라벨, none = 미레이블")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check-every", type=int, default=5, help="점검 I4 를 이 간격의 장에서 잰다 (1 = 전부)")
    args = ap.parse_args()

    src = cfg.INSERT_SETS_DIR / args.set
    if not (src / "manifest.json").is_file():
        raise SystemExit(f"FATAL: 그려 넣기 세트 {src} 없음 (또는 만드는 중 — manifest.json 이 없다). gen_photo/only_ornl_gt 의 insert phase 로 만든다")
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if man.get("kind") != "insert":
        raise SystemExit(f"FATAL: {src} 는 그려 넣기 세트가 아니다 (kind={man.get('kind')!r}) — 레이어를 통째로 그린 세트에는 DSCNN 라벨을 채울 수 없다")
    out = cfg.s1_root(args.set, args.rest)
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"FATAL: {out} 가 이미 있다 — 다시 만들려면 --overwrite")
        if not (out / cfg.S1_RECORD).is_file() and any(out.iterdir()):
            raise SystemExit(f"FATAL: {out} 는 이 스크립트가 만든 폴더가 아니다 ({cfg.S1_RECORD} 없음) — 지우지 않는다")
        shutil.rmtree(out)
    (out / "annotations").mkdir(parents=True)
    os.symlink(os.path.relpath(src / "visible", out), out / "visible")     # 사진은 세트의 것을 그대로 쓴다 (호스트 · 컨테이너에서 같은 상대 위치)

    builds = sorted({m["build"] for m in man["layers"]})
    if args.rest == "dscnn":
        for b in builds:
            if not (cfg.DSCNN_LABEL_DIR / b / "label.npy").is_file():
                raise SystemExit(f"FATAL: DSCNN 라벨 캐시 {cfg.DSCNN_LABEL_DIR / b} 없음 (v1 의 build_cache 가 만든 것)")
    canvas = cfg.CANVAS_DIR
    jobs = []
    for i, m in enumerate(man["layers"]):
        part = canvas / m["build"] / "part_mask.npy"
        jobs.append({"src": str(src), "out": str(out), "id": m["id"], "build": m["build"], "row": int(m["row"]),
                     "orig_layer": int(m["orig_layer"]), "rest": args.rest, "min_labeled": cfg.S1_MIN_LABELED_PX,
                     "part": str(part) if (args.rest == "dscnn" and i % max(1, args.check_every) == 0 and part.is_file()) else None})
    print(f"[dscnn_rest] 세트 {args.set} ({len(jobs)} 장, 빌드 {' · '.join(builds)}) → {out}   나머지 화소: "
          + ("DSCNN 라벨 (ORNL 이 배포한 예측)" if args.rest == "dscnn" else "미레이블"))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        recs = list(pool.map(_one, jobs, chunksize=8))
    # 나머지를 미레이블로 둘 때: 라벨이 S1_MIN_LABELED_PX 화소에 못 미치는 장 (아무것도 넣지 않은 장 등) 은 데이터셋에 넣지 않는다
    dropped = [r["id"] for r in recs if r.get("dropped")]
    recs = [r for r in recs if not r.get("dropped")]
    if not recs:
        raise SystemExit("FATAL: 라벨이 있는 장이 하나도 없다")

    # index.csv — 세트의 것에서 미레이블 수만 고친다 (뺀 장의 줄은 적지 않는다)
    with (src / "index.csv").open(encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        fields, rows = rd.fieldnames, list(rd)
    by_id = {r["id"]: r for r in recs}
    rows = [r for r in rows if r["id"] in by_id]
    for r in rows:
        r["unlabeled_px"] = by_id[r["id"]]["unlabeled_px"]
        r["orig_ann"] = r["orig_ann"].replace("labels: inserted pixels only", "labels: inserted + " + ("DSCNN predictions elsewhere" if args.rest == "dscnn" else "unlabeled elsewhere"))
    with (out / "index.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    shutil.copy(src / "classes.json", out / "classes.json")

    tot = np.sum([r["px"] for r in recs], axis=0)
    ins = np.sum([r["inserted_px"] for r in recs], axis=0)
    n_px = sum(r["unlabeled_px"] for r in recs) + int(tot.sum())
    per_build = {}
    for b in builds:
        rb = [r for r in recs if r["build"] == b]
        pb = np.sum([r["px"] for r in rb], axis=0)
        d = {"layers": len(rb), "px_frac": {ABBR[c]: float(pb[c] / max(1, sum(r["unlabeled_px"] for r in rb) + int(pb.sum()))) for c in range(N)}}
        ious = [r["printed_iou"] for r in rb if r.get("printed_iou") is not None]
        ins_ = [r["printed_inside"] for r in rb if r.get("printed_inside") is not None]
        if ins_:
            d["printed_inside_mean"] = float(np.mean(ins_))
            d["printed_inside_min"] = float(np.min(ins_))
            d["printed_iou_mean"] = float(np.mean(ious))
            d["check_layers"] = len(ins_)
        per_build[b] = d
    doc = {
        "format": "defseg-v9-s1/1", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600)),
        "insert_set": {"name": man["name"], "created": man["created"], "n_layers": man["n_layers"], "builds": man["builds"],
                       "classes": man["classes"], "generator": man["generator"], "gt_holdout": man.get("gt_holdout"),
                       "objects": man.get("objects"), "touched_frac": man.get("touched_frac")},
        "rest": args.rest,
        "min_labeled_px": cfg.S1_MIN_LABELED_PX if args.rest == "none" else None,
        "dropped_layers": {"n": len(dropped), "rule": f"labeled pixels < {cfg.S1_MIN_LABELED_PX} (rest = none only)", "ids": dropped},
        "rest_label_source": (f"ORNL-distributed DSCNN predictions (cache {cfg.DSCNN_LABEL_DIR.name}/<build>/label.npy, argmax, ORNL 12-class)"
                              if args.rest == "dscnn" else None),
        "ornl12_to_new": ({f"{k} {ORNL_CLASS_NAMES[k]}": (ABBR[v] if v >= 0 else "unlabeled") for k, v in cfg.ORNL12_TO_NEW.items()}
                          if args.rest == "dscnn" else None),
        "rule": "redrawn pixels keep the set's label (inserted class / normal inside blank redraws / -1 on the ring); all other pixels get the rest label",
        "totals": {"layers": len(recs), "px": {ABBR[c]: int(tot[c]) for c in range(N)},
                   "px_frac": {ABBR[c]: float(tot[c] / n_px) for c in range(N)},
                   "unlabeled_frac": float(sum(r["unlabeled_px"] for r in recs) / n_px),
                   "inserted_px": {ABBR[c]: int(ins[c]) for c in range(N)},
                   "layers_with": {ABBR[c]: int(sum(1 for r in recs if r["px"][c] > 0)) for c in range(N)}},
        "per_build": per_build,
    }
    (out / cfg.S1_RECORD).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[dscnn_rest] {len(recs)} 장 ({time.time() - t0:.0f}초)"
          + (f" — 라벨이 {cfg.S1_MIN_LABELED_PX} 화소에 못 미치는 {len(dropped)} 장은 뺐다" if dropped else ""))
    print("    클래스별 화소 비율: " + "  ".join(f"{ABBR[c]} {100 * tot[c] / n_px:.3f}%" for c in range(N)) + f"   미레이블 {100 * doc['totals']['unlabeled_frac']:.2f}%")
    print("    그 가운데 넣은 것: " + "  ".join(f"{ABBR[c]} {int(ins[c]):,}" for c in range(N) if ins[c]))
    bad = []
    for b, d in per_build.items():
        if "printed_inside_mean" in d:
            print(f"    점검 I4  {b}: DSCNN 의 Printed 가 CAD 파트 안에 있는 비율 평균 {d['printed_inside_mean']:.3f} (최소 {d['printed_inside_min']:.3f}, {d['check_layers']} 장) · IoU 평균 {d['printed_iou_mean']:.3f} (참고)")
            if d["printed_inside_mean"] < I4_MIN_INSIDE:
                bad.append(b)
    if bad:
        raise SystemExit(f"FATAL: 점검 I4 — 빌드 {bad} 에서 DSCNN 의 Printed 가 CAD 파트 밖에 있다 (안에 있는 비율 < {I4_MIN_INSIDE}). 층이나 좌표가 어긋났다")


if __name__ == "__main__":
    main()
