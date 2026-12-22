"""DIVA 내보내기 (zip 을 푼 폴더) → v6 로더가 그대로 읽는 구성의 데이터셋.

    cd <DefSeg_AM 의 부모 폴더>
    DefSeg_AM/venv/bin/python -m DefSeg_AM.experiments.segmentation.v9_staged.data.convert_diva            # Data/HBNU/HBNU_Dataset_raw* (· diva_labels_*) 전부
    DefSeg_AM/venv/bin/python -m DefSeg_AM.experiments.segmentation.v9_staged.data.convert_diva --overwrite

내보내기를 그대로는 학습에 넣을 수 없는 까닭과 여기서 하는 일:

  1. 방향       내보내기는 DIVA 화면 방향이고 리코팅 축이 세로다. 모델은 리코팅 축 = 가로인 사진으로 배운다 (PLAN_v6 §4).
                두 사진과 라벨에 같은 회전 (시계 90°, `np.rot90(a, -1)` — DIVA 가 추론 때 하는 것과 같다) 을 건다.
  2. recoat_axis `index.csv` 에 열이 없어 v6 로더가 멈춘다. 돌린 뒤의 값 (`horizontal`) 을 적는다.
  3. 크기       라벨의 (H, W) 가 두 사진과 다른 레이어는 라벨을 사진 크기로 늘인다 (최근접. 목록을 `conversion.json` 의 `resized` 에 남긴다).
                DIVA 가 전처리본을 다시 만들어 사진의 크기만 바뀐 경우다. 비가 `LABEL_RESIZE_MAX_RATIO` 를 넘거나 두 사진끼리 다르면 뺀다.
  4. 사진       RGB JPEG / PNG → 회색조 8-bit PNG (v6 로더가 읽을 때 하는 `convert("L")` 와 같은 변환을 미리 한 것).
  5. 중복       여러 내보내기에 같은 (agency, mc_id, pp_id, layer) 가 있으면 `updated_at` 이 늦은 쪽을 쓴다.

레이블 값은 바꾸지 않는다 (0–9, 미레이블 -1). 레이어에 꼬리표 (`flags` 열) 를 붙이고, 그 가운데 `config_v9.EXCLUDE_FLAGS` 의 것
(지금 `no_printed` — Printed 가 한 화소도 없는 라벨) 이 붙은 레이어만 데이터셋에 넣지 않는다 (`conversion.json` 의 `excluded`).
읽기만 하는 폴더: 내보내기. 쓰는 폴더: `--out` (기본 `Data/HBNU/HBNU_Dataset_pbf-2026.11/`).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from ...v6_diva import config_v6 as v6cfg
from ...v6_diva.data.data_gt_v6 import check_dataset_schema
from .. import config_v9 as cfg

_IMAGE_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")
N = v6cfg.N_CLASSES_V6
DIVA_COLUMNS = ["id", "agency", "mc_id", "pp_id", "process_code", "layer", "status", "labeler", "updated_at",
                "width", "height", "unlabeled_px", "swap_sd"]                       # 내보내기와 같은 이름 · 같은 순서
EXTRA_COLUMNS = ["recoat_axis", "machine", "material", "process_type", "orig_ann",   # 변환한 Peregrine 데이터셋과 같은 다섯 열
                 "orig_export", "orig_id", "rot90_cw", "orig_swap_sd", "flags"]


def _find_image(folder: Path, sample_id: str) -> Path | None:
    for ext in _IMAGE_EXTS:
        p = folder / f"{sample_id}{ext}"
        if p.is_file():
            return p
    return None


def _orientation(mask: np.ndarray, min_px: int = 200) -> tuple[int, int]:
    """성분 (min_px 이상) 의 bbox 로 본 (가로형 화소 수, 세로형 화소 수) — 가로:세로 2:1 이상 / 1:2 이하 (PLAN_v6 §4 의 기준)."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0, 0
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    hz = vt = 0
    for i, s in enumerate(ndimage.find_objects(lab)):
        px = int(sizes[i])
        if px < min_px:
            continue
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        if w >= 2 * h:
            hz += px
        elif h >= 2 * w:
            vt += px
    return hz, vt


def _resize_label(ann: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """라벨을 (H, W) 로 늘이거나 줄인다 — 최근접 (화소 중심 기준). 클래스 번호와 미레이블 (-1) 이 그대로 남는다."""
    H, W = hw
    ys = np.minimum(((np.arange(H) + 0.5) * ann.shape[0] / H).astype(np.int64), ann.shape[0] - 1)
    xs = np.minimum(((np.arange(W) + 0.5) * ann.shape[1] / W).astype(np.int64), ann.shape[1] - 1)
    return np.ascontiguousarray(ann[np.ix_(ys, xs)])


def _convert_one(job: dict) -> dict:
    """레이어 하나를 읽어 돌리고 저장한다 → 기록. 라벨의 크기만 다르면 사진 크기로 늘이고, 그 밖의 어긋남은 저장하지 않고 `skip` 을 돌려준다."""
    row, export, out, new_id = job["row"], Path(job["export"]), Path(job["out"]), job["new_id"]
    sid = row["id"]
    rec = {"new_id": new_id, "orig_export": export.name, "orig_id": sid, "process_code": row["process_code"],
           "layer": int(row["layer"]), "skip": None}
    ann_p = export / "annotations" / f"{sid}.npy"
    p0 = _find_image(export / "visible" / "0", sid)
    p1 = _find_image(export / "visible" / "1", sid)
    if not ann_p.is_file() or p0 is None or p1 is None:
        rec["skip"] = "파일이 빠졌다 (annotations / visible/0 / visible/1)"
        return rec
    ann = np.load(ann_p, allow_pickle=False)
    if ann.ndim != 2:
        rec["skip"] = f"라벨이 (H, W) 가 아니다: {ann.shape}"
        return rec
    lo, hi = int(ann.min()), int(ann.max())
    if lo < v6cfg.IGNORE_INDEX or hi >= N:
        rec["skip"] = f"라벨 값이 0–{N - 1} · -1 밖이다 (min={lo}, max={hi})"
        return rec
    imgs = []
    for p in (p0, p1):
        a = np.array(Image.open(p).convert("L"))
        if a.dtype != np.uint8:
            rec["skip"] = f"8-bit 사진이 아니다: {p.name} ({a.dtype})"
            return rec
        imgs.append(a)
    i0, i1 = imgs
    if i0.shape != i1.shape:
        rec["skip"] = f"두 사진의 크기가 다르다: {i0.shape[1]}x{i0.shape[0]} · {i1.shape[1]}x{i1.shape[0]}"
        return rec
    resized_from = None
    if ann.shape != i0.shape:                  # 라벨만 크기가 다르다 → 사진 크기로 늘인다 (돌리기 전, 내보내기의 방향에서)
        ry, rx = ann.shape[0] / i0.shape[0], ann.shape[1] / i0.shape[1]
        if max(ry, rx, 1 / ry, 1 / rx) > cfg.LABEL_RESIZE_MAX_RATIO:
            rec["skip"] = (f"사진과 라벨의 크기가 너무 다르다 (비 x {rx:.3f} · y {ry:.3f}, 허용 {cfg.LABEL_RESIZE_MAX_RATIO}): "
                           f"사진 {i0.shape[1]}x{i0.shape[0]}, 라벨 {ann.shape[1]}x{ann.shape[0]}")
            return rec
        resized_from = {"label_wh": [int(ann.shape[1]), int(ann.shape[0])], "photo_wh": [int(i0.shape[1]), int(i0.shape[0])],
                        "ratio_xy": [round(rx, 4), round(ry, 4)]}
        ann = _resize_label(ann, i0.shape)

    axis = cfg.DIVA_RECOAT_AXIS.get(row["process_code"], cfg.DIVA_DEFAULT_RECOAT_AXIS)
    if axis not in ("vertical", "horizontal"):
        raise ValueError(f"FATAL: {row['process_code']} 의 recoat_axis 가 이상하다: {axis!r}")
    rot = axis != v6cfg.CANONICAL_RECOAT_AXIS
    if rot:                                    # 리코팅 축 세로 → 가로: 시계 방향 90°
        i0, i1, ann = (np.ascontiguousarray(np.rot90(a, -1)) for a in (i0, i1, ann))
    ann = ann.astype(np.int16)
    H, W = ann.shape

    px = np.bincount(ann[ann >= 0].astype(np.int64), minlength=N)[:N]
    unl = int((ann < 0).sum())
    med0, med1 = float(np.median(i0)), float(np.median(i1))
    flags = []
    if unl > cfg.FLAG_MOSTLY_UNLABELED_FRAC * ann.size:
        flags.append("mostly_unlabeled")
    if med1 < cfg.FLAG_VERY_DARK_MEDIAN:
        flags.append("very_dark")
    if resized_from is not None:
        flags.append("label_resized")
    if px[1] == 0:                             # 부품이 없는 층일 수도, 부품을 칠하지 않은 라벨일 수도 있다 — 보고 정한다
        flags.append("no_printed")
    excluded = [f for f in flags if f in cfg.EXCLUDE_FLAGS]
    if not excluded:                           # EXCLUDE_FLAGS 의 꼬리표가 붙은 레이어는 저장하지 않는다 (기록만 남긴다)
        Image.fromarray(i0, mode="L").save(out / "visible" / "0" / f"{new_id}.png")
        Image.fromarray(i1, mode="L").save(out / "visible" / "1" / f"{new_id}.png")
        np.save(out / "annotations" / f"{new_id}.npy", ann)
    rs = _orientation(ann == 4) if px[4] else (0, 0)
    rh = _orientation(ann == 5) if px[5] else (0, 0)
    rec.update({
        "width": W, "height": H, "unlabeled_px": unl, "px": px.tolist(), "median_v0": med0, "median_v1": med1,
        "rot90_cw": int(rot), "flags": flags, "rs_hz_vt": list(rs), "rh_hz_vt": list(rh),
        "src_format": [p0.suffix.lower(), p1.suffix.lower()], "label_resized_from": resized_from,
        "excluded": excluded or None,
    })
    return rec


def _git_stamp() -> str:
    try:
        repo = Path(__file__).resolve().parents[4]
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=30).stdout.strip()
        return f"{head}{'-dirty' if dirty else ''}" if head else "unknown"
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="DIVA 내보내기 → v6 로더가 읽는 구성의 데이터셋")
    ap.add_argument("--src", type=Path, default=cfg.HBNU_DATA_DIR, help="내보내기를 푼 폴더들이 있는 곳")
    ap.add_argument("--exports", nargs="*", default=None, help="쓸 내보내기 폴더 이름 (기본: --src 아래 HBNU_Dataset_raw* · diva_labels_* 전부)")
    ap.add_argument("--out", type=Path, default=cfg.HBNU_PBF_ROOT)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    if args.exports:
        exports = [args.src / e for e in args.exports]
    else:
        exports = sorted({p for g in cfg.HBNU_EXPORT_GLOBS for p in args.src.glob(g) if p.is_dir() and (p / "index.csv").is_file()})
    if not exports:
        raise SystemExit(f"FATAL: {args.src} 에 내보내기 폴더 ({' · '.join(cfg.HBNU_EXPORT_GLOBS)}) 가 없다")
    out: Path = args.out
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"FATAL: {out} 가 이미 있다 — 다시 만들려면 --overwrite")
        if not (out / "conversion.json").is_file():
            raise SystemExit(f"FATAL: {out} 는 이 스크립트가 만든 폴더가 아니다 (conversion.json 없음) — 지우지 않는다")
        shutil.rmtree(out)
    for sub in ("visible/0", "visible/1", "annotations"):
        (out / sub).mkdir(parents=True)

    # 내보내기를 읽어 키 (agency, mc_id, pp_id, layer) 마다 가장 늦게 고친 행 하나를 고른다
    chosen: dict[tuple, tuple[dict, Path]] = {}
    n_rows = 0
    classes_src = None
    for ex in exports:
        check_dataset_schema(ex)                      # pbf-2026.11 · 클래스 10개 · 미레이블 -1 이 아니면 멈춘다
        classes_src = ex / "classes.json"
        with (ex / "index.csv").open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                n_rows += 1
                key = (r["agency"], r["mc_id"], r["pp_id"], r["layer"])
                old = chosen.get(key)
                if old is None or datetime.fromisoformat(r["updated_at"]) > datetime.fromisoformat(old[0]["updated_at"]):
                    chosen[key] = (r, ex)
    n_dup = n_rows - len(chosen)

    def order(k: tuple) -> tuple:
        return (k[0], int(k[1]), int(k[2]), int(k[3]))

    keys = sorted(chosen, key=order)
    jobs = [{"row": chosen[k][0], "export": str(chosen[k][1]), "out": str(out), "new_id": f"{i:07d}"} for i, k in enumerate(keys)]
    print(f"[convert_diva] 내보내기 {len(exports)} 개 · 행 {n_rows} (겹친 키 {n_dup}) → {len(jobs)} 레이어를 옮긴다 → {out}")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        recs = list(pool.map(_convert_one, jobs, chunksize=4))

    # 뺀 레이어의 번호가 비지 않게 다시 매긴다 (저장한 파일 이름도 옮긴다)
    kept = [r for r in recs if r["skip"] is None and not r.get("excluded")]
    skipped = [r for r in recs if r["skip"] is not None]
    excluded = [r for r in recs if r["skip"] is None and r.get("excluded")]      # 읽히기는 했지만 꼬리표 때문에 넣지 않은 레이어
    for i, r in enumerate(kept):
        final = f"{i:07d}"
        if final != r["new_id"]:
            for sub, ext in (("visible/0", "png"), ("visible/1", "png"), ("annotations", "npy")):
                (out / sub / f"{r['new_id']}.{ext}").rename(out / sub / f"{final}.{ext}")
            r["new_id"] = final

    by_new = {(r["orig_export"], r["orig_id"]): r for r in kept}
    rows_out = []
    for k in keys:
        row, ex = chosen[k]
        r = by_new.get((ex.name, row["id"]))
        if r is None:
            continue
        rows_out.append({
            "id": r["new_id"], "agency": row["agency"], "mc_id": row["mc_id"], "pp_id": row["pp_id"],
            "process_code": row["process_code"], "layer": row["layer"], "status": row["status"], "labeler": row["labeler"],
            "updated_at": row["updated_at"], "width": r["width"], "height": r["height"], "unlabeled_px": r["unlabeled_px"],
            "swap_sd": "0",                                      # 내보내기가 이미 바로잡아 보낸다 (안내서 §5.1). 원래 값은 orig_swap_sd
            "recoat_axis": v6cfg.CANONICAL_RECOAT_AXIS, "machine": cfg.DIVA_MACHINE.get(row["mc_id"], ""),
            "material": "", "process_type": "", "orig_ann": f"{ex.name}/annotations/{row['id']}.npy",
            "orig_export": ex.name, "orig_id": row["id"], "rot90_cw": r["rot90_cw"],
            "orig_swap_sd": (row.get("swap_sd") or "0").strip() or "0", "flags": " ".join(r["flags"]),
        })
    rows_out.sort(key=lambda d: d["id"])
    with (out / "index.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=DIVA_COLUMNS + EXTRA_COLUMNS)
        w.writeheader()
        w.writerows(rows_out)
    shutil.copyfile(classes_src, out / "classes.json")

    abbr = v6cfg.CLASS_ABBRS_V6
    with (out / "layer_stats.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "process_code", "layer", "width", "height", "unlabeled_px", "median_v0", "median_v1", *abbr, "flags"])
        for r in kept:
            w.writerow([r["new_id"], r["process_code"], r["layer"], r["width"], r["height"], r["unlabeled_px"],
                        f"{r['median_v0']:.0f}", f"{r['median_v1']:.0f}", *r["px"], " ".join(r["flags"])])

    # 방향 점검: 돌린 뒤에는 RS 가 가로형, RH 가 세로형이어야 한다. 거꾸로인 공정은 recoat_axis 가 기본값과 다른 공정일 수 있다
    per_proc: dict[str, dict] = {}
    for r in kept:
        d = per_proc.setdefault(r["process_code"], {"n": 0, "px": np.zeros(N, np.int64), "rs": np.zeros(2, np.int64), "rh": np.zeros(2, np.int64)})
        d["n"] += 1
        d["px"] += np.array(r["px"], np.int64)
        d["rs"] += np.array(r["rs_hz_vt"], np.int64)
        d["rh"] += np.array(r["rh_hz_vt"], np.int64)
    axis_warn = [p for p, d in per_proc.items() if d["rs"][1] > d["rs"][0] or d["rh"][0] > d["rh"][1]]
    tot = np.sum([d["px"] for d in per_proc.values()], axis=0)
    rs_tot = np.sum([d["rs"] for d in per_proc.values()], axis=0)
    rh_tot = np.sum([d["rh"] for d in per_proc.values()], axis=0)

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    conv = {
        "format": "defseg-diva-converted/1", "schema": v6cfg.SCHEMA_VERSION, "created_at": now, "code": f"DefSeg_AM {_git_stamp()}",
        "source_exports": [e.name for e in exports], "rows_in": n_rows, "duplicate_keys_dropped": n_dup,
        "recoat_axis": v6cfg.CANONICAL_RECOAT_AXIS,
        "rotation": "recoat_axis 가 vertical 인 공정의 두 사진과 라벨에 np.rot90(a, -1) (시계 90°)",
        "recoat_axis_default": cfg.DIVA_DEFAULT_RECOAT_AXIS, "recoat_axis_exceptions": cfg.DIVA_RECOAT_AXIS,
        "image_format": "회색조 8-bit PNG (원본 RGB JPEG / PNG 에 PIL convert('L') 을 건 것)",
        "label_resize": (f"라벨의 크기만 두 사진과 다르면 라벨을 사진 크기로 늘인다 (최근접, 화소 중심 기준, 돌리기 전). "
                         f"가로 · 세로의 비가 {cfg.LABEL_RESIZE_MAX_RATIO} 를 넘으면 뺀다. 사진은 건드리지 않는다"),
        "resized": [{"id": r["new_id"], "orig_export": r["orig_export"], "orig_id": r["orig_id"], "process_code": r["process_code"], "layer": r["layer"],
                     **r["label_resized_from"]} for r in kept if r.get("label_resized_from")],
        "totals": {"layers": len(kept), "processes": len(per_proc), "unlabeled_px": int(sum(r["unlabeled_px"] for r in kept)),
                   "px": {abbr[c]: int(tot[c]) for c in range(N)},
                   "layers_with": {abbr[c]: int(sum(1 for r in kept if r["px"][c] > 0)) for c in range(N)}},
        "axis_check": {"RS_horizontal_vertical_px": [int(v) for v in rs_tot], "RH_horizontal_vertical_px": [int(v) for v in rh_tot],
                       "processes_against_expectation": sorted(axis_warn)},
        "skipped": [{"orig_export": r["orig_export"], "orig_id": r["orig_id"], "process_code": r["process_code"], "layer": r["layer"], "reason": r["skip"]} for r in skipped],
        "exclude_flags": list(cfg.EXCLUDE_FLAGS),
        "excluded": [{"orig_export": r["orig_export"], "orig_id": r["orig_id"], "process_code": r["process_code"], "layer": r["layer"],
                      "reason": " ".join(r["excluded"]), "flags": r["flags"], "px": {abbr[c]: int(r["px"][c]) for c in range(N)}} for r in excluded],
        "flagged": [{"id": r["new_id"], "process_code": r["process_code"], "layer": r["layer"], "flags": r["flags"]} for r in kept if r["flags"]],
        "per_process": {p: {"layers": d["n"], "px": {abbr[c]: int(d["px"][c]) for c in range(N)}} for p, d in sorted(per_proc.items())},
        "layers": [{"id": r["new_id"], "orig_export": r["orig_export"], "orig_id": r["orig_id"], "process_code": r["process_code"], "layer": r["layer"],
                    "width": r["width"], "height": r["height"], "unlabeled_px": r["unlabeled_px"], "px": r["px"],
                    "median_v0": r["median_v0"], "median_v1": r["median_v1"], "flags": r["flags"]} for r in kept],
    }
    (out / "conversion.json").write_text(json.dumps(conv, ensure_ascii=False, indent=1), encoding="utf-8")

    (out / "README.txt").write_text(
        f"""DIVA 내보내기 (HBNU) 를 DefSeg_AM 의 학습용으로 옮긴 레이블 데이터셋
스키마: {v6cfg.SCHEMA_VERSION} (classes.json) · 만든 시각: {now} · 코드: DefSeg_AM {_git_stamp()}
층 수: {len(kept)} (공정 {len(per_proc)} 개) · 원본: {', '.join(e.name for e in exports)}

구성은 DIVA 의 내보내기 zip, 그리고 변환한 Peregrine 데이터셋 (Data/ORNL/DSCNN_Dataset_pbf-2026.11) 과 같다.
visible/0/{{id}}.png   Scanning (레이저 용융 직후) — 회색조 8-bit PNG
visible/1/{{id}}.png   Deposition (분말 도포 직후)
annotations/{{id}}.npy   int16 (H, W) — 클래스 id 0~9, 미레이블 -1
index.csv          앞의 13 열은 DIVA 내보내기와 같은 이름 · 같은 순서. 그 뒤는 여기서 더한 열
classes.json       내보내기의 것 그대로
conversion.json    옮긴 규칙 · 뺀 레이어 · 꼬리표가 붙은 레이어 · 공정별 · 레이어별 화소 수
layer_stats.csv    레이어별 클래스 화소 수 · 사진의 밝기 중앙값

내보내기와 다른 점
- 방향: 두 사진과 라벨을 시계 방향으로 90° 돌렸다 (np.rot90(a, -1)). 내보내기는 리코팅 축이 세로인 DIVA 화면 방향이고,
  DefSeg_AM 은 리코팅 축이 가로인 사진으로 배운다 (index.csv 의 recoat_axis = horizontal, rot90_cw = 1).
  그래서 width · height 가 내보내기와 서로 바뀌어 있다. DIVA 가 추론을 부를 때 하는 회전과 같은 연산이다.
- 사진: RGB JPEG / PNG 를 회색조 PNG 로 바꿨다 (PIL convert("L")). 다시 압축하지 않으려고 PNG 로 저장했다.
- id: 이 폴더 안에서 다시 매긴 일련번호다. 내보내기의 id 는 orig_id, 내보내기 이름은 orig_export.
  같은 층인지는 (agency, mc_id, pp_id, layer) 로 판단한다. `{{process_code}}/{{layer:07d}}` 가 DefSeg_AM 의 표본 이름이다.
- 크기를 맞춘 레이어: 라벨의 크기만 두 사진과 다른 레이어는 라벨을 사진 크기로 늘였다 (최근접 — conversion.json 의 resized, flags 의 label_resized).
  DIVA 가 그 공정의 전처리본을 다시 만들어 사진의 크기가 바뀐 경우다. 사진은 손대지 않았다.
- 뺀 레이어: 파일이 빠졌거나, 두 사진끼리 크기가 다르거나, 라벨과 사진의 가로 · 세로 비가 {cfg.LABEL_RESIZE_MAX_RATIO} 를 넘는 레이어 (conversion.json 의 skipped).
- 꼬리표 때문에 넣지 않은 레이어: {' · '.join(cfg.EXCLUDE_FLAGS)} 가 붙은 레이어 (conversion.json 의 excluded — 지금 {len(excluded)} 장).
  no_printed 는 부품을 Printed 로 칠하지 않은 라벨이라, 넣으면 "부품 = Powder" 를 배우게 된다.
- 꼬리표 (flags 열): mostly_unlabeled = 미레이블이 절반을 넘는다, very_dark = 도포 직후 사진의 밝기 중앙값이 {cfg.FLAG_VERY_DARK_MEDIAN:.0f} 아래,
  label_resized = 라벨을 사진 크기로 늘였다, no_printed = Printed 가 한 화소도 없다 (부품을 칠하지 않은 라벨일 수 있다).
  위의 것 말고는 꼬리표로 빼지 않았다 — 분할 · 학습에서 보고 정한다.
- machine · material · process_type 은 비어 있다 (내보내기에 없다).

다시 만들기 (DefSeg_AM 의 부모 폴더에서): DefSeg_AM/venv/bin/python -m DefSeg_AM.experiments.segmentation.v9_staged.data.convert_diva --overwrite
""", encoding="utf-8")

    print(f"[convert_diva] 옮긴 레이어 {len(kept)} · 뺀 레이어 {len(skipped)} · 꼬리표로 넣지 않은 레이어 {len(excluded)} · 공정 {len(per_proc)}")
    for r in excluded:
        print(f"    넣지 않음  {r['orig_export']}/{r['orig_id']}  {r['process_code']} L{r['layer']}: {' '.join(r['excluded'])}")
    for r in skipped:
        print(f"    뺌  {r['orig_export']}/{r['orig_id']}  {r['process_code']} L{r['layer']}: {r['skip']}")
    for r in kept:
        f = r.get("label_resized_from")
        if f:
            print(f"    라벨을 늘임  {r['new_id']}  {r['process_code']} L{r['layer']}: 라벨 {f['label_wh'][0]}x{f['label_wh'][1]} → 사진 {f['photo_wh'][0]}x{f['photo_wh'][1]}")
    for r in kept:
        if r["flags"]:
            print(f"    꼬리표  {r['new_id']}  {r['process_code']} L{r['layer']}: {' '.join(r['flags'])}")
    print("    클래스별 화소: " + "  ".join(f"{abbr[c]} {int(tot[c]):,}" for c in range(N)))
    print(f"    방향 점검 (200 px 이상의 성분, 화소): RS 가로형 {int(rs_tot[0]):,} / 세로형 {int(rs_tot[1]):,} · RH 가로형 {int(rh_tot[0]):,} / 세로형 {int(rh_tot[1]):,}")
    if axis_warn:
        print(f"    !! 방향이 기대와 다른 공정 {len(axis_warn)} 개: {', '.join(sorted(axis_warn))} — config_v9.DIVA_RECOAT_AXIS 를 확인한다")


if __name__ == "__main__":
    main()
