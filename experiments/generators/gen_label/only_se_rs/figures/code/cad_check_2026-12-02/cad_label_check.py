"""CAD 파트 자리와 라벨 맵의 파트 영역이 맞는가 (2026-12-02, gen_labelmap 계획의 점검 — 저장소 코드가 아니다).

무엇을 견주나
    CAD        = ORNL HDF5 의 `slices/part_ids > 0` (슬라이싱에서 나온 그 층의 파트 단면)
    라벨 맵     = 같은 층, 같은 화소 격자의 라벨 맵 둘
        dscnn  = ORNL 이 배포한 DSCNN 예측 (`slices/segmentation_results`, 12-class)
        v6     = 사람 GT 만으로 배운 우리 모델 (v6 전수 학습) 의 예측 — 사람 GT 식의 라벨이 이 빌드에서 어떻게 놓이는가
    사람 GT (DSCNN_Dataset 125 레이어 · HBNU 199 레이어) 에는 CAD 가 없어 직접 견줄 수 없다.

레이어: v6 의 ORNL 비교가 뽑아 둔 무작위 100 층 (빌드마다 20, seed 42) — v6 의 원본 해상도 예측이 저장돼 있다 (`…/ornl_random100_last/preds/`).

라벨 맵의 "파트 영역" = 파트 위에 놓이는 클래스의 합집합
    dscnn: Printed · Swelling · Super-Elevation · Misprint · Over Melting · Under Melting
    v6   : Printed · SE · OM
PLAN_LABELMAP §2.2 의 규칙은 여기에 "구멍을 메운다" 를 더한다 — 그 규칙이 맞는지도 함께 본다 (§6).

재는 것 (원본 해상도 1842²)
    겹침       IoU, CAD → 라벨 (CAD 파트 화소 가운데 라벨도 파트인 비율), 라벨 → CAD
    위치       라벨을 (dy, dx) 만큼 옮겨 IoU 가 가장 높은 이동 (±8 px, 판 전체와 사분면 넷) — 정합이 어긋났으면 0 이 아니다
    굵기       CAD 를 k px 불리거나 깎아 IoU 가 가장 높은 k, 라벨의 바깥 경계가 CAD 경계에서 떨어진 거리 (+ 는 라벨이 더 넓다)
    파트 단위   CAD 의 파트 가운데 라벨에 없는 것, 라벨의 파트 가운데 CAD 에 없는 것
    어긋난 화소 CAD 에만 있는 화소를 라벨이 무엇이라 했나
    구멍       CAD 자체에 구멍이 있는가, 라벨의 구멍을 메우면 CAD 와 더 맞는가 덜 맞는가
    사람 GT    (CAD 없이) 사람 GT 324 레이어의 파트 영역에 난 구멍이 무엇인가 — 분말인가 결함인가

실행 (호스트 CPU, 3DP_VPPM/ 에서, 약 2분):
    DefSeg_AM/venv/bin/python DefSeg_AM/figures/gen_labelmap/cad_check_2026-12-02/cad_label_check.py
"""
from __future__ import annotations

import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                      # DefSeg_AM
sys.path.insert(0, str(REPO.parent))        # 3DP_VPPM

from DefSeg_AM.common import config as ccfg  # noqa: E402

V6_RUN = "vitb14_reg_dpt_dual_sz1036_10cls_v6"
PRED_DIR = REPO / "figures" / V6_RUN / "v6" / "full" / "ornl_random100_last"
GT_ROOTS = {"기존 GT": ccfg.PROJECT_ROOT / "ORNL_Data" / "DSCNN_Dataset_pbf-2026.11",
            "HBNU GT": ccfg.PROJECT_ROOT / "HBNU_Data" / "HBNU_Dataset_pbf-2026.11"}
BUILDS = ("B1", "B2", "B3", "B4", "B5")

ORNL12 = ccfg.ORNL_CLASS_NAMES
NEW10 = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
PART_SIDE = {"dscnn": (1, 5, 7, 9, 10, 11), "v6": (1, 6, 8)}
POWDER = 0
NAMES = {"dscnn": ORNL12, "v6": NEW10}
SOURCES = ("dscnn", "v6")
SRC_LABEL = {"dscnn": "DSCNN (ORNL 배포)", "v6": "v6 (사람 GT 로 학습)"}

SHIFT_R = 8                      # 위치 탐색 범위 (px)
GROW = range(-4, 5)              # CAD 를 불리고 깎는 폭 (px)
MIN_COMP = 100                   # 파트 단위 집계에 넣는 최소 넓이 (px)
BAND = 2                         # "경계 띠를 뺀 일치" 에서 빼는 띠의 반폭 (px)
MATCH_R = 15                     # 라벨 경계의 거리를 셀 때 CAD 경계에서 이 안의 것만 (짝이 있는 파트)
HOLE_T = (100, 300, 1000, 3000)  # "작은 구멍만 메운다" 의 넓이 문턱 (1036² 기준 px — 원본에서는 넓이 비로 환산)
REF = 1036
S8 = np.ones((3, 3), bool)


# ─────────────────────────────── 읽기 ───────────────────────────────

def read_layer(build: str, li: int, photo: bool = False):
    path = ccfg.ORNL_HDF5_DIR / ccfg.ORNL_BUILD_FILES[build]
    with h5py.File(path, "r") as f:
        cad = np.asarray(f["slices/part_ids"][li] > 0)
        seg = f["slices/segmentation_results"]
        lab = np.full(cad.shape, -1, np.int8)
        for c in range(12):                       # 큰 번호가 덮어쓴다 (v4 – v6 와 같은 규칙)
            lab[np.asarray(seg[str(c)][li]).astype(bool)] = c
        img = np.clip(np.rint(np.asarray(f["slices/camera_data/visible/0"][li])), 0, 255).astype(np.uint8) if photo else None
    z = np.load(PRED_DIR / "preds" / f"{build}_{li:04d}.npz")
    if not np.array_equal(z["part"], cad):
        raise RuntimeError(f"FATAL: {build} {li} — 저장된 CAD 와 HDF5 의 CAD 가 다르다")
    return cad, {"dscnn": lab, "v6": z["v6"]}, img


def part_region(lab: np.ndarray, src: str) -> np.ndarray:
    return np.isin(lab, PART_SIDE[src])


def holes_of(region: np.ndarray):
    """region 에 갇힌 구멍들 → (라벨 그림, 개수, 넓이들)."""
    hole = ndi.binary_fill_holes(region) & ~region
    lh, nh = ndi.label(hole, structure=S8)
    size = np.bincount(lh.ravel(), minlength=nh + 1)[1:] if nh else np.zeros(0, np.int64)
    return lh, nh, size


# ─────────────────────────────── 재기 ───────────────────────────────

def best_shift(L: np.ndarray, C: np.ndarray, r: int = SHIFT_R):
    """라벨 L 이 CAD C 에서 (dy, dx) 만큼 옮겨져 있다고 볼 때 IoU 가 가장 높은 이동. cc[d] = Σ L[x + d] · C[x]."""
    aL, aC = float(L.sum()), float(C.sum())
    cc = np.fft.irfft2(np.fft.rfft2(L.astype(np.float32)) * np.conj(np.fft.rfft2(C.astype(np.float32))), s=L.shape)
    win = np.empty((2 * r + 1, 2 * r + 1), np.float64)
    for i, dy in enumerate(range(-r, r + 1)):
        for j, dx in enumerate(range(-r, r + 1)):
            win[i, j] = cc[dy % L.shape[0], dx % L.shape[1]]
    iou_ = win / np.maximum(aL + aC - win, 1.0)
    i, j = np.unravel_index(np.argmax(iou_), iou_.shape)

    def sub(v_m, v_0, v_p):                       # 세 점 포물선의 꼭짓점 (소수 화소)
        den = v_m - 2 * v_0 + v_p
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (v_m - v_p) / den, -0.5, 0.5))

    fy = sub(iou_[i - 1, j], iou_[i, j], iou_[i + 1, j]) if 0 < i < 2 * r else 0.0
    fx = sub(iou_[i, j - 1], iou_[i, j], iou_[i, j + 1]) if 0 < j < 2 * r else 0.0
    return {"dy": i - r + fy, "dx": j - r + fx, "iou_best": float(iou_[i, j]), "iou_0": float(iou_[r, r])}


def compare(L: np.ndarray, C: np.ndarray, lab: np.ndarray, d_out: np.ndarray, d_in: np.ndarray, n_cls: int) -> dict:
    aL, aC = int(L.sum()), int(C.sum())
    out = {"aL": aL, "aC": aC, "inter": int((L & C).sum())}

    # 위치 — 판 전체와 사분면
    out["shift"] = best_shift(L, C)
    h, w = C.shape
    quads = {}
    for name, (ys, xs) in {"위왼": (slice(0, h // 2), slice(0, w // 2)), "위오른": (slice(0, h // 2), slice(w // 2, w)),
                           "아래왼": (slice(h // 2, h), slice(0, w // 2)), "아래오른": (slice(h // 2, h), slice(w // 2, w))}.items():
        Lq, Cq = np.zeros_like(L), np.zeros_like(C)
        Lq[ys, xs], Cq[ys, xs] = L[ys, xs], C[ys, xs]
        if Cq.sum() >= 3000 and Lq.sum() >= 3000:
            quads[name] = best_shift(Lq, Cq)
    out["quads"] = quads

    # 굵기 — CAD 를 k px 불리거나 깎았을 때의 IoU
    grow = {}
    for k in GROW:
        Ck = C if k == 0 else (d_out <= k if k > 0 else d_in > -k)
        i_k = int((L & Ck).sum())
        grow[k] = i_k / max(aL + int(Ck.sum()) - i_k, 1)
    out["grow"] = grow

    # 구멍 — 라벨의 구멍, CAD 의 구멍
    Lf = ndi.binary_fill_holes(L)
    Cf = ndi.binary_fill_holes(C)
    cad_hole = Cf & ~C
    out["fill"] = {
        "aLf": int(Lf.sum()), "inter_f": int((Lf & C).sum()),                 # 라벨의 구멍을 다 메웠을 때 (계획서의 규칙)
        "aCf": int(Cf.sum()), "inter_ff": int((Lf & Cf).sum()),               # CAD 의 구멍도 메웠을 때
        "cad_hole": int(cad_hole.sum()),                                        # CAD 자체의 구멍 넓이
        "cad_hole_powder": int((cad_hole & (lab == POWDER)).sum()),             # 그 가운데 라벨이 분말이라 한 화소
        "filled_in_cad": int(((Lf & ~L) & C).sum()), "filled_out_cad": int(((Lf & ~L) & ~C).sum()),   # 메운 화소가 CAD 안 / 밖
    }
    # 작은 구멍만 메우는 규칙, 분말이 없는 구멍만 메우는 규칙
    lh, nh, hsize = holes_of(L)
    scale = (max(L.shape) / REF) ** 2
    rules = {}
    if nh:
        in_cad = np.bincount(lh.ravel(), weights=C.ravel().astype(np.float64), minlength=nh + 1)[1:]
        pow_px = np.bincount(lh.ravel(), weights=(lab == POWDER).ravel().astype(np.float64), minlength=nh + 1)[1:]
        for t in HOLE_T:
            keep = hsize <= t * scale
            rules[f"small{t}"] = {"add": int(hsize[keep].sum()), "add_in": int(in_cad[keep].sum())}
        keep = pow_px / np.maximum(hsize, 1) < 0.05
        rules["nopowder"] = {"add": int(hsize[keep].sum()), "add_in": int(in_cad[keep].sum())}
    else:
        for t in HOLE_T:
            rules[f"small{t}"] = {"add": 0, "add_in": 0}
        rules["nopowder"] = {"add": 0, "add_in": 0}
    out["rules"] = rules

    # 라벨의 바깥 경계가 CAD 경계에서 떨어진 거리 (+ = CAD 밖, 라벨이 더 넓다). 구멍의 경계는 세지 않는다
    edge = Lf & ~ndi.binary_erosion(Lf)
    s = np.where(C, -(d_in - 1.0), d_out)[edge]
    s = s[np.abs(s) <= MATCH_R]
    out["edge"] = None if s.size < 200 else {
        "n": int(s.size), "median": float(np.median(s)), "mean": float(s.mean()),
        "abs_p50": float(np.median(np.abs(s))), "abs_p90": float(np.percentile(np.abs(s), 90)),
        "within1": float((np.abs(s) <= 1).mean()), "within2": float((np.abs(s) <= 2).mean()), "within3": float((np.abs(s) <= 3).mean()),
    }

    # 경계 띠 (±BAND px) 를 뺀 일치, CAD 화소 가운데 경계 띠에 드는 비율 (파트가 얼마나 가는가)
    band_in, band_out = C & (d_in <= BAND), ~C & (d_out <= BAND)
    core = ~(band_in | band_out)
    out["core"] = {"inter": int((L & C & core).sum()), "aL": int((L & core).sum()), "aC": int((C & core).sum()), "band_in": int(band_in.sum())}

    # 파트 단위
    lc, nc = ndi.label(C, structure=S8)
    if nc:
        size = np.bincount(lc.ravel(), minlength=nc + 1)[1:]
        cov = np.bincount(lc.ravel(), weights=L.ravel().astype(np.float64), minlength=nc + 1)[1:] / np.maximum(size, 1)
        big = size >= MIN_COMP
        out["cad_parts"] = {"n": int(big.sum()), "missed": int((big & (cov < 0.1)).sum()), "partial": int((big & (cov >= 0.1) & (cov < 0.5)).sum()),
                            "area": int(size[big].sum()), "area_missed": int(size[big & (cov < 0.1)].sum())}
    else:
        out["cad_parts"] = {"n": 0, "missed": 0, "partial": 0, "area": 0, "area_missed": 0}
    ll, nl = ndi.label(L, structure=S8)
    if nl:
        size = np.bincount(ll.ravel(), minlength=nl + 1)[1:]
        near = (C | (d_out <= 3)).ravel().astype(np.float64)
        ins = np.bincount(ll.ravel(), weights=near, minlength=nl + 1)[1:] / np.maximum(size, 1)
        big = size >= MIN_COMP
        out["lab_parts"] = {"n": int(big.sum()), "extra": int((big & (ins < 0.1)).sum()),
                            "area": int(size[big].sum()), "area_extra": int(size[big & (ins < 0.1)].sum())}
    else:
        out["lab_parts"] = {"n": 0, "extra": 0, "area": 0, "area_extra": 0}

    # 어긋난 화소의 클래스 ([0] = 라벨 없음)
    out["cad_only_cls"] = np.bincount((lab[C & ~L].astype(np.int64) + 1), minlength=n_cls + 1).tolist()
    out["lab_only_cls"] = np.bincount((lab[L & ~C].astype(np.int64) + 1), minlength=n_cls + 1).tolist()
    return out


def measure(task):
    build, li = task
    cad, labs, _ = read_layer(build, li)
    d_out = ndi.distance_transform_edt(~cad).astype(np.float32)
    d_in = ndi.distance_transform_edt(cad).astype(np.float32)
    rec = {"build": build, "layer": int(li), "cad_frac": float(cad.mean())}
    for src in SOURCES:
        rec[src] = compare(part_region(labs[src], src), cad, labs[src], d_out, d_in, len(NAMES[src]))
    return rec


# ─────────────────────────────── 사람 GT 의 구멍 ───────────────────────────────

def gt_holes(task):
    name, root, rid = task
    lab = np.load(root / "annotations" / f"{rid}.npy")
    P = np.isin(lab, PART_SIDE["v6"])
    lh, nh, hsize = holes_of(P)
    scale = (max(lab.shape) / REF) ** 2
    rec = {"data": name, "part": int(P.sum()), "px": int(lab.size), "holes": []}
    if nh:
        cls = np.zeros((nh + 1, 11), np.int64)
        np.add.at(cls, (lh.ravel(), lab.ravel().astype(np.int64) + 1), 1)
        for k in range(1, nh + 1):
            if hsize[k - 1] / scale >= 4:                       # 1036² 에서 4 px 에 못 미치는 것은 버린다
                rec["holes"].append([float(hsize[k - 1] / scale)] + cls[k].tolist())
    return rec


def gt_hole_summary():
    tasks = []
    for name, root in GT_ROOTS.items():
        with open(root / "index.csv", encoding="utf-8-sig") as f:
            tasks += [(name, root, r["id"]) for r in csv.DictReader(f)]
    with Pool(16) as pool:
        recs = pool.map(gt_holes, tasks, chunksize=4)
    out = {}
    for name in list(GT_ROOTS) + ["합"]:
        rs = [r for r in recs if name == "합" or r["data"] == name]
        H = np.array([h for r in rs for h in r["holes"]], np.float64).reshape(-1, 12)
        area, cls = H[:, 0], H[:, 1:]
        tot = cls.sum(1)
        powder_frac = cls[:, 1 + POWDER] / np.maximum(tot, 1)
        part_area = sum(r["part"] for r in rs) * 1.0
        scale_part = sum(r["part"] / ((r["px"] ** 0.5 / REF) ** 2) for r in rs)       # 1036² 로 환산한 파트 넓이
        bins = {}
        for lo, hi in ((4, 100), (100, 300), (300, 1000), (1000, 3000), (3000, 1e12)):
            m = (area >= lo) & (area < hi)
            c = cls[m].sum(0)
            bins[f"{lo}-{'inf' if hi > 1e11 else hi}"] = {
                "n": int(m.sum()), "area": float(area[m].sum()), "powder_holes": int((powder_frac[m] >= 0.5).sum()),
                "cls": (c / max(c.sum(), 1)).tolist(),
            }
        c = cls.sum(0)
        out[name] = {"layers": len(rs), "holes": int(len(area)), "hole_area_over_part": float(area.sum() / max(scale_part, 1)),
                     "powder_majority_holes": int((powder_frac >= 0.5).sum()), "cls": (c / max(c.sum(), 1)).tolist(), "bins": bins,
                     "part_px": part_area}
    return out


# ─────────────────────────────── 모으기 ───────────────────────────────

def iou(i, a, b):
    return i / max(a + b - i, 1)


def pooled(recs, src):
    S = lambda *keys: sum(_get(r[src], keys) for r in recs)
    I, A, C = S("inter"), S("aL"), S("aC")
    cI, cA, cC = S("core", "inter"), S("core", "aL"), S("core", "aC")
    per = np.array([iou(r[src]["inter"], r[src]["aL"], r[src]["aC"]) for r in recs])
    dy = np.array([r[src]["shift"]["dy"] for r in recs]); dx = np.array([r[src]["shift"]["dx"] for r in recs])
    gain = np.array([r[src]["shift"]["iou_best"] - r[src]["shift"]["iou_0"] for r in recs])
    grow = {k: float(np.mean([r[src]["grow"][k] for r in recs])) for k in GROW}
    edges = [r[src]["edge"] for r in recs if r[src]["edge"]]
    n_e = sum(e["n"] for e in edges)
    w = lambda key: float(sum(e[key] * e["n"] for e in edges) / max(n_e, 1))
    cp = {k: sum(r[src]["cad_parts"][k] for r in recs) for k in ("n", "missed", "partial", "area", "area_missed")}
    lp = {k: sum(r[src]["lab_parts"][k] for r in recs) for k in ("n", "extra", "area", "area_extra")}
    co = np.sum([r[src]["cad_only_cls"] for r in recs], axis=0); lo = np.sum([r[src]["lab_only_cls"] for r in recs], axis=0)
    quads = {}
    for q in ("위왼", "위오른", "아래왼", "아래오른"):
        v = [(r[src]["quads"][q]["dy"], r[src]["quads"][q]["dx"]) for r in recs if q in r[src]["quads"]]
        if v:
            quads[q] = {"n": len(v), "dy": float(np.median([a for a, _ in v])), "dx": float(np.median([b for _, b in v]))}
    F = {k: S("fill", k) for k in ("aLf", "inter_f", "aCf", "inter_ff", "cad_hole", "cad_hole_powder", "filled_in_cad", "filled_out_cad")}
    rules = {}
    for name in [f"small{t}" for t in HOLE_T] + ["nopowder"]:
        add, add_in = S("rules", name, "add"), S("rules", name, "add_in")
        rules[name] = {"iou": iou(I + add_in, A + add, C), "add_over_cad": add / max(C, 1), "add_in_share": add_in / max(add, 1)}
    return {
        "layers": len(recs), "iou": iou(I, A, C), "cad_to_lab": I / max(C, 1), "lab_to_cad": I / max(A, 1),
        "iou_core": iou(cI, cA, cC), "band_share": S("core", "band_in") / max(C, 1),
        "iou_layer_p10": float(np.percentile(per, 10)), "iou_layer_p50": float(np.median(per)), "iou_layer_p90": float(np.percentile(per, 90)),
        "dy_median": float(np.median(dy)), "dx_median": float(np.median(dx)), "dy_p10_p90": [float(np.percentile(dy, 10)), float(np.percentile(dy, 90))],
        "dx_p10_p90": [float(np.percentile(dx, 10)), float(np.percentile(dx, 90))], "shift_gain_median": float(np.median(gain)), "shift_gain_max": float(gain.max()),
        "quads": quads, "grow": grow, "grow_best": int(max(grow, key=grow.get)),
        "edge": {k: w(k) for k in ("median", "mean", "abs_p50", "abs_p90", "within1", "within2", "within3")},
        "cad_parts": cp, "lab_parts": lp, "cad_only": int(co.sum()), "lab_only": int(lo.sum()),
        "cad_only_cls": co.tolist(), "lab_only_cls": lo.tolist(), "cad_area": int(C), "lab_area": int(A),
        "iou_fill": iou(F["inter_f"], F["aLf"], C), "iou_fill_both": iou(F["inter_ff"], F["aLf"], F["aCf"]),
        "cad_hole_over_cad": F["cad_hole"] / max(C, 1), "cad_hole_powder": F["cad_hole_powder"] / max(F["cad_hole"], 1),
        "filled_over_cad": (F["filled_in_cad"] + F["filled_out_cad"]) / max(C, 1),
        "filled_in_share": F["filled_in_cad"] / max(F["filled_in_cad"] + F["filled_out_cad"], 1), "rules": rules,
    }


def _get(d, keys):
    for k in keys:
        d = d[k]
    return d


def cls_text(counts, names, top=5):
    tot = max(sum(counts), 1e-9)
    lab = ["(라벨 없음)"] + list(names)
    order = np.argsort(counts)[::-1][:top]
    return " · ".join(f"{lab[i]} {100 * counts[i] / tot:.0f}%" for i in order if counts[i] / tot >= 0.01)


def write_summary(recs, summ, gth):
    rows = [(src, b) for src in SOURCES for b in ("전체",) + BUILDS]
    L = ["# CAD 파트 자리와 라벨 맵의 파트 영역은 맞는가 (2026-12-02)", ""]
    L += ["ORNL 5 빌드의 무작위 100 층 (빌드마다 20, v6 의 ORNL 비교가 뽑아 둔 것), 원본 해상도 1842² (1 px ≈ 0.133 mm).",
          "CAD = `slices/part_ids > 0`. 라벨 맵의 파트 영역 = 파트 위에 놓이는 클래스의 합집합 (구멍은 메우지 않는다 — §6 에서 따로 본다).",
          "라벨 맵은 둘 다 모델의 예측이다 (이 빌드에는 사람 GT 가 없다). 사람 GT 에는 CAD 가 없어 직접 견줄 수 없다 — §7 은 CAD 없이 본 것이다.", ""]
    L += ["## 1. 겹침", "", "| 라벨 맵 | 빌드 | IoU | CAD → 라벨 | 라벨 → CAD | 경계 ±2 px 띠를 뺀 IoU | CAD 화소 가운데 경계 2 px 안 | 층별 IoU (하위 10% / 중앙 / 상위 10%) |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for src, b in rows:
        s = summ[src][b]
        L.append(f"| {SRC_LABEL[src]} | {b} | {s['iou']:.3f} | {100 * s['cad_to_lab']:.1f}% | {100 * s['lab_to_cad']:.1f}% | {s['iou_core']:.3f} | {100 * s['band_share']:.0f}% | "
                 f"{s['iou_layer_p10']:.3f} / {s['iou_layer_p50']:.3f} / {s['iou_layer_p90']:.3f} |")
    L += ["", "## 2. 위치 — 라벨을 옮겨 IoU 가 가장 높은 이동 (px. − 는 위 · 왼쪽: 라벨이 CAD 보다 그쪽에 있다)", "",
          "| 라벨 맵 | 빌드 | 세로 (중앙값) | 가로 (중앙값) | 세로 10 – 90% | 가로 10 – 90% | 옮겨서 오른 IoU (중앙값 / 최대) | 사분면별 (세로, 가로) |", "|---|---|---:|---:|---|---|---|---|"]
    for src, b in rows:
        s = summ[src][b]
        q = " · ".join(f"{k} ({v['dy']:+.1f}, {v['dx']:+.1f})" for k, v in s["quads"].items())
        L.append(f"| {SRC_LABEL[src]} | {b} | {s['dy_median']:+.2f} | {s['dx_median']:+.2f} | {s['dy_p10_p90'][0]:+.1f} … {s['dy_p10_p90'][1]:+.1f} | "
                 f"{s['dx_p10_p90'][0]:+.1f} … {s['dx_p10_p90'][1]:+.1f} | {s['shift_gain_median']:+.4f} / {s['shift_gain_max']:+.4f} | {q} |")
    L += ["", "## 3. 굵기 — 라벨의 파트가 CAD 보다 넓은가 좁은가", "",
          "CAD 를 k px 불리거나 (+) 깎아 (−) 라벨과 견준 IoU (층 평균). 가장 높은 k 가 라벨과 CAD 의 굵기 차이다.", "",
          "| 라벨 맵 | 빌드 | " + " | ".join(f"{k:+d}" for k in GROW) + " | 가장 높은 k |", "|---|---|" + "---:|" * (len(GROW) + 1)]
    for src, b in rows:
        s = summ[src][b]
        L.append(f"| {SRC_LABEL[src]} | {b} | " + " | ".join(f"{s['grow'][k]:.3f}" for k in GROW) + f" | {s['grow_best']:+d} |")
    L += ["", "라벨의 바깥 경계가 CAD 경계에서 떨어진 거리 (px. + = CAD 밖 — 라벨이 더 넓다. CAD 경계에서 15 px 안의 것만, 구멍의 경계는 빼고 센다)", "",
          "| 라벨 맵 | 빌드 | 중앙값 | 평균 | 절댓값 중앙 | 절댓값 상위 10% | 1 px 안 | 2 px 안 | 3 px 안 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for src, b in rows:
        e = summ[src][b]["edge"]
        L.append(f"| {SRC_LABEL[src]} | {b} | {e['median']:+.2f} | {e['mean']:+.2f} | {e['abs_p50']:.2f} | {e['abs_p90']:.2f} | {100 * e['within1']:.0f}% | {100 * e['within2']:.0f}% | {100 * e['within3']:.0f}% |")
    L += ["", f"## 4. 파트 단위 ({MIN_COMP} px 이상의 덩어리)", "",
          "| 라벨 맵 | 빌드 | CAD 의 파트 | 라벨에 없는 것 (겹침 10% 미만) | 절반도 안 겹친 것 | 없는 파트의 넓이 비율 | 라벨의 파트 | CAD 에 없는 것 | 그 넓이 비율 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for src, b in rows:
        c, l = summ[src][b]["cad_parts"], summ[src][b]["lab_parts"]
        L.append(f"| {SRC_LABEL[src]} | {b} | {c['n']:,} | {c['missed']:,} ({100 * c['missed'] / max(c['n'], 1):.1f}%) | {c['partial']:,} ({100 * c['partial'] / max(c['n'], 1):.1f}%) | "
                 f"{100 * c['area_missed'] / max(c['area'], 1):.2f}% | {l['n']:,} | {l['extra']:,} ({100 * l['extra'] / max(l['n'], 1):.1f}%) | {100 * l['area_extra'] / max(l['area'], 1):.2f}% |")
    L += ["", "## 5. 어긋난 화소는 무엇인가", "",
          "| 라벨 맵 | 빌드 | CAD 에만 있는 화소 (CAD 넓이의 %) | 라벨은 그 자리를 무엇이라 했나 | 라벨에만 있는 화소 (라벨 파트 넓이의 %) | 그 화소의 클래스 |", "|---|---|---:|---|---:|---|"]
    for src, b in rows:
        s = summ[src][b]
        L.append(f"| {SRC_LABEL[src]} | {b} | {100 * s['cad_only'] / max(s['cad_area'], 1):.1f}% | {cls_text(s['cad_only_cls'], NAMES[src])} | "
                 f"{100 * s['lab_only'] / max(s['lab_area'], 1):.1f}% | {cls_text(s['lab_only_cls'], NAMES[src])} |")
    L += ["", "## 6. 구멍 — 라벨의 파트 영역에 난 구멍을 메워야 하나", "",
          "CAD 자체에 구멍이 있다 (속이 빈 단면). 라벨의 구멍을 다 메우면 그 자리까지 파트가 된다.", "",
          "| 라벨 맵 | 빌드 | CAD 의 구멍 (CAD 넓이의 %) | 그 가운데 라벨이 분말이라 한 것 | 메우지 않은 IoU | **다 메운 IoU** | CAD 의 구멍도 메운 IoU | 메운 화소 (CAD 넓이의 %) | 그 가운데 CAD 안 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for src, b in rows:
        s = summ[src][b]
        L.append(f"| {SRC_LABEL[src]} | {b} | {100 * s['cad_hole_over_cad']:.0f}% | {100 * s['cad_hole_powder']:.0f}% | {s['iou']:.3f} | **{s['iou_fill']:.3f}** | {s['iou_fill_both']:.3f} | "
                 f"{100 * s['filled_over_cad']:.0f}% | {100 * s['filled_in_share']:.0f}% |")
    names = [f"small{t}" for t in HOLE_T] + ["nopowder"]
    head = [f"{t} px 이하만" for t in HOLE_T] + ["분말이 없는 구멍만"]
    L += ["", "구멍을 가려서 메우는 규칙 (전체 100 층. 넓이 문턱은 1036² 기준 px). 칸 = IoU (메운 화소 가운데 CAD 안인 비율)", "",
          "| 라벨 맵 | 메우지 않음 | " + " | ".join(head) + " | 다 메움 |", "|---|---:|" + "---:|" * (len(names) + 1)]
    for src in SOURCES:
        s = summ[src]["전체"]
        L.append(f"| {SRC_LABEL[src]} | {s['iou']:.3f} | " + " | ".join(f"{s['rules'][n]['iou']:.3f} ({100 * s['rules'][n]['add_in_share']:.0f}%)" for n in names)
                 + f" | {s['iou_fill']:.3f} ({100 * s['filled_in_share']:.0f}%) |")
    L += ["", "## 7. 사람 GT 의 파트 영역 (Printed ∪ SE ∪ OM) 에 난 구멍은 무엇인가 (CAD 없이, 324 레이어, 넓이는 1036² 로 환산)", "",
          "| 데이터 | 레이어 | 구멍 (4 px 이상) | 구멍의 넓이 (파트 넓이의 %) | 분말이 절반 넘는 구멍 | 구멍 화소의 클래스 |", "|---|---:|---:|---:|---:|---|"]
    for name, g in gth.items():
        L.append(f"| {name} | {g['layers']} | {g['holes']:,} | {100 * g['hole_area_over_part']:.1f}% | {g['powder_majority_holes']:,} ({100 * g['powder_majority_holes'] / max(g['holes'], 1):.0f}%) | {cls_text(g['cls'], NEW10, top=6)} |")
    L += ["", "넓이별 (두 데이터의 합)", "", "| 구멍의 넓이 (px) | 구멍 | 넓이의 합 (px) | 분말이 절반 넘는 구멍 | 구멍 화소의 클래스 |", "|---|---:|---:|---:|---|"]
    for k, v in gth["합"]["bins"].items():
        L.append(f"| {k.replace('-inf', ' 이상').replace('-', ' – ')} | {v['n']:,} | {v['area']:,.0f} | {v['powder_holes']:,} ({100 * v['powder_holes'] / max(v['n'], 1):.0f}%) | {cls_text(v['cls'], NEW10, top=6)} |")
    L += ["", "레이어별 값은 `layers.json`, 그림은 `sheets/` 에 있다.", ""]
    (HERE / "summary.md").write_text("\n".join(L), encoding="utf-8")
    (HERE / "summary.json").write_text(json.dumps({"ornl": summ, "gt_holes": gth}, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "layers.json").write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")


# ─────────────────────────────── 그림 ───────────────────────────────

FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
COL = {"both": (205, 205, 205), "cad": (60, 130, 255), "lab": (255, 140, 0), "none": (22, 22, 22)}
T = 560            # 타일 한 변 (px)
ZW = 280           # 확대 창 (원본 px) → 2 배로 그린다


def font(size):
    try:
        return ImageFont.truetype(FONT, size, index=1)
    except Exception:
        return ImageFont.load_default()


def stretch(img):
    lo, hi = np.percentile(img, (1, 99.5))
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


def diff_rgb(L, C):
    out = np.empty(L.shape + (3,), np.uint8)
    out[:] = COL["none"]
    out[L & C] = COL["both"]; out[C & ~L] = COL["cad"]; out[L & ~C] = COL["lab"]
    return out


def outline(mask):
    return mask & ~ndi.binary_erosion(mask)


def tile(arr, title, size=T, resample=Image.BILINEAR):
    im = Image.fromarray(arr).convert("RGB").resize((size, size), resample)
    canvas = Image.new("RGB", (size, size + 34), (255, 255, 255))
    canvas.paste(im, (0, 34))
    ImageDraw.Draw(canvas).text((6, 5), title, fill=(0, 0, 0), font=font(19))
    return canvas


def sheet(task):
    build, li, tag, note = task
    cad, labs, img = read_layer(build, li, photo=True)
    P = {s: part_region(labs[s], s) for s in SOURCES}
    Pf = ndi.binary_fill_holes(P["v6"])
    show = stretch(img)
    # 확대 창: CAD 경계가 가장 많은 자리
    dens = ndi.uniform_filter(outline(cad).astype(np.float32), ZW, mode="constant")
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    y0 = int(np.clip(cy - ZW // 2, 0, cad.shape[0] - ZW)); x0 = int(np.clip(cx - ZW // 2, 0, cad.shape[1] - ZW))
    win = (slice(y0, y0 + ZW), slice(x0, x0 + ZW))

    def boxed(rgb):                              # 판 전체 그림에 확대 창을 노란 네모로
        rgb = rgb.copy()
        for t in range(4):
            rgb[y0 - t if y0 - t >= 0 else 0, x0:x0 + ZW] = (255, 235, 0); rgb[min(y0 + ZW + t, rgb.shape[0] - 1), x0:x0 + ZW] = (255, 235, 0)
            rgb[y0:y0 + ZW, x0 - t if x0 - t >= 0 else 0] = (255, 235, 0); rgb[y0:y0 + ZW, min(x0 + ZW + t, rgb.shape[1] - 1)] = (255, 235, 0)
        return rgb

    def up(a, k=2):
        return np.repeat(np.repeat(a, k, axis=0), k, axis=1)

    photo_rgb = np.stack([show] * 3, -1)
    z_photo = up(photo_rgb[win])
    z_cad = z_photo.copy(); z_cad[outline(up(cad[win]))] = (0, 230, 255)
    z_both = z_photo.copy(); z_both[outline(up(P["v6"][win]))] = (255, 60, 220); z_both[outline(up(cad[win]))] = (0, 230, 255)
    row1 = [tile(boxed(photo_rgb), "사진 (용융 직후) — 노란 네모 = 아래의 확대 창"),
            tile(boxed(diff_rgb(P["dscnn"], cad)), "DSCNN 라벨의 파트 vs CAD", resample=Image.NEAREST),
            tile(boxed(diff_rgb(P["v6"], cad)), "v6 라벨의 파트 vs CAD", resample=Image.NEAREST),
            tile(boxed(diff_rgb(Pf, cad)), "v6 라벨의 구멍을 다 메웠을 때 vs CAD", resample=Image.NEAREST)]
    row2 = [tile(z_cad, "확대: 사진 + CAD 윤곽 (하늘색)", resample=Image.NEAREST),
            tile(z_both, "확대: + v6 라벨의 파트 윤곽 (분홍)", resample=Image.NEAREST),
            tile(up(diff_rgb(P["dscnn"][win], cad[win])), "확대: DSCNN 라벨의 파트 vs CAD", resample=Image.NEAREST),
            tile(up(diff_rgb(P["v6"][win], cad[win])), "확대: v6 라벨의 파트 vs CAD", resample=Image.NEAREST)]
    W, Hh = 4 * T + 5 * 8, 2 * (T + 34) + 3 * 8 + 64
    out = Image.new("RGB", (W, Hh), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((8, 6), f"{build} · {li} 층 — {note}", fill=(0, 0, 0), font=font(22))
    d.text((8, 34), "회색 = 둘 다 파트   파랑 = CAD 에만   주황 = 라벨에만   (확대 창은 원본 280 px 을 2 배로)", fill=(60, 60, 60), font=font(18))
    for r, row in enumerate((row1, row2)):
        for c, t in enumerate(row):
            out.paste(t, (8 + c * (T + 8), 64 + 8 + r * (T + 34 + 8)))
    (HERE / "sheets").mkdir(exist_ok=True)
    out.save(HERE / "sheets" / f"{tag}_{build}_{li:04d}.png")
    return f"{tag}_{build}_{li:04d}.png"


def pick_sheets(recs):
    tasks = []
    for b in BUILDS:
        rs = sorted([r for r in recs if r["build"] == b], key=lambda r: iou(r["v6"]["inter"], r["v6"]["aL"], r["v6"]["aC"]))
        m = rs[len(rs) // 2]
        tasks.append((b, m["layer"], "median", f"이 빌드에서 v6 IoU 가 가운데인 층 (IoU {iou(m['v6']['inter'], m['v6']['aL'], m['v6']['aC']):.3f})"))
    worst = max(recs, key=lambda r: r["v6"]["fill"]["filled_out_cad"])
    tasks.append((worst["build"], worst["layer"], "holes", "구멍을 메우면 CAD 밖이 가장 많이 채워지는 층"))
    return tasks


def main():
    layers = json.loads((PRED_DIR / "layers.json").read_text(encoding="utf-8"))["builds"]
    tasks = [(b, int(li)) for b in BUILDS for li in layers[b]["layers"]]
    with Pool(16) as pool:
        recs = pool.map(measure, tasks, chunksize=1)
    summ = {src: {"전체": pooled(recs, src), **{b: pooled([r for r in recs if r["build"] == b], src) for b in BUILDS}} for src in SOURCES}
    gth = gt_hole_summary()
    write_summary(recs, summ, gth)
    with Pool(6) as pool:
        made = pool.map(sheet, pick_sheets(recs))
    print((HERE / "summary.md").read_text(encoding="utf-8"))
    print("sheets:", made)


if __name__ == "__main__":
    main()
