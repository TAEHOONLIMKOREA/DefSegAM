"""RS 줄의 규칙 (T2) 의 값 둘 — 잇는 간격 LINE_JOIN_GAP · 줄로 치는 가장 짧은 길이 LINE_MIN_LEN — 을 훑는다 (짧은 점검 — 저장소 코드가 아니다).

값마다: 만든 맵 (규칙 없이 그린 guidance 4 의 195 장 — placement_check 의 것) 의 RS 가 진짜에 얼마나 가까워지는가 · 진짜 맵 (사람 GT 319 장) 을 얼마나 건드리는가.

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>      (CPU, 3 – 4분)
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from DefSeg_AM.experiments.generators.gen_label.all_8_defects import config_labelmap_c8 as cfg
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.label_pool import LabelPool
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.maps import make_coords, to_targets
from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules
from DefSeg_AM.experiments.generators.gen_label.rules import defect_rules as R

OUT = Path(__file__).resolve().parent
AB = tuple(cfg.GEN_ABBRS)
RS = AB.index("RS") + 1
K = cfg.MIN_SWITCH_CELLS
S8 = np.ones((3, 3), bool)

prev = np.load(OUT.parent / "placement_check_2026-12-13" / "maps_held65.npz")
real, part = prev["real"], prev["part"].astype(bool)
made = np.concatenate([prev[k] for k in ("g4_s1234", "g4_s2345", "g4_s3456")]); mpart = np.concatenate([part] * 3); mreal = np.concatenate([real] * 3)
on = (mreal == RS).reshape(len(mreal), -1).sum(1) >= K

pool = LabelPool(holdout="f0", sources=list(cfg.DATA_NAMES), dscnn_classes=None)
coords = make_coords(cfg.MAP_SIZE, torch.device("cpu"))


def targets(frac):
    cls, prt = [], []
    for i in range(0, len(frac), 16):
        t = to_targets(torch.from_numpy(frac[i:i + 16]).float() / 255.0, coords)
        cls.append(t["cls"].numpy()); prt.append(t["part"].numpy())
    return np.concatenate(cls), np.concatenate(prt)


is_gt = np.array([l["data"] != "dscnn" for l in pool.layers])
a, b = targets(pool.frac); c, d = targets(pool.held_frac)
gt_cls = np.concatenate([a[is_gt], c]); gt_part = np.concatenate([b[is_gt], d])
gt_has = np.nonzero((gt_cls == RS).reshape(len(gt_cls), -1).sum(1) >= K)[0]


def long_lines(m):
    return int(ndi.label(ndi.maximum_filter(m.astype(np.uint8), size=(5, 1)).sum(1) >= 256)[1])


def rs_stats(maps, sel):
    pcs, ln, ll = [], [], []
    for i in sel:
        m = maps[i] == RS
        ll.append(long_lines(m))
        if m.sum() < K:
            continue
        lab, n = ndi.label(m, S8)
        sz = np.bincount(lab.ravel())[1:]
        w = np.array([s[1].stop - s[1].start for s in ndi.find_objects(lab)])
        o = np.argsort(w)
        pcs.append(n); ln.append(w[o][np.searchsorted(np.cumsum(sz[o]) / sz.sum(), 0.5)])
    return {"pieces_median": float(np.median(pcs)), "len_median": float(np.median(ln)), "long_lines_mean": float(np.mean(ll))}


def run(maps, parts, sel):
    return np.stack([rules.refine(maps[i], parts[i], ("RS",) if False else AB, join_lines=("RS",)) if i in sel else maps[i] for i in range(len(maps))])


res = {"real_held": rs_stats(real, np.nonzero((real == RS).reshape(len(real), -1).sum(1) >= K)[0]), "real_all_gt": rs_stats(gt_cls, gt_has),
       "made_no_rules": {**rs_stats(made, np.nonzero(on)[0]), "amount_ratio": float((made[on] == RS).sum() / (mreal[on] == RS).sum())}, "sweep": []}
print("진짜 (뺀 65):", res["real_held"], "\n진짜 (GT 전부):", res["real_all_gt"], "\n만든 맵 (규칙 없음):", res["made_no_rules"], flush=True)
sel_m, sel_g = set(np.nonzero(on)[0].tolist()), set(gt_has.tolist())
gt_cells = int((gt_cls[gt_has] == RS).sum())
for gap in (24, 48, 96, 160):
    for min_len in (16, 32, 48, 64):
        R.LINE_JOIN_GAP, R.LINE_MIN_LEN = gap, min_len
        m2 = run(made, mpart, sel_m); g2 = run(gt_cls, gt_part, sel_g)
        rec = {"gap": gap, "min_len": min_len, **rs_stats(m2, np.nonzero(on)[0]), "amount_ratio": float((m2[on] == RS).sum() / (mreal[on] == RS).sum()),
               "gt_erased": float(((gt_cls == RS) & (g2 != RS)).sum() / gt_cells), "gt_added": float(((gt_cls != RS) & (g2 == RS)).sum() / gt_cells),
               "gt_after": rs_stats(g2, gt_has)}
        res["sweep"].append(rec)
        print(f"간격 {gap:>3} · 최소 길이 {min_len:>2}:  만든 맵 — 양 {rec['amount_ratio']:.2f} · 조각 {rec['pieces_median']:.0f} · 길이 {rec['len_median']:.0f} · 긴 줄 {rec['long_lines_mean']:.1f}"
              f"   |  진짜 맵 — 지워짐 {rec['gt_erased']:.4f} · 더해짐 {rec['gt_added']:.4f} · 조각 {rec['gt_after']['pieces_median']:.0f} · 길이 {rec['gt_after']['len_median']:.0f}", flush=True)
(OUT / "line_sweep.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
