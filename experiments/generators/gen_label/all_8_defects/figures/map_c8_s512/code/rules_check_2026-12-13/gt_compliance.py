"""결함 생성 규칙 (`gen_label/rules`) 을 사람 GT 의 맵에 걸어 본다 — 진짜 맵이 규칙에 걸리면 규칙이 틀린 것이다 (짧은 점검 — 저장소 코드가 아니다).

잰 것:
  A. 자리 (T1) — 결함마다 자리 밖의 칸의 비율
  B. 다듬기 (T1 · T3 · T2) 를 진짜 맵에 걸었을 때 바뀌는 칸 — 줄을 잇는 간격 (LINE_JOIN_GAP) 0 · 24 · 48 · 96 마다
  C. 같은 쪽 (D1) — "같은 쪽" 인 레이어에 그 레이어의 쪽으로 `face_side` 를 걸면 얼마나 바뀌는가 · SE 와 OM 의 쪽이 같은가

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>      (CPU, 1 – 2분)
"""
import json
from pathlib import Path

import numpy as np
import torch

from DefSeg_AM.experiments.generators.gen_label.all_8_defects import config_labelmap_c8 as cfg
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.label_pool import LabelPool
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.maps import make_coords, to_targets
from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules
from DefSeg_AM.experiments.generators.gen_label.rules import defect_rules as R

OUT = Path(__file__).resolve().parent
AB = tuple(cfg.GEN_ABBRS)
dev = torch.device("cpu")
pool = LabelPool(holdout="f0", sources=list(cfg.DATA_NAMES), dscnn_classes=None)
coords = make_coords(cfg.MAP_SIZE, dev)


def targets(frac):
    cls, part = [], []
    for i in range(0, len(frac), 16):
        t = to_targets(torch.from_numpy(frac[i:i + 16]).float() / 255.0, coords)
        cls.append(t["cls"].numpy()); part.append(t["part"].numpy())
    return np.concatenate(cls), np.concatenate(part)


is_gt = np.array([l["data"] != "dscnn" for l in pool.layers])
tr_cls, tr_part = targets(pool.frac)
hd_cls, hd_part = targets(pool.held_frac)
gt_cls = np.concatenate([tr_cls[is_gt], hd_cls]); gt_part = np.concatenate([tr_part[is_gt], hd_part])
meta = [l for l, g in zip(pool.layers, is_gt) if g] + list(pool.held_layers)
N = len(gt_cls)
res = {"layers": N, "rules": {"REGION_MARGIN": R.REGION_MARGIN, "LINE_MIN_LEN": R.LINE_MIN_LEN, "LINE_MIN_ASPECT": R.LINE_MIN_ASPECT}}
print(f"사람 GT {N} 장 (512²)")

# ── A. 자리 ──
tot = {a: 0 for a in AB}; off = {a: 0 for a in AB}; notline = {a: 0 for a in AB}
for i in range(N):
    for a, r in rules.check(gt_cls[i], gt_part[i], AB).items():
        tot[a] += r["cells"]; off[a] += r["off_region"]; notline[a] += r.get("not_line_cells", 0)
res["A_off_region"] = {a: {"cells": tot[a], "off_region_share": off[a] / max(tot[a], 1), "region": R.RULES[a].region} for a in AB}
res["A_not_line"] = {a: notline[a] / max(tot[a], 1) for a in ("RS", "RH")}
print("A. 자리 밖의 칸: " + " · ".join(f"{a} {off[a] / max(tot[a], 1):.4f}" for a in AB))
print("   줄답지 않은 조각의 칸: " + " · ".join(f"{a} {notline[a] / max(tot[a], 1):.4f}" for a in ("RS", "RH")))

# ── B. 다듬기를 진짜 맵에 ──
res["B_refine_gt"] = {}
GAP = R.LINE_JOIN_GAP
for gap in (0, GAP):
    R.LINE_JOIN_GAP = gap or GAP
    er = {a: 0 for a in AB}; ad = {a: 0 for a in AB}
    for i in range(N):
        out = rules.refine(gt_cls[i], gt_part[i], AB, join_lines=("RS",) if gap else ())
        for k, a in enumerate(AB, start=1):
            er[a] += int(((gt_cls[i] == k) & (out != k)).sum()); ad[a] += int(((gt_cls[i] != k) & (out == k)).sum())
    res["B_refine_gt"][f"gap{gap}"] = {a: {"erased": er[a] / max(tot[a], 1), "added": ad[a] / max(tot[a], 1)} for a in AB}
    print(f"B. 잇는 간격 {gap:>2}: 지워진 칸 " + " · ".join(f"{a} {er[a] / max(tot[a], 1):.4f}" for a in AB) + "   |  더해진 칸 RS " + f"{ad['RS'] / max(tot['RS'], 1):.4f}")

# ── C. 같은 쪽 ──
R.LINE_JOIN_GAP = GAP
res["C_side"] = {}
for a in ("SE", "OM"):
    k = AB.index(a) + 1
    rows, moved, cells, before, after = [], 0, 0, [], []
    for i in range(N):
        m = gt_cls[i] == k
        sa = rules.side_agreement(m, gt_part[i])
        if sa is None:
            continue
        rows.append(sa)
        if sa["agree"] <= R.SIDE_AGREE_MIN:
            continue
        out = rules.face_side(gt_cls[i], gt_part[i], AB, sa["deg"])
        moved += int((m & (out != k)).sum()); cells += int(m.sum())
        sb = rules.side_agreement(out == k, gt_part[i])
        before.append(sa["agree"]); after.append(sb["agree"] if sb else np.nan)
    res["C_side"][a] = {"layers_multi": len(rows), "layers_same_side": len(before), "agree_median_all": float(np.median([r["agree"] for r in rows])),
                        "face_side_moved_share": moved / max(cells, 1), "agree_before_median": float(np.median(before)), "agree_after_median": float(np.nanmedian(after))}
    print(f"C. {a}: 여러 부품에 치우쳐 놓인 레이어 {len(rows)} (일치도 중앙값 {np.median([r['agree'] for r in rows]):.2f}) · 같은 쪽 {len(before)} — "
          f"자기 쪽으로 face_side 를 걸면 옮겨지는 칸 {moved / max(cells, 1):.3f} · 일치도 {np.median(before):.2f} → {np.nanmedian(after):.2f}")

# SE 의 쪽으로 OM 을 재면 — 둘이 같은 쪽인가
both = []
for i in range(N):
    se = rules.side_agreement(gt_cls[i] == AB.index("SE") + 1, gt_part[i]); om = rules.side_agreement(gt_cls[i] == AB.index("OM") + 1, gt_part[i])
    if se and om and se["agree"] > R.SIDE_AGREE_MIN and om["agree"] > R.SIDE_AGREE_MIN:
        d = abs((se["deg"] - om["deg"] + 180) % 360 - 180)
        both.append({"key": meta[i]["key"], "se": se["deg"], "om": om["deg"], "diff": d})
res["C_side"]["SE_vs_OM"] = {"layers": len(both), "diff_median": float(np.median([b["diff"] for b in both])) if both else None,
                             "share_within_60deg": float(np.mean([b["diff"] <= 60 for b in both])) if both else None, "rows": both}
print(f"   SE 와 OM 이 둘 다 같은 쪽인 레이어 {len(both)} 장 — 두 방향의 차 중앙값 {res['C_side']['SE_vs_OM']['diff_median']}° · 60° 안 {res['C_side']['SE_vs_OM']['share_within_60deg']}")

(OUT / "gt_compliance.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("저장:", OUT / "gt_compliance.json")
