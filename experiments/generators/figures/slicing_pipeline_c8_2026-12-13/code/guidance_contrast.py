"""사진의 guidance 1 과 2 에서 결함이 바탕과 얼마나 달라 보이는가 — GUIDANCE.md 의 표에 넣은 수치 (2026-12-13).

`generated.npz` (이 폴더의 파이프라인이 저장한 라벨 맵 · 사진) 만 읽는다. 모델을 돌리지 않는다 (CPU, 몇 초).
결함마다: 결함 화소의 밝기 중앙값 − 그 결함을 둘러싼 띠 (결함에서 4 – 16 화소 떨어진 바탕 화소) 의 밝기 중앙값.
바탕 = 분말 위의 결함 (IS · PS · RS · SP · DB) 은 분말, 부품 위의 결함 (SE · OM) 은 부품. RS 는 부품 밖의 화소만 본다.

    python DefSeg_AM/experiments/generators/figures/slicing_pipeline_c8_2026-12-13/code/guidance_contrast.py
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

OUT = Path(__file__).resolve().parent.parent          # 스크립트는 code/ 안 — 결과는 그 위의 그림 폴더
NAMES = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
ON_PART = {"SE", "OM"}
MIN_PX, NEAR, FAR = 300, 4, 16

z = np.load(OUT / "generated.npz")
labels, parts, layers = z["labels"], z["parts"], z["layers"]
rows = []
for r, layer in enumerate(layers):
    lab = labels[r]
    for cid in range(2, 10):
        name = NAMES[cid]
        m = lab == cid
        if name == "RS":
            m &= ~parts[r]
        if m.sum() < MIN_PX:
            continue
        base = (lab == 1) if name in ON_PART else (lab == 0)
        ring = ndi.binary_dilation(m, iterations=FAR) & ~ndi.binary_dilation(m, iterations=NEAR) & base
        if ring.sum() < MIN_PX:
            continue
        rec = {"layer": int(layer), "class": name, "px": int(m.sum())}
        for g in ("g1", "g2"):
            ph = z[f"photos_{g}"][r].astype(np.float32)
            rec[g] = {f"v{v}": round(float(np.median(ph[v][m]) - np.median(ph[v][ring])), 1) for v in (0, 1)}
        rows.append(rec)

summary = {}
for name in NAMES[2:]:
    rs = [x for x in rows if x["class"] == name]
    if not rs:
        continue
    summary[name] = {"layers": [x["layer"] for x in rs],
                     **{f"{g}_{v}": [x[g][v] for x in rs] for g in ("g1", "g2") for v in ("v0", "v1")}}
(OUT / "guidance_contrast.json").write_text(json.dumps({"measure": "결함 화소의 중앙값 − 둘레 띠 (4–16 px, 바탕 화소) 의 중앙값. v0 = 용융 직후 · v1 = 도포 직후",
                                                        "min_px": MIN_PX, "rows": rows, "by_class": summary}, ensure_ascii=False, indent=1))
print(f"{'결함':4s} {'층':>4s} {'화소':>7s} | g1: v0     v1 | g2: v0     v1")
for x in rows:
    print(f"{x['class']:4s} {x['layer']:4d} {x['px']:7d} | {x['g1']['v0']:+7.1f} {x['g1']['v1']:+6.1f} | {x['g2']['v0']:+7.1f} {x['g2']['v1']:+6.1f}")
