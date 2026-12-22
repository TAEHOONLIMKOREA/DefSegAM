"""8 클래스 결함 맵 모델을 위한 측정 (사람 GT 324 장, 원본 해상도 → 1036² 로 환산한 화소).

1) 클래스별: 있는 레이어 · 화소 비율 · 조각 크기
2) 512² 로 줄일 때 문턱별 넓이 · 포함률
3) 부품과의 관계: 기존 규칙의 부품 자리 (Printed ∪ SE ∪ OM + 분말 없는 구멍) 에 대해, 결함 화소가 구멍 메우기 · 위아래 / 좌우 틈 규칙에 걸리는 비율
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from DefSeg_AM.gen_labelmap import config_labelmap as cfg
from DefSeg_AM.gen_labelmap.data.label_pool import read_index

ABBR = cfg.CLASS_ABBRS
DEF = list(range(2, 10))
CC8 = np.ones((3, 3), bool)
THR = (0.25, 0.35, 0.5)
K = 12


def gap_near(part, k, axis):
    """axis 방향으로 양쪽 k 화소 안에 부품이 있는 화소."""
    n = part.shape[axis]
    idx = np.arange(n, dtype=np.int32)
    idx = idx[:, None] if axis == 0 else idx[None, :]
    pos = np.broadcast_to(idx, part.shape)
    a = np.maximum.accumulate(np.where(part, pos, -10 ** 6), axis=axis)
    b = np.flip(np.minimum.accumulate(np.flip(np.where(part, pos, 10 ** 6), axis=axis), axis=axis), axis=axis)
    return ((pos - a) <= k) & ((b - pos) <= k)


def one(task):
    name, root, row = task
    lab = np.load(Path(root) / "annotations" / f"{row['id']}.npy")
    scale = (max(lab.shape) / 1036.0) ** 2
    valid = lab != -1
    out = {"data": name, "id": row["id"], "valid": float(valid.mean()), "cls": {}}
    if valid.mean() < 0.5:
        return out
    base = np.isin(lab, (1, 6, 8))
    hole = ndi.binary_fill_holes(base) & ~base
    filled = base.copy()
    if hole.any():
        lh, nh = ndi.label(hole, structure=CC8)
        size = np.bincount(lh.ravel(), minlength=nh + 1)
        powder = np.bincount(lh.ravel(), weights=(lab == 0).ravel().astype(np.float64), minlength=nh + 1)
        fill = powder / np.maximum(size, 1) < 0.05
        fill[0] = False
        filled = base | fill[lh]
    k = K * max(lab.shape) / 1036.0
    gv = gap_near(filled, k, 0)
    gh = gap_near(filled, k, 1)
    near3 = ndi.binary_dilation(filled, iterations=max(int(round(3 * max(lab.shape) / 1036.0)), 1))
    for c in DEF:
        m = lab == c
        n = int(m.sum())
        if n == 0:
            continue
        lc, nc = ndi.label(m, structure=CC8)
        sizes = np.bincount(lc.ravel(), minlength=nc + 1)[1:] / scale
        f = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((512, 512), Image.BOX), dtype=np.float32) / 255.0
        cell_area = (lab.shape[0] / 512.0) * (lab.shape[1] / 512.0)
        red = {}
        for t in THR:
            g = f >= t
            up = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((lab.shape[1], lab.shape[0]), Image.NEAREST)).astype(bool)
            red[str(t)] = [float(g.sum() * cell_area / n), float((m & up).sum() / n)]
        out["cls"][ABBR[c]] = {
            "px": n / scale, "share": n / max(int(valid.sum()), 1), "n_obj": int((sizes >= 30).sum()), "sizes": sizes.tolist() if nc < 20000 else [],
            "small_area": float(sizes[sizes < 30].sum() / max(sizes.sum(), 1e-9)),
            "red": red,
            "in_hole_fill": float((m & filled).sum() / n),
            "gap_v": float((m & ~filled & gv).sum() / n), "gap_h": float((m & ~filled & gh).sum() / n),
            "gap_any": float((m & ~filled & (gv | gh)).sum() / n), "gap_both": float((m & ~filled & gv & gh).sum() / n),
            "near3": float((m & near3).sum() / n),
        }
    return out


def main():
    tasks = [(name, str(cfg.GT_ROOTS[name]), row) for name in cfg.GT_ROOTS for row in read_index(name)]
    with ProcessPoolExecutor(max_workers=24) as ex:
        res = list(ex.map(one, tasks, chunksize=2))
    Path(sys.argv[1]).write_text(json.dumps(res))
    res = [r for r in res if r["valid"] >= 0.5]
    print(f"layers {len(res)}")
    print("class | layers(>=30px) legacy/hbnu | share of valid px (all layers) | median px in layers that have it | objects>=30 | obj size p10/p50/p90 | area in <30px pieces")
    for c in DEF:
        a = ABBR[c]
        have = [r for r in res if a in r["cls"] and r["cls"][a]["px"] >= 30]
        nl = sum(1 for r in have if r["data"] == "legacy")
        nh = sum(1 for r in have if r["data"] == "hbnu")
        share = np.mean([r["cls"].get(a, {"share": 0})["share"] for r in res])
        med = np.median([r["cls"][a]["px"] for r in have]) if have else 0
        sizes = np.concatenate([np.asarray(r["cls"][a]["sizes"]) for r in have]) if have else np.zeros(0)
        big = sizes[sizes >= 30]
        tot = sizes.sum()
        small = sizes[sizes < 30].sum() / max(tot, 1e-9)
        pct = np.percentile(big, [10, 50, 90]) if len(big) else [0, 0, 0]
        print(f"{a:3s} | {len(have):3d} ({nl:3d}/{nh:3d}) | {share * 100:6.3f}% | {med:9.0f} | {len(big):6d} | {pct[0]:6.0f}/{pct[1]:6.0f}/{pct[2]:7.0f} | {small * 100:5.1f}%")
    print("\nreduce to 512 (layer median: area ratio / containment)")
    for c in DEF:
        a = ABBR[c]
        have = [r for r in res if a in r["cls"] and r["cls"][a]["px"] >= 30]
        if not have:
            continue
        s = f"{a:3s} |"
        for t in THR:
            ar = np.median([r["cls"][a]["red"][str(t)][0] for r in have])
            co = np.median([r["cls"][a]["red"][str(t)][1] for r in have])
            # 화소 가중 (전체 합)
            tot = sum(r["cls"][a]["px"] for r in have)
            arw = sum(r["cls"][a]["red"][str(t)][0] * r["cls"][a]["px"] for r in have) / tot
            cow = sum(r["cls"][a]["red"][str(t)][1] * r["cls"][a]["px"] for r in have) / tot
            s += f"  thr {t}: {ar:.2f}/{co:.2f} (px-weighted {arw:.2f}/{cow:.2f})"
        print(s)
    print("\nrelation to part (pixel-weighted share of the class's pixels) : inside filled part | gap vertical | gap horizontal | either | both | within 3px of part")
    for c in DEF:
        a = ABBR[c]
        for d in ("legacy", "hbnu", "all"):
            have = [r for r in res if a in r["cls"] and (d == "all" or r["data"] == d)]
            tot = sum(r["cls"][a]["px"] for r in have)
            if tot == 0:
                continue
            w = lambda key: sum(r["cls"][a][key] * r["cls"][a]["px"] for r in have) / tot
            print(f"{a:3s} {d:6s} | {w('in_hole_fill'):.3f} | {w('gap_v'):.3f} | {w('gap_h'):.3f} | {w('gap_any'):.3f} | {w('gap_both'):.3f} | {w('near3'):.3f}")


if __name__ == "__main__":
    main()
