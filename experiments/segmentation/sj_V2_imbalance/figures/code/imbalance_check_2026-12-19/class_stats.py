"""사람 GT 두 데이터셋의 클래스별 화소 · 레이어 · 객체 통계 (원본 해상도). 읽기만 한다."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

ROOTS = {"legacy": Path("/home/taehoon/DefSeg_AM/Data/ORNL/DSCNN_Dataset_pbf-2026.11"),
         "hbnu": Path("/home/taehoon/DefSeg_AM/Data/HBNU/HBNU_Dataset_pbf-2026.11")}
AB = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
out = {}
for name, root in ROOTS.items():
    rows = list(csv.DictReader(open(root / "index.csv", encoding="utf-8-sig")))
    px = np.zeros(10, np.int64); layers = np.zeros(10, np.int64); unl = 0; tot = 0
    per_layer = {c: [] for c in range(10)}
    comp_sizes = {c: [] for c in range(2, 10)}
    groups = {}
    by_group_px = {}
    for r in rows:
        a = np.load(root / "annotations" / f"{r['id']}.npy")
        tot += a.size; unl += int((a < 0).sum())
        cnt = np.bincount(a[a >= 0].ravel(), minlength=10)[:10]
        px += cnt; layers += cnt > 0
        g = r["process_code"]; groups.setdefault(g, np.zeros(10, np.int64)); groups[g] += cnt > 0
        by_group_px.setdefault(g, np.zeros(10, np.int64)); by_group_px[g] += cnt
        for c in range(10):
            if cnt[c] > 0:
                per_layer[c].append(int(cnt[c]) / a.size)
        for c in range(2, 10):
            if cnt[c] > 0:
                lab, n = ndi.label(a == c)
                if n:
                    comp_sizes[c] += np.bincount(lab.ravel())[1:].tolist()
    lab_px = px.sum()
    d = {"n_layers": len(rows), "n_groups": len(groups), "unlabeled_frac": unl / tot,
         "share_of_labeled": (px / lab_px).tolist(), "px": px.tolist(), "layers": layers.tolist(),
         "groups_with_class": [int(sum(1 for g in groups.values() if g[c] > 0)) for c in range(10)],
         "median_layer_share_when_present": [float(np.median(per_layer[c])) if per_layer[c] else None for c in range(10)],
         "n_components": [None, None] + [len(comp_sizes[c]) for c in range(2, 10)],
         "median_component_px": [None, None] + [float(np.median(comp_sizes[c])) if comp_sizes[c] else None for c in range(2, 10)],
         "top_group_px_share": [float(max(v[c] for v in by_group_px.values()) / max(px[c], 1)) for c in range(10)]}
    out[name] = d
    print(f"== {name}: {len(rows)} layers, {len(groups)} groups, unlabeled {100*unl/tot:.2f}%")
    print(f"{'cls':4s} {'share%':>9s} {'layers':>7s} {'groups':>7s} {'med layer share%':>17s} {'#obj':>7s} {'med obj px':>11s} {'top group px%':>14s}")
    for c in range(10):
        m = d['median_layer_share_when_present'][c]
        print(f"{AB[c]:4s} {100*d['share_of_labeled'][c]:9.4f} {layers[c]:7d} {d['groups_with_class'][c]:7d} "
              f"{(100*m if m is not None else float('nan')):17.4f} {str(d['n_components'][c]):>7s} {str(d['median_component_px'][c]):>11s} {100*d['top_group_px_share'][c]:14.1f}")
    defect = px[2:].sum()
    print(f"   defect share of labeled px: {100*defect/lab_px:.3f}%   max/min defect class px ratio: {px[2:].max()/max(px[2:][px[2:]>0].min(),1):.0f}x   Pow:rarest = {px[0]/max(px[2:][px[2:]>0].min(),1):.0f}x")
json.dump(out, open(Path(__file__).with_name("class_stats.json"), "w"), indent=1)
