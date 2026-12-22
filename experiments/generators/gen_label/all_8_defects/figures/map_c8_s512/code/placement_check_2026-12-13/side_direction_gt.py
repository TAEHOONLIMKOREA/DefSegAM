"""사람 GT 에서 SE · OM 이 부품의 어느 쪽에 놓이는가 — 레이어마다의 평균 방향 (판 좌표) 과 장비별 분포. CPU."""
import json, sys
import numpy as np, torch
from scipy import ndimage as ndi
from DefSeg_AM.experiments.generators.gen_labelmap_c8 import config_labelmap_c8 as cfg
from DefSeg_AM.experiments.generators.gen_labelmap_c8.data.label_pool import LabelPool
from DefSeg_AM.experiments.generators.gen_labelmap_c8.data.maps import make_coords, to_targets

pool = LabelPool(holdout="f0")
AB = list(cfg.GEN_ABBRS); S8 = np.ones((3, 3), bool)
coords = make_coords(cfg.MAP_SIZE, "cpu")
layers = [l for l in pool.layers if l["data"] != "dscnn"] + list(pool.held_layers)
frac = np.concatenate([pool.frac[[i for i, l in enumerate(pool.layers) if l["data"] != "dscnn"]], pool.held_frac])
out = {}
for a in ("SE", "OM"):
    rows = []
    for l, f in zip(layers, frac):
        t = to_targets(torch.from_numpy(f[None]).float() / 255.0, coords)
        cls, part = t["cls"][0].numpy(), t["part"][0].numpy()
        m = cls == AB.index(a) + 1
        if m.sum() < 4: continue
        plab, n = ndi.label(part, S8)
        idx = np.arange(1, n + 1)
        psz = ndi.sum(np.ones_like(plab), plab, idx)
        keep = idx[psz >= 40]
        if len(keep) == 0: continue
        dn = ndi.sum(m, plab, keep); has = dn >= 3
        if has.sum() < 1: continue
        pc = np.array(ndi.center_of_mass(part, plab, keep[has])); dc = np.array(ndi.center_of_mass(m, plab, keep[has]))
        sl = ndi.find_objects(plab)
        half = np.array([[(sl[i-1][0].stop - sl[i-1][0].start) / 2, (sl[i-1][1].stop - sl[i-1][1].start) / 2] for i in keep[has]])
        off = (dc - pc) / np.maximum(half, 1.0)          # (dy, dx): +dy = 아래, +dx = 오른쪽
        mag = np.linalg.norm(off, axis=1)
        cover = dn[has] / psz[keep - 1][has]              # 부품 안에서 결함이 덮은 비율
        ok = mag > 0.15
        u = off[ok] / mag[ok][:, None] if ok.any() else np.zeros((0, 2))
        mean = u.mean(0) if len(u) else np.array([0.0, 0.0])
        rows.append({"key": l["key"], "data": l["data"], "source": l["source"], "parts": int(len(keep)), "with": int(has.sum()),
                     "edge_parts": int(ok.sum()), "R": float(np.linalg.norm(mean)), "dy": float(mean[0]), "dx": float(mean[1]),
                     "cover_med": float(np.median(cover)), "mag_med": float(np.median(mag))})
    out[a] = rows
    print(f"\n== {a}: 레이어 {len(rows)}")
    for data in ("legacy", "hbnu"):
        r = [x for x in rows if x["data"] == data]
        multi = [x for x in r if x["edge_parts"] >= 3]
        strong = [x for x in multi if x["R"] > 0.6]
        ang = [np.degrees(np.arctan2(-x["dy"], x["dx"])) for x in strong]      # 0° = 오른쪽, 90° = 위
        quad = {"right": 0, "up": 0, "left": 0, "down": 0}
        for g in ang:
            quad["right" if -45 <= g < 45 else "up" if 45 <= g < 135 else "down" if -135 <= g < -45 else "left"] += 1
        print(f" {data}: 레이어 {len(r)} · 부품 4개 이상 {sum(x['parts'] >= 4 for x in r)} · 한쪽에 치우친 부품 3개 이상 {len(multi)} · 그 가운데 방향 일치 R>0.6 {len(strong)} · 쪽 {quad}")
        print(f"   부품 안 덮은 비율 중앙값 {np.median([x['cover_med'] for x in r]):.2f} · 치우침 중앙값 {np.median([x['mag_med'] for x in r]):.2f} · 결함 있는 부품 / 부품 (부품≥4) {np.mean([x['with']/x['parts'] for x in r if x['parts']>=4]) if any(x['parts']>=4 for x in r) else float('nan'):.2f}")
    # 공정 (source) 별: 같은 공정의 레이어끼리 방향이 같은가
    bysrc = {}
    for x in rows:
        if x["edge_parts"] >= 3 and x["R"] > 0.6:
            bysrc.setdefault(x["key"].split("/")[0], []).append(round(float(np.degrees(np.arctan2(-x["dy"], x["dx"])))))
    print("   공정별 방향 (°, 0=오른쪽 90=위):", {k: v for k, v in sorted(bysrc.items()) if len(v) >= 2})
json.dump(out, open(sys.argv[1], "w"), indent=1)
