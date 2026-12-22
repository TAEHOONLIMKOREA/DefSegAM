"""규칙 U2 — 규모: "IS 는 판의 40% 이상 · PS 는 20% 이상" (`gen_label/rules` 의 `limit_regions(size=True)`) — 의 점검 (짧은 점검 — 저장소 코드가 아니다. GPU 를 쓰지 않는다).

    ① 사람 GT 319 장: IS · PS 가 그 규모인 맵이 몇 장인가 (자료별)
    ② 만든 맵 (뺀 65 레이어의 배치 — rules_check 가 저장해 둔 `maps_rules.npz` 의 `draw_raw` 에 규칙을 건다):
           u1      규칙 전부, 규모만 끔 (`refine(size=False)` — 규모를 넣기 전의 규칙과 같다)
           u1_u2   규칙 전부 (`refine(on=켠 결함)` — 지금의 기본)
    ③ 시트 `sheet_size.png`: 진짜 | u1 | u1_u2

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일> [결과를 쓸 폴더]      (CPU, 약 2분)

(2026-12-13 밤: 규칙을 부르는 곳마다 `shape=False` 를 더했다 — 그 뒤에 넣은 모양의 규칙 U3 없이, 이 점검을 한 때의 규칙으로 돈다. 모양의 점검은 `shape_check.py`.)
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from DefSeg_AM.experiments.generators.gen_label.all_8_defects import config_labelmap_c8 as cfg
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.label_pool import LabelPool
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.maps import make_coords, to_targets
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.sampling.sheet import render
from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules
from DefSeg_AM.experiments.generators.gen_label.rules import defect_rules as R

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
SRC = Path(glob.glob(str(cfg.FIGURE_DIR / "map_c8_s512" / "**" / "rules_check_2026-12-13" / "maps_rules.npz"), recursive=True)[0])
AB = tuple(cfg.GEN_ABBRS)
K = cfg.MIN_SWITCH_CELLS
BR = R.REGION_BRIDGE
EDGE = 2
RULED = tuple(a for a in AB if R.RULES[a].min_bed_share is not None)          # IS · PS
IDS = [AB.index(a) + 1 for a in RULED]
MIN = {a: R.RULES[a].min_bed_share for a in RULED}


def q(v, f: str = ".1f") -> str:
    return "-" if len(v) == 0 else f"{np.percentile(v, 10):{f}} / {np.median(v):{f}} / {np.percentile(v, 90):{f}}"


def stats(maps: np.ndarray, k: int, a: str, sel: np.ndarray) -> dict:
    """결함 k 가 K 칸 이상 있는 맵 (sel 안에서) 의: 판에서의 몫 · 규모를 채운 맵 · 영역 수 · 가장자리에 닿은 영역에 든 칸."""
    share, n_reg, edge_cells, cells = [], [], 0, 0
    for m in (maps[sel] == k):
        n = int(m.sum())
        if n < K:
            continue
        lab, size = rules.regions_of(m, BR)
        share.append(n / m.size); n_reg.append(int((size > 0).sum())); cells += n
        border = np.zeros_like(m); border[:EDGE] = border[-EDGE:] = True; border[:, :EDGE] = border[:, -EDGE:] = True
        touch = np.unique(lab[border & m])
        edge_cells += int(np.isin(lab, touch[touch > 0]).sum())
    if not share:
        return {"maps": 0}
    share = np.array(share)
    return {"maps": len(share), "bed_share_pct_p10_med_p90": q(100 * share), "bed_share_median": float(np.median(share)), "bed_share_min": float(share.min()),
            "maps_at_min_share": float(np.mean(share >= MIN[a] - 1e-9)), "regions_p10_med_p90": q(n_reg), "regions_max": int(max(n_reg)),
            "cells_in_edge_regions": edge_cells / cells, "cells": cells}


def show(tag: str, st: dict, a: str) -> None:
    if not st["maps"]:
        print(f"   {tag:<22} 맵 0"); return
    print(f"   {tag:<22} 맵 {st['maps']:>3}  판에서의 몫 (%) {st['bed_share_pct_p10_med_p90']} (최소 {100 * st['bed_share_min']:.1f})  {MIN[a]:.0%} 이상인 맵 {st['maps_at_min_share']:.2f}"
          f"  영역 수 {st['regions_p10_med_p90']} (최대 {st['regions_max']})  가장자리에 닿은 영역의 칸 {st['cells_in_edge_regions']:.2f}", flush=True)


# ── 자료 ──
pool = LabelPool(holdout="f0", sources=list(cfg.DATA_NAMES), dscnn_classes=None)
coords = make_coords(cfg.MAP_SIZE, torch.device("cpu"))


def targets(frac: np.ndarray):
    cls, prt = [], []
    for i in range(0, len(frac), 16):
        t = to_targets(torch.from_numpy(frac[i:i + 16]).float() / 255.0, coords)
        cls.append(t["cls"].numpy().astype(np.uint8)); prt.append(t["part"].numpy().astype(bool))
    return np.concatenate(cls), np.concatenate(prt)


is_gt = np.array([l["data"] != "dscnn" for l in pool.layers])
a_, b_ = targets(pool.frac); c_, d_ = targets(pool.held_frac)
gt_cls, gt_part = np.concatenate([a_[is_gt], c_]), np.concatenate([b_[is_gt], d_])
gt_data = np.array([l["data"] for l, g in zip(pool.layers, is_gt) if g] + [l["data"] for l in pool.held_layers])
z = np.load(SRC)
real, part, sides = z["real"], z["part"].astype(bool), z["sides"]
N = len(real)
on_all = np.stack([(real == k + 1).reshape(N, -1).sum(1) >= K for k in range(len(AB))], axis=1)
sw_on = [tuple(a for a, v in zip(AB, on_all[i]) if v) for i in range(N)]
TAGS = ("g4_s1234", "g4_s2345", "g2_s1234")
res = {"rule": {"min_bed_share": MIN, "max_regions": {a: R.RULES[a].max_regions for a in RULED}, "REGION_ENFORCE_SIZE": R.REGION_ENFORCE_SIZE},
       "min_cells": K, "gt_maps": int(len(gt_cls)), "held_layouts": N, "gt": {}, "generated": {}}
print("규모의 규칙: " + " · ".join(f"{a} 는 판의 {MIN[a]:.0%} 이상" for a in RULED) + f"   (맵 {SRC})")

# ① 사람 GT
print(f"\n① 사람 GT {len(gt_cls)} 장 — 라벨이 그 규모인가")
for a, k in zip(RULED, IDS):
    for name, sel in (("전부", np.ones(len(gt_cls), bool)), ("hbnu", gt_data == "hbnu"), ("legacy", gt_data == "legacy")):
        st = res["gt"][f"{a}/{name}"] = stats(gt_cls, k, a, sel)
        show(f"{a} 진짜 맵 ({name})", st, a)
part_share = part.reshape(N, -1).mean(1)
print(f"   뺀 65 배치의 부품이 판에서 차지하는 몫 (%) {q(100 * part_share)} · 최대 {100 * part_share.max():.1f}")

# ② 만든 맵
print("\n② 만든 맵 (뺀 65 레이어의 배치)")
kept: dict[str, np.ndarray] = {"real": real}
for tag in TAGS:
    raw = z[f"{tag}__draw_raw"]
    t0 = time.time()
    u1 = np.stack([rules.refine(raw[i], part[i], AB, side_deg=float(sides[i]), relabel_to=sw_on[i], size=False, shape=False) for i in range(N)])
    t1 = time.time()
    u2 = np.stack([rules.refine(raw[i], part[i], AB, side_deg=float(sides[i]), relabel_to=sw_on[i], on=sw_on[i], shape=False) for i in range(N)])
    t2 = time.time()
    kept[f"{tag}/u1"], kept[f"{tag}/u1_u2"] = u1, u2
    other = (u1 != 0) & ~np.isin(u1, IDS)
    g = res["generated"][tag] = {"ms_per_map": {"u1": 1000 * (t1 - t0) / N, "u1_u2": 1000 * (t2 - t1) / N},
                                 "others_untouched": bool((u2[other] == u1[other]).all() and not ((u2 != u1) & ~np.isin(u2, IDS)).any()),
                                 "new_cells_on_part_or_other_defect": int((np.isin(u2, IDS) & (u2 != u1) & (part | other)).sum()),
                                 "u1_cells_kept": bool((u2[np.isin(u1, IDS)] == u1[np.isin(u1, IDS)]).all())}
    print(f"   ── {tag} ──  다른 결함은 그대로 {g['others_untouched']} · U1 이 남긴 IS / PS 칸은 그대로 {g['u1_cells_kept']} · 부품 / 다른 결함 위에 새로 칠한 칸 {g['new_cells_on_part_or_other_defect']}"
          f" · 맵 한 장 {g['ms_per_map']['u1']:.0f} → {g['ms_per_map']['u1_u2']:.0f} ms")
    both = on_all[:, IDS[0] - 1] & on_all[:, IDS[1] - 1]
    for a, k in zip(RULED, IDS):
        o = on_all[:, k - 1]
        for v, m in (("u1", u1), ("u1_u2", u2)):
            st = stats(m, k, a, o)
            n_real, n_made = (real == k).reshape(N, -1).sum(1), (m == k).reshape(N, -1).sum(1)
            drawn = (u1 == k).reshape(N, -1).sum(1)
            st.update({"amount_ratio_vs_real": float(n_made[o].sum() / max(n_real[o].sum(), 1)), "on_layers": int(o.sum()), "on_layers_with_defect": int((n_made[o] >= K).sum()),
                       "off_layers_with_defect": int((n_made[~o] >= K).sum()), "off_layers_cells_changed": int(((m != u1) & (m == k))[~o].sum()),
                       "rule_painted_share_of_cells": float(1 - drawn[o & (n_made >= K)].sum() / max(n_made[o & (n_made >= K)].sum(), 1))})
            g[f"{v}/{a}"] = st
            show(f"{v} {a} (켠 {int(o.sum())} 장)", st, a)
            print(f"   {'':<22} 켠 레이어 가운데 그 결함이 있는 맵 {st['on_layers_with_defect']} / {st['on_layers']} · 양 (진짜 = 1) {st['amount_ratio_vs_real']:.2f}"
                  f" · 그 결함의 칸 가운데 규칙이 넓힌 칸 {st['rule_painted_share_of_cells']:.2f} · 끈 레이어: 있는 맵 {st['off_layers_with_defect']} · 바뀐 칸 {st['off_layers_cells_changed']}")
        short = [(int(i), float((u2[i] == k).mean())) for i in np.flatnonzero(o) if K <= (u2[i] == k).sum() < MIN[a] * u2[i].size - 0.5]
        g[f"short/{a}"] = short
        if short:
            print(f"   {'':<22} 규모를 못 채운 맵 {len(short)}: " + " ".join(f"#{i} {100 * s:.1f}% (부품 {100 * part_share[i]:.0f}% · 빈 분말 칸 {100 * ((u2[i] == 0) & ~part[i]).mean():.0f}%)" for i, s in short))
    if both.any():
        tot = np.isin(u2[both], IDS).reshape(int(both.sum()), -1).mean(1)
        g["both_on"] = {"layers": int(both.sum()), "is_plus_ps_share_pct": q(100 * tot)}
        print(f"   {'':<22} IS · PS 를 둘 다 켠 배치 {int(both.sum())} 장 — 둘이 덮는 판의 몫 (%) {q(100 * tot)}")

(OUT / "size_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("\n저장:", OUT / "size_check.json")

# ③ 시트 — IS · PS 를 켠 배치: 진짜 | U1 만 | U1 + U2
TAG = "g4_s1234"
cols = [("real", "REAL label map"), (f"{TAG}/u1", "rules, size off (U1 only)"), (f"{TAG}/u1_u2", "rules + size (IS >= 40%, PS >= 20% of bed)")]
rows: list[int] = []
for k in IDS:
    amount = (kept[f"{TAG}/u1"] == k).reshape(N, -1).sum(1) * on_all[:, k - 1]
    rows += [int(i) for i in np.argsort(-amount) if amount[i] >= K and int(i) not in rows][:5]
T, CAP, PAD = 440, 40, 6
try:
    import matplotlib
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), 15)
except Exception:
    font = ImageFont.load_default()
sheet = Image.new("RGB", (PAD + len(cols) * (T + PAD), 60 + len(rows) * (T + CAP + PAD)), (255, 255, 255))
d = ImageDraw.Draw(sheet)
d.text((8, 6), f"map_c8_s512 · guidance 4 · seed 1234 — rule U2 (size): " + " · ".join(f"{a} >= {MIN[a]:.0%} of the bed" for a in RULED) + "  (gen_label/rules)", fill=(0, 0, 0), font=font)
x = 8
for key, text in [("powder", "powder"), ("part", "part")] + [(a, a) for a in AB]:
    d.rectangle([x, 32, x + 14, 46], fill=cfg.COLORS[key], outline=(0, 0, 0)); d.text((x + 20, 30), text, fill=(70, 70, 70), font=font)
    x += 20 + int(d.textlength(text, font=font)) + 16
for r, i in enumerate(rows):
    for c, (key, title) in enumerate(cols):
        x0, y0 = PAD + c * (T + PAD), 60 + r * (T + CAP + PAD)
        m = kept[key][i]
        cap = []
        for a, k in zip(RULED, IDS):
            n = int((m == k).sum())
            if n:
                cap.append(f"{a} {100 * n / m.size:.1f}% of bed · {len(np.unique(rules.regions_of(m == k, BR)[0])) - 1} regions")
        d.text((x0 + 2, y0 + 2), title + (f"   [layout {i}: on = {' '.join(sw_on[i])}]" if c == 0 else ""), fill=(0, 0, 0), font=font)
        d.text((x0 + 2, y0 + 20), "   ".join(cap), fill=(90, 90, 90), font=font)
        sheet.paste(Image.fromarray(render(m, part[i])).resize((T, T), Image.NEAREST), (x0, y0 + CAP))
sheet.save(OUT / "sheet_size.png")
print("시트:", OUT / "sheet_size.png", " 배치:", rows)
