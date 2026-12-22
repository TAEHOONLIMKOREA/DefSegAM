"""규칙 U1 — "IS · PS 는 넓은 영역 한두 군데" (`gen_label/rules` 의 `limit_regions`) — 의 점검 (짧은 점검 — 저장소 코드가 아니다. GPU 를 쓰지 않는다).

    ① 사람 GT 319 장: IS · PS 가 정말 한두 군데인가 · 베드에서 얼마를 차지하는가 (사용자가 말한 규모 — IS 40% 이상 · PS 10% 정도 — 와 견준다) · 이 규칙이 진짜 맵을 얼마나 건드리는가
    ② 만든 맵 (뺀 65 레이어의 배치 — rules_check 가 저장해 둔 `maps_rules.npz` 의 `draw_side` = 다른 규칙을 다 켠 맵) 에 이 규칙을 더하면:
           base        다른 규칙만 (U1 을 넣기 전의 상태)
           keep        + U1, 지우기만 (큰 영역만 남긴다 — `keep_amount=False`)
           keep_grow   + U1, 지운 만큼 남긴 영역을 넓힌다 (기본 — `refine` 이 하는 것)
    ③ 시트 `sheet_regions.png`: 진짜 | base | keep | keep_grow

(이 점검은 규모의 규칙 U2 를 넣기 전의 것이다 — 그 뒤 `bed_share` 는 `min_bed_share` 가 됐고 PS 의 값은 0.20 이다. 이 파일은 U1 만 보도록 `size=False` 로 부른다. U2 의 점검은 `size_check.py`.)
(처음에는 IS 에만 걸었다 — 그때의 점검 `is_regions.*` 는 PS 를 더하며 이 파일로 바꿨다. IS 의 수치는 PS 를 함께 걸어도 거의 같다.)

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>      (CPU, 약 1분)

(2026-12-13 밤: 규칙을 부르는 곳마다 `shape=False` 를 더했다 — 그 뒤에 넣은 모양의 규칙 U3 없이, 이 점검을 한 때의 규칙으로 돈다. 모양의 점검은 `shape_check.py`.)
"""
import json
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

OUT = Path(__file__).resolve().parent
AB = tuple(cfg.GEN_ABBRS)
K = cfg.MIN_SWITCH_CELLS
BR = R.REGION_BRIDGE
EDGE = 2                                    # 판 (그림) 의 가장자리에서 이만큼 안에 닿으면 "가장자리에 닿은 영역"
RULED = tuple(a for a in AB if R.RULES[a].max_regions is not None)           # IS · PS
RULED_IDS = [AB.index(a) + 1 for a in RULED]


def q(v, f: str = ".2f") -> str:
    return "-" if len(v) == 0 else f"{np.percentile(v, 10):{f}} / {np.median(v):{f}} / {np.percentile(v, 90):{f}}"


def region_stats(maps: np.ndarray, k: int, n_keep: int = 2) -> dict:
    """결함 k 가 K 칸 이상 있는 맵들에서: 영역 수 · 큰 영역 둘의 몫 · 가장 큰 영역의 칸 수 · 베드에서 차지하는 몫 · 가장자리에 닿은 영역에 든 칸의 몫."""
    n_reg, top, big, second, share, tot, edge_cells = [], [], [], [], [], [], 0
    for m in (maps == k):
        n = int(m.sum())
        if n < K:
            continue
        lab, size = rules.regions_of(m, BR)
        sz = np.sort(size[size > 0])[::-1]
        n_reg.append(len(sz)); top.append(sz[:n_keep].sum() / n); big.append(int(sz[0])); second.append(sz[1] / sz[0] if len(sz) > 1 else 0.0)
        share.append(n / m.size); tot.append(n)
        border = np.zeros_like(m); border[:EDGE] = border[-EDGE:] = True; border[:, :EDGE] = border[:, -EDGE:] = True
        touch = np.unique(lab[border & m])
        edge_cells += int(np.isin(lab, touch[touch > 0]).sum())
    if not n_reg:
        return {"maps": 0}
    cells = int(np.sum(tot)); share = np.array(share)
    return {"maps": len(n_reg), "regions_p10_med_p90": q(n_reg, ".1f"), "regions_median": float(np.median(n_reg)),
            "top2_share_pooled": float(np.dot(top, tot) / cells), "maps_within_2_regions": float(np.mean(np.array(n_reg) <= n_keep)),
            "second_over_first_p10_med_p90": q(second), "maps_with_second_region_kept": float(np.mean(np.array(second) >= R.REGION_SECOND_MIN)),
            "largest_region_cells_median": float(np.median(big)),
            "bed_share_p10_med_p90": q(100 * share, ".1f"), "bed_share_median": float(np.median(share)), "bed_share_mean": float(share.mean()),
            "maps_bed_share_over_0.40": float(np.mean(share >= 0.40)), "maps_bed_share_over_0.10": float(np.mean(share >= 0.10)),
            "maps_bed_share_0.05_to_0.20": float(np.mean((share >= 0.05) & (share <= 0.20))),
            "cells_in_edge_regions": edge_cells / cells, "cells": cells}


def show(tag: str, st: dict) -> None:
    if not st["maps"]:
        print(f"   {tag:<18} 맵 0"); return
    print(f"   {tag:<18} 맵 {st['maps']:>3}  영역 수 {st['regions_p10_med_p90']}  큰 둘의 몫 (칸 전체로) {st['top2_share_pooled']:.2f}  두 군데 이하인 맵 {st['maps_within_2_regions']:.2f}"
          f"  가장 큰 영역 {st['largest_region_cells_median']:.0f} 칸  베드에서의 몫 (%) {st['bed_share_p10_med_p90']}  가장자리에 닿은 영역의 칸 {st['cells_in_edge_regions']:.2f}", flush=True)


def apply_all(maps: np.ndarray, part: np.ndarray, keep_amount: bool) -> np.ndarray:
    return np.stack([rules.limit_regions(maps[i], part[i], AB, keep_amount=keep_amount, size=False, shape=False) for i in range(len(maps))])   # size=False — 규모의 규칙 (U2, 나중에 넣었다) 없이 U1 만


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
z = np.load(OUT / "maps_rules.npz")
real, part, sides = z["real"], z["part"].astype(bool), z["sides"]
N = len(real)
on_all = np.stack([(real == k + 1).reshape(N, -1).sum(1) >= K for k in range(len(AB))], axis=1)
sw_on = [tuple(a for a, v in zip(AB, on_all[i]) if v) for i in range(N)]
TAGS = ("g4_s1234", "g4_s2345", "g2_s1234")

res = {"rule": {"max_regions": {a: R.RULES[a].max_regions for a in RULED}, "bed_share_said_by_user": {a: R.RULES[a].min_bed_share for a in RULED},
                "REGION_BRIDGE": BR, "REGION_MIN_CELLS": R.REGION_MIN_CELLS, "REGION_SECOND_MIN": R.REGION_SECOND_MIN, "REGION_KEEP_AMOUNT": R.REGION_KEEP_AMOUNT},
       "min_cells": K, "gt_maps": int(len(gt_cls)), "held_layouts": N, "gt": {}, "gt_rule": {}, "generated": {}}
print(f"규칙이 걸리는 결함: {', '.join(RULED)}  (사용자가 말한 규모 — 베드에서의 몫: " + " · ".join(f"{a} {R.RULES[a].min_bed_share:.0%}" for a in RULED) + " — 걸지 않는다)")

# ① 사람 GT
print(f"\n① 사람 GT {len(gt_cls)} 장")
for a, k in zip(RULED, RULED_IDS):
    st = res["gt"][a] = region_stats(gt_cls, k)
    show(f"{a} 진짜 맵", st)
    print(f"   {'':<18} 둘째 / 첫째 영역의 크기 {st['second_over_first_p10_med_p90']} · 둘째 영역이 남는 맵 {st['maps_with_second_region_kept']:.2f}"
          f"  |  베드에서의 몫: 평균 {100 * st['bed_share_mean']:.1f}% · 40% 이상인 맵 {st['maps_bed_share_over_0.40']:.2f} · 10% 이상인 맵 {st['maps_bed_share_over_0.10']:.2f} · 5 – 20% 인 맵 {st['maps_bed_share_0.05_to_0.20']:.2f}")
for grow in (False, True):
    t0 = time.time()
    after = apply_all(gt_cls, gt_part, grow)
    dt = 1000 * (time.time() - t0) / len(gt_cls)
    tag = "keep_grow" if grow else "keep"
    ruled_before, ruled_after = np.isin(gt_cls, RULED_IDS), np.isin(after, RULED_IDS)
    res["gt_rule"][tag] = {"others_untouched": bool((after[~ruled_before & ~ruled_after] == gt_cls[~ruled_before & ~ruled_after]).all()), "ms_per_map": dt}
    for a, k in zip(RULED, RULED_IDS):
        was, now = gt_cls == k, after == k
        r = res["gt_rule"][tag][a] = {"erased_share": float((was & ~now).sum() / was.sum()), "added_share": float((now & ~was).sum() / was.sum()),
                                      "maps_changed": int(((was != now).reshape(len(was), -1).any(1)).sum()), **{f"after_{kk}": v for kk, v in region_stats(after, k).items()}}
        print(f"   규칙을 진짜 맵에 걸면 ({tag}) {a}: 지워지는 칸 {100 * r['erased_share']:.1f}% · 새로 칠하는 칸 {100 * r['added_share']:.1f}% · 바뀌는 맵 {r['maps_changed']} 장")
    print(f"   {'':<18} 다른 결함은 그대로 {res['gt_rule'][tag]['others_untouched']} · 맵 한 장 {dt:.0f} ms")

# ② 만든 맵
print("\n② 만든 맵 (뺀 65 레이어의 배치)")
for a, k in zip(RULED, RULED_IDS):
    res["generated"][f"real_held/{a}"] = region_stats(real, k)
    show(f"{a} 진짜 (뺀 65)", res["generated"][f"real_held/{a}"])
kept_maps: dict[str, np.ndarray] = {}
for tag in TAGS:
    base = z[f"{tag}__draw_side"]
    vs = {"base": base, "keep": apply_all(base, part, False), "keep_grow": apply_all(base, part, True)}
    full = np.stack([rules.refine(z[f"{tag}__draw_raw"][i], part[i], AB, side_deg=float(sides[i]), relabel_to=sw_on[i], size=False, shape=False) for i in range(N)])
    same = res["generated"][f"{tag}/refine_equals_base_plus_rule"] = bool((full == vs["keep_grow"]).all())
    print(f"   ── {tag} ──  지금의 refine (규칙 전부) = 전의 맵 + 이 규칙: {same}")
    other_base = (base != 0) & ~np.isin(base, RULED_IDS)                       # 이 규칙이 건드리지 않는 결함의 칸
    for v, m in vs.items():
        kept_maps[f"{tag}/{v}"] = m
        untouched = bool((m[other_base] == base[other_base]).all() and not ((m != base) & ~np.isin(m, RULED_IDS) & (m != 0)).any())
        for a, k in zip(RULED, RULED_IDS):
            o = on_all[:, k - 1]
            true, made = (real == k).reshape(N, -1).sum(1), (m == k).reshape(N, -1).sum(1)
            st = region_stats(m, k)
            st.update({"amount_ratio": float(made[o].sum() / max(true[o].sum(), 1)), "on_hit": float((made[o] >= K).mean()), "off_hit": float((made[~o] >= K).mean()),
                       "others_untouched": untouched, "new_cells_on_part_or_other_defect": int(((m == k) & (base != k) & (part | other_base)).sum())})
            res["generated"][f"{tag}/{v}/{a}"] = st
            show(f"{v} {a}", st)
            print(f"   {'':<18} 양 (진짜 = 1) {st['amount_ratio']:.2f} · 끈 레이어에 나온 비율 {st['off_hit']:.2f} · 다른 결함은 그대로 {untouched} · 부품 / 다른 결함 위에 새로 칠한 칸 {st['new_cells_on_part_or_other_defect']}")

(OUT / "regions_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("\n저장:", OUT / "regions_check.json")

# ③ 시트 — IS · PS 가 많이 나온 배치: 진짜 | base | keep | keep_grow
TAG = "g4_s1234"
cols = [("real", "REAL label map"), (f"{TAG}/base", "other rules only"), (f"{TAG}/keep", "+ region rule: keep 1-2 largest"), (f"{TAG}/keep_grow", "+ region rule: keep + widen (default)")]
kept_maps["real"] = real
rows: list[int] = []
for k in RULED_IDS:
    amount = (kept_maps[f"{TAG}/base"] == k).reshape(N, -1).sum(1)
    rows += [int(i) for i in np.argsort(-amount) if amount[i] >= K and int(i) not in rows][:5]
T, CAP, PAD = 400, 40, 6
try:
    import matplotlib
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), 15)
except Exception:
    font = ImageFont.load_default()
sheet = Image.new("RGB", (PAD + len(cols) * (T + PAD), 60 + len(rows) * (T + CAP + PAD)), (255, 255, 255))
d = ImageDraw.Draw(sheet)
d.text((8, 6), f"map_c8_s512 · guidance 4 · seed 1234 — rule U1: {' · '.join(RULED)} = one or two wide regions (gen_label/rules)", fill=(0, 0, 0), font=font)
x = 8
for key, text in [("powder", "powder"), ("part", "part")] + [(a, a) for a in AB]:
    d.rectangle([x, 32, x + 14, 46], fill=cfg.COLORS[key], outline=(0, 0, 0)); d.text((x + 20, 30), text, fill=(70, 70, 70), font=font)
    x += 20 + int(d.textlength(text, font=font)) + 16
for r, i in enumerate(rows):
    for c, (key, title) in enumerate(cols):
        x0, y0 = PAD + c * (T + PAD), 60 + r * (T + CAP + PAD)
        m = kept_maps[key][i]
        cap = []
        for a, k in zip(RULED, RULED_IDS):
            n = int((m == k).sum())
            if n:
                cap.append(f"{a} {100 * n / m.size:.1f}% of bed · {len(np.unique(rules.regions_of(m == k, BR)[0])) - 1} regions")
        d.text((x0 + 2, y0 + 2), title, fill=(0, 0, 0), font=font)
        d.text((x0 + 2, y0 + 20), "   ".join(cap), fill=(90, 90, 90), font=font)
        sheet.paste(Image.fromarray(render(m, part[i])).resize((T, T), Image.NEAREST), (x0, y0 + CAP))
sheet.save(OUT / "sheet_regions.png")
print("시트:", OUT / "sheet_regions.png", " 배치:", rows)
