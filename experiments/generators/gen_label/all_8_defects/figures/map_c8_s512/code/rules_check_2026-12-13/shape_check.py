"""규칙 U3 — 모양: "IS · PS 는 판 가장자리에서 굽은 경계로 들어온다" (`gen_label/rules` 의 `limit_regions(shape=True)`) — 의 점검 (짧은 점검 — 저장소 코드가 아니다. GPU 를 쓰지 않는다).

    ① 사람 GT 319 장: IS · PS 의 영역이 판의 가장자리에 닿는가 · 어느 가장자리인가 · 경계가 곧은가 굽었는가 (자료별)
    ② 만든 맵 (뺀 65 레이어의 배치 — rules_check 가 저장해 둔 `maps_rules.npz` 의 `draw_raw` 에 규칙을 건다):
           u12     규칙 전부, 모양만 끔 (`refine(shape=False)` — 모양을 넣기 전의 규칙과 같다)
           u123    규칙 전부 (`refine()` — 지금의 기본)
           u13     규칙 전부, 규모만 끔 (`refine(size=False)` — 모델이 그린 양 그대로 모양만)
    ③ IS · PS 를 둘 다 켠 경우 (뺀 65 배치에는 없다 — 한 맵의 IS 와 다른 맵의 PS 를 겹쳐 놓는다) · 두 배 크기의 맵 · 빈 분말이 모자란 판
    ④ 시트 `sheet_shape.png`: 진짜 | u12 | u123,  `sheet_shape_gt.png`: 사람 GT 의 큰 IS · PS 맵 (견줄 본보기)

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일> [결과를 쓸 폴더]      (CPU, 약 3분)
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
RULED = tuple(a for a in AB if R.RULES[a].from_edge)          # IS · PS
IDS = [AB.index(a) + 1 for a in RULED]
MIN = {a: R.RULES[a].min_bed_share for a in RULED}
NAMES = ("left", "right", "top", "bottom")


def q(v, f: str = ".2f") -> str:
    return "-" if len(v) == 0 else f"{np.percentile(v, 10):{f}} / {np.median(v):{f}} / {np.percentile(v, 90):{f}}"


def shape_of(m: np.ndarray) -> dict | None:
    """결함 m (한 맵) 의 모양: 영역 수 · 가장자리에 닿은 영역에 든 칸의 몫 · 가장 큰 영역이 가장 많이 덮은 가장자리 · 그 가장자리에서 잰 깊이의 평균 / 최대 (곧은 띠 = 1 · 반타원 = 0.79 · 세모 = 0.5)
    · 경계의 굽은 정도 (가장 큰 영역의 넓이 / 그것을 감싸는 볼록 껍질 대신 — 깊이의 변동계수)."""
    n = int(m.sum())
    if n < K:
        return None
    S = m.shape[0]
    lab, size = rules.regions_of(m, BR)
    border = np.zeros_like(m); border[:EDGE] = border[-EDGE:] = True; border[:, :EDGE] = border[:, -EDGE:] = True
    touch = np.unique(lab[border & m])
    big = lab == (int(np.argmax(size)) + 1)
    cover = [float(big[:, :EDGE].any(1).mean()), float(big[:, -EDGE:].any(1).mean()), float(big[:EDGE].any(0).mean()), float(big[-EDGE:].any(0).mean())]
    e = int(np.argmax(cover)) if max(cover) > 0 else -1
    rec = {"cells": n, "share": n / m.size, "regions": int((size > 0).sum()), "edge_share": float(np.isin(lab, touch[touch > 0]).sum() / n),
           "big_touches": bool(max(cover) > 0), "main_edge": e, "edges_touched": int(sum(c > 0 for c in cover)), "cover": max(cover)}
    if e >= 0:
        depth = (big.sum(1) if e < 2 else big.sum(0)) / S
        d = depth[depth > 0]
        rec.update({"depth_ratio": float(d.mean() / d.max()), "depth_max": float(d.max())})
    return rec


def stats(maps: np.ndarray, k: int, sel: np.ndarray) -> dict:
    recs = [r for r in (shape_of(m) for m in (maps[sel] == k)) if r is not None]
    if not recs:
        return {"maps": 0}
    cells = sum(r["cells"] for r in recs)
    main = np.array([r["main_edge"] for r in recs])
    dr = np.array([r["depth_ratio"] for r in recs if "depth_ratio" in r])
    return {"maps": len(recs), "big_region_touches_edge": float(np.mean([r["big_touches"] for r in recs])),
            "cells_in_edge_regions": float(sum(r["edge_share"] * r["cells"] for r in recs) / cells),
            "main_edge": {nm: float(np.mean(main == j)) for j, nm in enumerate(NAMES)} | {"none": float(np.mean(main < 0))},
            "edges_touched_hist": np.bincount([r["edges_touched"] for r in recs], minlength=5).tolist(),
            "regions_p10_med_p90": q([r["regions"] for r in recs], ".0f"), "regions_max": int(max(r["regions"] for r in recs)),
            "bed_share_pct_p10_med_p90": q([100 * r["share"] for r in recs], ".1f"), "bed_share_min": float(min(r["share"] for r in recs)),
            "edge_cover_p10_med_p90": q([r["cover"] for r in recs if r["big_touches"]]), "depth_mean_over_max_p10_med_p90": q(dr), "cells": cells}


def show(tag: str, st: dict) -> None:
    if not st["maps"]:
        print(f"   {tag:<24} 맵 0"); return
    me = st["main_edge"]
    print(f"   {tag:<24} 맵 {st['maps']:>3}  가장 큰 영역이 가장자리에 닿은 맵 {st['big_region_touches_edge']:.2f} · 가장자리에 닿은 영역의 칸 {st['cells_in_edge_regions']:.2f}"
          f"  들어온 가장자리 — 왼 {me['left']:.2f} 오른 {me['right']:.2f} 위 {me['top']:.2f} 아래 {me['bottom']:.2f} 없음 {me['none']:.2f}\n"
          f"   {'':<24} 영역 수 {st['regions_p10_med_p90']} (최대 {st['regions_max']}) · 판에서의 몫 (%) {st['bed_share_pct_p10_med_p90']} · 그 가장자리를 덮은 길이 {st['edge_cover_p10_med_p90']}"
          f" · 깊이의 평균 / 최대 {st['depth_mean_over_max_p10_med_p90']} · 닿은 가장자리 수 0 – 4: {st['edges_touched_hist']}", flush=True)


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
res = {"rule": {"from_edge": list(RULED), "REGION_FROM_EDGE": R.REGION_FROM_EDGE, "REGION_EDGES": list(R.REGION_EDGES), "FRONT_ASPECT": list(R.FRONT_ASPECT), "FRONT_WAVE": R.FRONT_WAVE,
                "FRONT_WAVE_FREQ": list(R.FRONT_WAVE_FREQ), "FRONT_WAVE_MIX": list(R.FRONT_WAVE_MIX), "min_bed_share": MIN},
       "min_cells": K, "gt_maps": int(len(gt_cls)), "held_layouts": N, "gt": {}, "generated": {}, "both_on": {}}
print(f"모양의 규칙: {' · '.join(RULED)} 는 판의 가장자리 ({' · '.join(R.REGION_EDGES)}) 에서 굽은 경계로 들어온다   (맵 {SRC})")

# ① 사람 GT
print(f"\n① 사람 GT {len(gt_cls)} 장 — 영역이 가장자리에서 들어오는가")
for a, k in zip(RULED, IDS):
    for name, sel in (("전부", np.ones(len(gt_cls), bool)), ("hbnu", gt_data == "hbnu"), ("legacy", gt_data == "legacy")):
        st = res["gt"][f"{a}/{name}"] = stats(gt_cls, k, sel)
        show(f"{a} 진짜 맵 ({name})", st)
# 사람 GT 에 규칙을 걸면 (모델이 그린 것이 아니라 진짜 라벨에 — 규칙이 진짜 라벨을 얼마나 바꾸는가): 양은 그대로 (size=False), 모양만
moved = {}
for a, k in zip(RULED, IDS):
    same, tot = 0, 0
    for i in np.flatnonzero((gt_cls == k).reshape(len(gt_cls), -1).sum(1) >= K):
        o = rules.limit_regions(gt_cls[i], gt_part[i], AB, size=False)
        same += int(((o == k) & (gt_cls[i] == k)).sum()); tot += int((gt_cls[i] == k).sum())
    moved[a] = 1 - same / tot
    print(f"   사람 GT 의 {a} 에 모양의 규칙을 걸면 (양 그대로) 자리가 바뀌는 칸 {moved[a]:.2f}")
res["gt"]["cells_moved_by_rule"] = moved

# ② 만든 맵
print("\n② 만든 맵 (뺀 65 레이어의 배치)")
kept: dict[str, np.ndarray] = {"real": real}
for tag in TAGS:
    raw = z[f"{tag}__draw_raw"]
    kw = lambda i: dict(side_deg=float(sides[i]), relabel_to=sw_on[i], on=sw_on[i])
    t0 = time.time()
    u12 = np.stack([rules.refine(raw[i], part[i], AB, shape=False, **kw(i)) for i in range(N)])
    t1 = time.time()
    u123 = np.stack([rules.refine(raw[i], part[i], AB, **kw(i)) for i in range(N)])
    t2 = time.time()
    u13 = np.stack([rules.refine(raw[i], part[i], AB, size=False, **kw(i)) for i in range(N)])
    u1 = np.stack([rules.refine(raw[i], part[i], AB, size=False, shape=False, **kw(i)) for i in range(N)])
    u0 = np.stack([rules.refine(raw[i], part[i], AB, regions=False, **kw(i)) for i in range(N)])          # U 규칙을 걸기 전 (T · D 만)
    again = np.stack([rules.refine(raw[i], part[i], AB, **kw(i)) for i in range(0, N, 8)])
    kept[f"{tag}/u12"], kept[f"{tag}/u123"], kept[f"{tag}/u13"] = u12, u123, u13
    other = (u12 != 0) & ~np.isin(u12, IDS)
    g = res["generated"][tag] = {"ms_per_map": {"u12": 1000 * (t1 - t0) / N, "u123": 1000 * (t2 - t1) / N},
                                 "others_untouched": bool((u123[other] == u12[other]).all() and not ((u123 != u12) & ~np.isin(u123, IDS) & (u123 != 0)).any()),
                                 "cells_on_part_or_other_defect": int((np.isin(u123, IDS) & (part | other)).sum()), "same_when_run_twice": bool((again == u123[::8]).all())}
    print(f"   ── {tag} ──  다른 결함은 그대로 {g['others_untouched']} · 부품 / 다른 결함 위의 IS / PS 칸 {g['cells_on_part_or_other_defect']} · 두 번 돌려도 같다 {g['same_when_run_twice']}"
          f" · 맵 한 장 {g['ms_per_map']['u12']:.0f} → {g['ms_per_map']['u123']:.0f} ms")
    for a, k in zip(RULED, IDS):
        o = on_all[:, k - 1]
        for v, m in (("u12", u12), ("u123", u123), ("u13", u13)):
            st = stats(m, k, o)
            n_real, n_made = (real == k).reshape(N, -1).sum(1), (m == k).reshape(N, -1).sum(1)
            has = o & (n_made >= K)
            st.update({"amount_ratio_vs_real": float(n_made[o].sum() / max(n_real[o].sum(), 1)), "on_layers": int(o.sum()), "on_layers_with_defect": int(has.sum()),
                       "maps_at_min_share": float(np.mean(n_made[has] >= MIN[a] * m[0].size - 0.5)) if has.any() else None,
                       "amount_as_asked": bool((n_made[has] == np.maximum((u0 == k).reshape(N, -1).sum(1), 0 if v == "u13" else int(np.ceil(MIN[a] * m[0].size)))[has]).all()),
                       "model_cells_kept": float(((m == k) & (u1 == k))[has].sum() / max((u1 == k)[has].sum(), 1)),
                       "off_layers_with_defect": int((n_made[~o] >= K).sum())})
            g[f"{v}/{a}"] = st
            show(f"{v} {a} (켠 {int(o.sum())} 장)", st)
            print(f"   {'':<24} 있는 맵 {st['on_layers_with_defect']} / {st['on_layers']} · 양 (진짜 = 1) {st['amount_ratio_vs_real']:.2f} · 규모를 채운 맵 {st['maps_at_min_share']}"
                  f" · 칸 수가 바라는 값 (모델이 그린 양 · 규모의 최솟값 가운데 큰 쪽) 과 같다 {st['amount_as_asked']} · 모델이 그린 (U1 이 남긴) 칸 가운데 남은 것 {st['model_cells_kept']:.2f} · 끈 레이어에 있는 맵 {st['off_layers_with_defect']}")

# ③ 둘 다 켠 경우 · 크기 · 모자란 판
print("\n③ IS · PS 를 둘 다 켠 경우 (한 맵의 IS + 다른 맵의 PS) · 두 배 크기 · 빈 분말이 모자란 판")
IS, PS = IDS
u1 = np.stack([rules.refine(z["g4_s1234__draw_raw"][i], part[i], AB, side_deg=float(sides[i]), relabel_to=sw_on[i], size=False, shape=False) for i in range(N)])
has_is = [i for i in range(N) if (u1[i] == IS).sum() >= 200]
has_ps = [i for i in range(N) if (u1[i] == PS).sum() >= 200]
cases = []
both_maps = []
for i in has_is:
    for j in has_ps[:6]:
        m = u1[i].copy()
        ps = (u1[j] == PS) & (m == 0) & ~part[i]
        if ps.sum() < 200:
            continue
        m[ps] = PS
        t0 = time.time()
        out = rules.limit_regions(m, part[i], AB, on=("IS", "PS"))
        dt = time.time() - t0
        rec = {"is": int(i), "ps": int(j), "ms": 1000 * dt}
        for a, k in (("IS", IS), ("PS", PS)):
            s = shape_of(out == k)
            rec[a] = {"share": s["share"], "regions": s["regions"], "edge_share": s["edge_share"], "edge": NAMES[s["main_edge"]] if s["main_edge"] >= 0 else "none"}
        rest = (m != 0) & (m != IS) & (m != PS)
        rec["others_same"] = bool((out[rest] == m[rest]).all()); rec["on_part"] = int((np.isin(out, (IS, PS)) & part[i]).sum())
        rec["ok"] = bool(rec["IS"]["share"] >= 0.4 - 1e-6 and rec["PS"]["share"] >= 0.2 - 1e-6 and max(rec["IS"]["regions"], rec["PS"]["regions"]) <= 2 and min(rec["IS"]["edge_share"], rec["PS"]["edge_share"]) > 0.999)
        cases.append(rec); both_maps.append((i, j, m, out))
ok = sum(c["ok"] for c in cases)
print(f"   경우 {len(cases)}: 둘 다 규모를 채우고 · 두 영역 이하이고 · 가장자리에 닿은 것 {ok}")
for c in cases:
    if not c["ok"]:
        print(f"      IS#{c['is']} + PS#{c['ps']}: IS {100 * c['IS']['share']:.1f}% ({c['IS']['regions']} 영역 · {c['IS']['edge']} · 가장자리 {c['IS']['edge_share']:.2f}) · PS {100 * c['PS']['share']:.1f}% ({c['PS']['regions']} 영역 · {c['PS']['edge']} · 가장자리 {c['PS']['edge_share']:.2f})")
pairs = np.array([[NAMES.index(c["IS"]["edge"]) if c["IS"]["edge"] != "none" else -1, NAMES.index(c["PS"]["edge"]) if c["PS"]["edge"] != "none" else -1] for c in cases])
print(f"   IS 와 PS 가 같은 가장자리에서 들어온 경우 {int((pairs[:, 0] == pairs[:, 1]).sum())} / {len(cases)} · 다른 결함 그대로 {all(c['others_same'] for c in cases)} · 부품 위 {sum(c['on_part'] for c in cases)} · 맵 한 장 {np.median([c['ms'] for c in cases]):.0f} ms (중앙값)")
res["both_on"] = {"cases": len(cases), "ok": ok, "detail": cases}
i = has_is[0]
a = rules.limit_regions(u1[i], part[i], AB, on=("SE",), shape=False); c = rules.limit_regions(u1[i], part[i], AB, size=False, shape=False)
big, bp = np.kron(u1[i], np.ones((2, 2), np.uint8)), np.kron(part[i], np.ones((2, 2), bool))
t0 = time.time(); o = rules.limit_regions(big, bp, AB, on=("IS",)); BR, EDGE = 8, 4; s = shape_of(o == IS); BR, EDGE = R.REGION_BRIDGE, 2
o1 = rules.limit_regions(u1[i], part[i], AB, on=("IS",))
print(f"   1024² 의 맵: IS {100 * s['share']:.2f}% · {s['regions']} 영역 · 가장자리 {s['edge_share']:.2f} · {time.time() - t0:.1f}초 · 512² 의 결과를 두 배로 늘인 것과 겹침 (IoU) {((o == IS) & (np.kron(o1, np.ones((2, 2), np.uint8)) == IS)).sum() / ((o == IS) | (np.kron(o1, np.ones((2, 2), np.uint8)) == IS)).sum():.3f}")
p2 = np.zeros((512, 512), bool); p2[40:470, 40:400] = True
m2 = np.zeros((512, 512), np.uint8); m2[480:500, 100:200] = IS
o2 = rules.limit_regions(m2, p2, AB, on=("IS",))
print(f"   부품 {100 * p2.mean():.0f}% 인 판: IS {100 * (o2 == IS).mean():.1f}% (빈 분말 칸 {100 * ((o2 == 0) & ~p2).mean():.1f}% 남음) — 닿는 데까지만")
res["edge_cases"] = {"big_map_share": s["share"], "crowded_plate_share": float((o2 == IS).mean())}

(OUT / "shape_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("\n저장:", OUT / "shape_check.json")

# ④ 시트
try:
    import matplotlib
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), 15)
except Exception:
    font = ImageFont.load_default()
TAG = "g4_s1234"
cols = [("real", "REAL label map"), (f"{TAG}/u12", "rules, shape off (grown in place)"), (f"{TAG}/u13", "rules + shape, size off (model's amount)"), (f"{TAG}/u123", "rules + size + shape (enters from a plate edge)")]
rows: list[int] = []
for k in IDS:
    amount = (kept[f"{TAG}/u12"] == k).reshape(N, -1).sum(1) * on_all[:, k - 1]
    rows += [int(i) for i in np.argsort(-amount) if amount[i] >= K and int(i) not in rows][:5]
T, CAP, PAD = 400, 40, 6


def legend(d, y):
    x = 8
    for key, text in [("powder", "powder"), ("part", "part")] + [(a, a) for a in AB]:
        d.rectangle([x, y + 2, x + 14, y + 16], fill=cfg.COLORS[key], outline=(0, 0, 0)); d.text((x + 20, y), text, fill=(70, 70, 70), font=font)
        x += 20 + int(d.textlength(text, font=font)) + 16


def cap_of(m, short=False):
    cap = []
    for a, k in zip(RULED, IDS):
        s = shape_of(m == k)
        if s and short:
            cap.append(f"{a} {100 * s['share']:.0f}% · {s['regions']} reg · {NAMES[s['main_edge']] if s['main_edge'] >= 0 else 'no edge'}")
        elif s:
            cap.append(f"{a} {100 * s['share']:.1f}% of bed · {s['regions']} region{'s' if s['regions'] > 1 else ''} · {'from ' + NAMES[s['main_edge']] if s['main_edge'] >= 0 else 'no edge'}")
    return "   ".join(cap)


sheet = Image.new("RGB", (PAD + len(cols) * (T + PAD), 60 + len(rows) * (T + CAP + PAD)), (255, 255, 255))
d = ImageDraw.Draw(sheet)
d.text((8, 6), "map_c8_s512 · guidance 4 · seed 1234 — rule U3 (shape): IS · PS enter from a plate edge with a curved front  (gen_label/rules)", fill=(0, 0, 0), font=font)
legend(d, 30)
for r, i in enumerate(rows):
    for c, (key, title) in enumerate(cols):
        x0, y0 = PAD + c * (T + PAD), 60 + r * (T + CAP + PAD)
        m = kept[key][i]
        d.text((x0 + 2, y0 + 2), title + (f"   [layout {i}]" if c == 0 else ""), fill=(0, 0, 0), font=font)
        d.text((x0 + 2, y0 + 20), cap_of(m), fill=(90, 90, 90), font=font)
        sheet.paste(Image.fromarray(render(m, part[i])).resize((T, T), Image.NEAREST), (x0, y0 + CAP))
sheet.save(OUT / "sheet_shape.png")
print("시트:", OUT / "sheet_shape.png", " 배치:", rows)

# 둘 다 켠 경우의 시트 (앞의 8 경우): 규칙 전 | 규칙 뒤
sel = both_maps[:: max(1, len(both_maps) // 8)][:8]
sheet = Image.new("RGB", (PAD + 4 * (T + PAD), 60 + ((len(sel) + 1) // 2) * (T + CAP + PAD)), (255, 255, 255))
d = ImageDraw.Draw(sheet)
d.text((8, 6), "IS and PS both on (IS of one map + PS of another, pasted on one layout): before | after the rules (size + shape)", fill=(0, 0, 0), font=font)
legend(d, 30)
for n, (i, j, m, out) in enumerate(sel):
    for c, (mm, title) in enumerate(((m, f"before  [IS of #{i} + PS of #{j}]"), (out, "after U1 + U2 + U3"))):
        x0, y0 = PAD + ((n % 2) * 2 + c) * (T + PAD), 60 + (n // 2) * (T + CAP + PAD)
        d.text((x0 + 2, y0 + 2), title, fill=(0, 0, 0), font=font); d.text((x0 + 2, y0 + 20), cap_of(mm, short=True), fill=(90, 90, 90), font=font)
        sheet.paste(Image.fromarray(render(mm, part[i])).resize((T, T), Image.NEAREST), (x0, y0 + CAP))
sheet.save(OUT / "sheet_shape_both.png")

# 사람 GT 의 본보기: IS · PS 가 큰 맵 12 장씩
G = 250
sheet = Image.new("RGB", (PAD + 6 * (G + PAD), 60 + 4 * (G + 22 + PAD)), (255, 255, 255))
d = ImageDraw.Draw(sheet)
d.text((8, 6), "human GT label maps — the 12 largest IS (top two rows) and PS (bottom two rows): what the shape rule imitates", fill=(0, 0, 0), font=font)
legend(d, 30)
for r, (a, k) in enumerate(zip(RULED, IDS)):
    n = (gt_cls == k).reshape(len(gt_cls), -1).sum(1)
    for j, i in enumerate(np.argsort(-n)[:12]):
        x0, y0 = PAD + (j % 6) * (G + PAD), 60 + (2 * r + j // 6) * (G + 22 + PAD)
        d.text((x0 + 2, y0 + 2), f"{a} {100 * n[i] / gt_cls[i].size:.0f}% of bed · {gt_data[i]}", fill=(0, 0, 0), font=font)
        sheet.paste(Image.fromarray(render(gt_cls[i], gt_part[i])).resize((G, G), Image.NEAREST), (x0, y0 + 22))
sheet.save(OUT / "sheet_shape_gt.png")
print("시트:", OUT / "sheet_shape_both.png", OUT / "sheet_shape_gt.png")
