"""결함 생성 규칙 (`gen_label/rules`) 을 참고해 그린 맵과 그렇지 않은 맵을 견준다 (짧은 점검 — 저장소 코드가 아니다).

뺀 65 레이어의 배치 · 그 레이어의 스위치로, 같은 처음 잡음에서:
    off          규칙 없음 (지금까지의 그리기 — placement_check 의 맵과 같아야 한다)
    post         규칙 없이 그린 뒤 다듬기만 (자리 밖 지우기 · SP ↔ OM 다시 읽기 · RS 줄 잇기)
    post_side    + SE · OM 을 부품마다 뒤집어 같은 쪽으로 (D1)
    draw         그릴 때 자리의 규칙 (T1) 을 건다 + 다듬기
    draw_side    그릴 때 자리 + 다듬기 + 같은 쪽 — **규칙을 다 켠 것** (`draw_maps(use_rules=True, sides=…)` 와 같다)
쪽: 그 레이어의 진짜 맵이 "같은 쪽" 이면 그 방향, 아니면 사람 GT 의 표에서 같은 쪽인 레이어 하나의 방향 (이 점검에서는 모든 배치에 쪽을 준다).

(첫 시도 — 같은 쪽을 그릴 때 부품의 반대쪽 칸을 막는 방식 — 의 기록은 band_attempt.{log,json}: SE 의 양이 0.85 → 0.42 로 줄어 접었다.)

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>      (GPU 1대, 약 5분)
    … --sheet-only      저장해 둔 맵으로 시트만 다시 그린다
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from DefSeg_AM.experiments.generators.gen_label.all_8_defects import config_labelmap_c8 as cfg
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.label_pool import LabelPool
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.maps import make_coords, to_targets
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.models.diffusion import Diffusion, decode, sample_maps
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.sampling.draw import load_model
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.sampling.sheet import render
from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules
from DefSeg_AM.experiments.generators.gen_label.rules import defect_rules as R

RUN = "map_c8_s512"
OUT = Path(__file__).resolve().parent
PREV = OUT.parent / "placement_check_2026-12-13" / "maps_held65.npz"
AB = tuple(cfg.GEN_ABBRS)
K = cfg.MIN_SWITCH_CELLS
S8 = np.ones((3, 3), bool)
SHEET_ONLY = "--sheet-only" in sys.argv


def long_lines(rs: np.ndarray) -> int:
    """판 너비의 절반 (256 칸) 넘게 이어진 가로 줄의 개수 (placement_check 와 같은 정의)."""
    d = ndi.maximum_filter(rs.astype(np.uint8), size=(5, 1))
    return int(ndi.label(d.sum(1) >= 256)[1])


def parts_with(m: np.ndarray, part: np.ndarray, min_part: int = 40, min_def: int = 3):
    lab, n = ndi.label(part, S8)
    if n == 0:
        return None
    idx = np.arange(1, n + 1)
    keep = idx[ndi.sum(np.ones_like(lab), lab, idx) >= min_part]
    if len(keep) < 4:
        return None
    return float((ndi.sum(m, lab, keep) >= min_def).mean())


def stats(maps: np.ndarray, part: np.ndarray, real: np.ndarray, on: np.ndarray) -> dict:
    """맵 (N, S, S) → 결함마다의 수치. on (N, 8) = 그 레이어의 스위치."""
    N = len(maps)
    chk = [rules.check(maps[i], part[i], AB) for i in range(N)]
    out = {}
    for k, a in enumerate(AB):
        made = (maps == k + 1).reshape(N, -1).sum(1); true = (real == k + 1).reshape(N, -1).sum(1)
        o = on[:, k].astype(bool)
        has = made >= K
        rec = {"on_layers": int(o.sum()), "amount_ratio": float(made[o].sum() / max(true[o].sum(), 1)),
               "on_hit": float(has[o].mean()) if o.any() else None, "off_hit": float(has[~o].mean()) if (~o).any() else None,
               "off_region_share": float(sum(c[a]["off_region"] for c in chk if a in c) / max(made.sum(), 1))}
        pcs, big = [], []
        for i in np.nonzero(o & has)[0]:
            lab, n = ndi.label(maps[i] == k + 1, S8)
            sz = np.bincount(lab.ravel())[1:]
            pcs.append(n); big.append(sz.max() / sz.sum())
        rec["pieces_median"] = float(np.median(pcs)) if pcs else None
        rec["largest_share_median"] = float(np.median(big)) if big else None
        if a == "RS":
            sel = [chk[i]["RS"] for i in np.nonzero(o & has)[0]]
            rec["len_median_by_cells"] = float(np.median([s["len_median_by_cells"] for s in sel])) if sel else None
            rec["long_lines_mean"] = float(np.mean([long_lines(maps[i] == k + 1) for i in np.nonzero(o)[0]]))
            rec["not_line_share"] = float(sum(s["not_line_cells"] for s in sel) / max(sum(s["cells"] for s in sel), 1))
        if R.RULES[a].same_side:
            ag = [chk[i][a]["side"]["agree"] for i in np.nonzero(o & has)[0] if chk[i][a]["side"] is not None]
            pw = [p for p in (parts_with(maps[i] == k + 1, part[i]) for i in np.nonzero(o & has)[0]) if p is not None]
            rec.update({"side_layers": len(ag), "side_agree_median": float(np.median(ag)) if ag else None,
                        "side_agree_share_over_0.8": float(np.mean(np.array(ag) > 0.8)) if ag else None,
                        "parts_with_median": float(np.median(pw)) if pw else None})
        out[a] = rec
    return out


def line(tag: str, st: dict) -> str:
    f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
    return (f"{tag:<22} 양(진짜=1) " + " ".join(f"{a} {f(st[a]['amount_ratio'])}" for a in AB) +
            f"\n{'':<22} 쪽 일치 SE {f(st['SE']['side_agree_median'])} ({f(st['SE']['side_agree_share_over_0.8'])} >0.8, 부품 {f(st['SE']['parts_with_median'])})"
            f" · OM {f(st['OM']['side_agree_median'])} ({f(st['OM']['side_agree_share_over_0.8'])}, 부품 {f(st['OM']['parts_with_median'])})"
            f"  |  RS 조각 {f(st['RS']['pieces_median'], 0)} · 길이 {f(st['RS']['len_median_by_cells'], 0)} · 긴 줄 {f(st['RS']['long_lines_mean'], 1)}"
            f"  |  조각 IS {f(st['IS']['pieces_median'], 0)} PS {f(st['PS']['pieces_median'], 0)}"
            f"\n{'':<22} 자리 밖 " + " ".join(f"{a} {f(st[a]['off_region_share'], 3)}" for a in AB) +
            "  |  끈 결함이 나온 비율 " + " ".join(f"{a} {f(st[a]['off_hit'])}" for a in AB))


# ── 자료 ──
prev = np.load(PREV)
hd_cls, hd_part = prev["real"], prev["part"].astype(bool)
N = len(hd_cls)
on = np.stack([(hd_cls == k + 1).reshape(N, -1).sum(1) >= K for k in range(len(AB))], axis=1)

# 배치마다의 쪽
rng = np.random.default_rng(20261213)
same = [x for x in rules.side_table() if x["agree"] > R.SIDE_AGREE_MIN]
sides, side_from = [], []
for i in range(N):
    got = None
    for a in ("SE", "OM"):
        sa = rules.side_agreement(hd_cls[i] == AB.index(a) + 1, hd_part[i])
        if sa is not None and sa["agree"] > R.SIDE_AGREE_MIN:
            got = (sa["deg"], f"real {a}"); break
    if got is None:
        got = (float(same[int(rng.integers(0, len(same)))]["deg"]), "table")
    sides.append(got[0]); side_from.append(got[1])

res = {"run": RUN, "layers": N, "rules": {k: getattr(R, k) for k in ("REGION_MARGIN", "LINE_JOIN_GAP", "LINE_MIN_LEN", "LINE_MIN_ASPECT", "SIDE_MIN_CELLS", "SIDE_MIN_OFFSET",
                                                                    "SIDE_AXIS_MIN", "SIDE_AXIS_OFFSET", "SIDE_AGREE_MIN")},
       "side_from": {s: side_from.count(s) for s in sorted(set(side_from))}, "variants": {}}
maps: dict[str, np.ndarray] = {}

if not SHEET_ONLY:
    device = torch.device("cuda")
    model, info = load_model(cfg.ckpt_dir(RUN) / "last.pt", device)
    pool = LabelPool(holdout="f0", sources=info["config"].get("sources", list(cfg.DATA_NAMES)), dscnn_classes=info["config"].get("dscnn_classes"))
    coords = make_coords(cfg.MAP_SIZE, device)
    diff = Diffusion(cfg.T_STEPS, device)

    sw_on = [tuple(a for a, v in zip(AB, on[i]) if v) for i in range(N)]

    def draw(g: float, seed: int, region: bool = False) -> np.ndarray:
        gen = torch.Generator(device=device); gen.manual_seed(seed)
        out = []
        for i in range(0, N, 8):
            t = to_targets(torch.from_numpy(pool.held_frac[i:i + 8]).to(device).float() / 255.0, coords)
            al = torch.from_numpy(np.stack([rules.allowed_masks(hd_part[j], AB) for j in range(i, min(i + 8, N))])).to(device) if region else None
            m = decode(sample_maps(model, diff, t["cond"], t["sw"], steps=cfg.SAMPLE_STEPS, guidance=g, generator=gen, amp=True, allowed=al))
            out.append(torch.where(t["valid_b"], m, torch.zeros_like(m)).cpu().numpy().astype(np.uint8))
        return np.concatenate(out)

    def refine_all(m: np.ndarray, side: bool) -> np.ndarray:
        return np.stack([rules.refine(m[i], hd_part[i], AB, side_deg=sides[i] if side else None, relabel_to=sw_on[i]) for i in range(N)])

    def add(tag: str, m: np.ndarray):
        maps[tag] = m
        res["variants"][tag] = stats(m, hd_part, hd_cls, on)
        print(line(tag, res["variants"][tag]), flush=True)

    res["variants"]["real"] = stats(hd_cls, hd_part, hd_cls, on)
    print(line("real", res["variants"]["real"]), flush=True)
    for g, seed in ((4.0, 1234), (4.0, 2345), (2.0, 1234)):
        t0 = time.time()
        tag = f"g{g:g}_s{seed}"
        off = draw(g, seed)
        same_as_before = bool((off == prev[tag]).all()) if tag in prev.files else None
        res.setdefault("off_equals_placement_check", {})[tag] = same_as_before
        print(f"── guidance {g:g} · seed {seed} ──  규칙 없는 그리기가 전과 같은가: {same_as_before}", flush=True)
        add(f"{tag}/off", off)
        add(f"{tag}/post", refine_all(off, side=False))
        add(f"{tag}/post_side", refine_all(off, side=True))
        raw = draw(g, seed, region=True)
        add(f"{tag}/draw_raw", raw)
        add(f"{tag}/draw", refine_all(raw, side=False))
        add(f"{tag}/draw_side", refine_all(raw, side=True))
        print(f"   ({time.time() - t0:.0f}초)", flush=True)
    np.savez_compressed(OUT / "maps_rules.npz", real=hd_cls, part=hd_part, sides=np.array(sides), **{k.replace("/", "__"): v for k, v in maps.items()})
    (OUT / "rules_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("저장:", OUT / "rules_check.json")
else:
    z = np.load(OUT / "maps_rules.npz")
    maps = {k.replace("__", "/"): z[k] for k in z.files if "__" in k}

# ── 시트: 진짜 | 규칙 없음 | 다듬기만 | 그릴 때 자리 | 그릴 때 자리 + 같은 쪽 ──
TAG = "g4_s1234"
cols = [("real", "REAL label map"), (f"{TAG}/off", "no rules"), (f"{TAG}/draw", "rules: region + RS lines"), (f"{TAG}/draw_side", "rules: all (+ same side)")]
maps["real"] = hd_cls


def score(i: int) -> float:                                        # 규칙이 보이는 배치부터: SE · OM 이 여러 부품에 있고 RS · 분말 결함이 있는 것
    s = sum(on[i, AB.index(a)] for a in ("SE", "OM", "RS", "IS", "PS", "SP"))
    return s + (2 if side_from[i].startswith("real") else 0)


rows = sorted(range(N), key=lambda i: (-score(i), i))[:10]
T, CAP, PAD = 400, 40, 6
try:
    import matplotlib
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), 15)
except Exception:
    font = ImageFont.load_default()
sheet = Image.new("RGB", (PAD + len(cols) * (T + PAD), 60 + len(rows) * (T + CAP + PAD)), (255, 255, 255))
d = ImageDraw.Draw(sheet)
d.text((8, 6), f"{RUN} · guidance 4 · seed 1234 · same starting noise in every column — defect-generation rules (gen_label/rules)", fill=(0, 0, 0), font=font)
x = 8
for key, text in [("powder", "powder"), ("part", "part")] + [(a, a) for a in AB]:
    d.rectangle([x, 32, x + 14, 46], fill=cfg.COLORS[key], outline=(0, 0, 0)); d.text((x + 20, 30), text, fill=(70, 70, 70), font=font)
    x += 20 + int(d.textlength(text, font=font)) + 16
for r, i in enumerate(rows):
    for c, (key, title) in enumerate(cols):
        x0, y0 = PAD + c * (T + PAD), 60 + r * (T + CAP + PAD)
        cap2 = "on: " + " ".join(a for a, v in zip(AB, on[i]) if v) if c == 0 else (f"side {sides[i]:+.0f}° ({side_from[i]})" if c == len(cols) - 1 else "")
        d.text((x0 + 2, y0 + 2), title if r == 0 else title.split(" (")[0], fill=(0, 0, 0), font=font)
        d.text((x0 + 2, y0 + 20), cap2, fill=(90, 90, 90), font=font)
        sheet.paste(Image.fromarray(render(maps[key][i], hd_part[i])).resize((T, T), Image.NEAREST), (x0, y0 + CAP))
sheet.save(OUT / "sheet_rules.png")
print("시트:", OUT / "sheet_rules.png", " 배치:", rows)
