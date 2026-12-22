"""`fill_w256_cond_gtall` — 진짜 화소 없이 (frame=False) 판 전체를 그려 본다: 라벨 맵 + 장비 · 밝기 입력만 주고 그린 사진을 그 레이어의 진짜 사진과 견준다 (짧은 점검 — 저장소 코드가 아니다).

이 모델은 사람 GT 324 레이어를 전부 배웠다 (holdout=gt_all) — 아래의 GT 레이어는 **학습에서 본 것** 이다. 재는 것은 "본 적 없는 레이어에서의 성능" 이 아니라
"가장자리의 진짜 화소 없이도 그 장비 · 그 밝기의 사진을 그리는가" 다.

    cd 3DP_VPPM && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from DefSeg_AM.gen_photo import config_genaug as cfg
from DefSeg_AM.gen_photo.data.canvas_pool import CanvasPool
from DefSeg_AM.gen_photo.data.gt_pool import GTPool
from DefSeg_AM.gen_photo.sampling.fill import load_generator
from DefSeg_AM.gen_photo.sampling.preview import cad_label
from DefSeg_AM.gen_photo.synth.layer import draw_layers
from DefSeg_AM.gen_labelmap.sampling.sheet import _font

RUN = "fill_w256_cond_gtall"
OUT = Path(__file__).resolve().parent
SLICE_MAPS = OUT.parents[2] / "gen_labelmap" / "map_s512" / "hbnu_slicing_2026-12-03" / "label_maps_1036.npz"      # figures/gen_labelmap/…
S = cfg.IMG_SIZE
SEEDS = (2000, 3000)                                          # 레이어마다 두 번 그린다 (처음 잡음만 다르다)
PAL = np.array([(35, 35, 35), (170, 170, 170), (236, 112, 164), (150, 90, 220), (226, 54, 54), (240, 200, 40), (20, 190, 220),
                (240, 20, 230), (24, 160, 90), (245, 130, 20), (72, 48, 110)], np.uint8)       # Pow Prt IS PS RS RH SE SP OM DB 모름

device = torch.device("cuda")
model, diff, ck = load_generator(cfg.ckpt_dir(RUN) / "last.pt", device)
sources = list(ck["config"]["sources"])
print(f"{RUN} step {ck.get('step')}  장비 표: {sources}", flush=True)

t0 = time.time()
gt = GTPool(holdout="gt_all")
print(f"사람 GT {len(gt.keys)} 레이어 읽음 ({time.time() - t0:.0f}초)", flush=True)

# ── 그릴 레이어를 고른다
items = []                                                    # dict(name, kind, label, real0, real1, source, bright)


def add_gt(j: int, kind: str):
    lab = np.where(gt.ann[j] < 0, cfg.UNKNOWN, gt.ann[j]).astype(np.uint8)
    items.append({"name": f"{gt.source_names[j]}  {gt.keys[j]}", "kind": kind, "label": lab, "real0": gt.i0[j], "real1": gt.i1[j],
                  "source": sources.index(gt.source_names[j]), "bright": (float(gt.bright[j, 0]), float(gt.bright[j, 1]))})


names = np.array(gt.source_names)
mc2 = np.flatnonzero(names == "hbnu_mc2")
order = mc2[np.argsort(gt.bright[mc2, 0])]
for q in (0.02, 0.35, 0.65, 0.98):                            # HBNU 장비 2 번 — 어두운 공정부터 밝은 공정까지 넷
    add_gt(int(order[int(q * (len(order) - 1))]), "gt_hbnu")
pr1363 = [j for j, k in enumerate(gt.keys) if k.startswith("PR-2-1363/")]
for j in pr1363:
    add_gt(j, "gt_hbnu")
for s in sources:                                             # 그 밖의 장비 — 밝기가 가운데인 레이어 하나씩
    if s == "hbnu_mc2" or s.startswith(cfg.ORNL_SOURCE_PREFIX):
        continue
    js = np.flatnonzero(names == s)
    add_gt(int(js[np.argsort(gt.bright[js, 0])[len(js) // 2]]), "gt_hbnu" if s.startswith("hbnu") else "gt_legacy")

canvas = CanvasPool(("B3", "B4", "B5"))
for b in ("B3", "B4", "B5"):                                  # ORNL — 라벨 맵은 CAD (부품 = Printed, 밖 = Powder, 경계 = 모름)
    row = 300
    i0, i1, part = canvas.crop(b, row, 0, 0, S, S)
    items.append({"name": f"{cfg.ORNL_SOURCE_PREFIX}{b}  L{int(canvas.orig_layers[b][row])} (CAD layout)", "kind": "ornl", "label": cad_label(part),
                  "real0": i0, "real1": i1, "source": sources.index(cfg.ORNL_SOURCE_PREFIX + b), "bright": canvas.bright(b, row)})

maps = np.load(SLICE_MAPS)                                    # 슬라이싱 단면으로 만든 라벨 맵 (진짜 사진이 없는 배치) — 장비 hbnu_mc2, 밝기는 같은 공정 PR-2-1363 의 가까운 층에서
real_layer = {int(gt.keys[j].split("/")[1]): j for j in pr1363}
for n in (60, 115, 130, 159, 250):
    j = real_layer[min(real_layer, key=lambda k: abs(k - n))]
    items.append({"name": f"slicing layer {n} (generated RS · SE map)  bright from {gt.keys[j]}", "kind": "slicing", "label": maps[f"L{n:03d}_g8_n42"].astype(np.uint8),
                  "real0": gt.i0[j], "real1": gt.i1[j], "source": sources.index("hbnu_mc2"), "bright": (float(gt.bright[j, 0]), float(gt.bright[j, 1]))})
print(f"그릴 레이어 {len(items)} 장 × seed {len(SEEDS)}", flush=True)

# ── 그린다
labels = np.stack([it["label"] for it in items])
src = np.array([it["source"] for it in items], np.int64)
bri = np.array([it["bright"] for it in items], np.float32) / 255.0
gen = np.zeros((len(SEEDS), len(items), 2, S, S), np.uint8)
for si, seed in enumerate(SEEDS):
    for i in range(0, len(items), 8):
        t0 = time.time()
        sl = slice(i, i + 8)
        gen[si, sl] = draw_layers(model, diff, None, None, labels[sl], seeds=[seed + k for k in range(i, min(i + 8, len(items)))],
                                  frame=False, source=src[sl], bright=bri[sl])
        print(f"seed {seed}  레이어 {i}–{min(i + 8, len(items)) - 1}  {time.time() - t0:.0f}초", flush=True)


# ── 잰다
def grain(img: np.ndarray, m: np.ndarray) -> float:
    a = img.astype(np.float32)
    return float((a - ndimage.gaussian_filter(a, 2.0))[m].std())


def blocks(img: np.ndarray, m: np.ndarray) -> float:
    """판을 4 × 4 로 나눠 분말의 중앙값을 재고 가장 밝은 칸 − 가장 어두운 칸 (얼룩 · 밝기의 흐름)."""
    v, h = [], S // 4
    for y in range(4):
        for x in range(4):
            mm = m[y * h:(y + 1) * h, x * h:(x + 1) * h]
            if mm.sum() >= 3000:
                v.append(np.median(img[y * h:(y + 1) * h, x * h:(x + 1) * h][mm]))
    return float(max(v) - min(v)) if len(v) >= 4 else float("nan")


recs = []
for i, it in enumerate(items):
    lab = it["label"]
    pow_m = ndimage.binary_erosion(lab == cfg.POWDER, iterations=5)
    prt_m = ndimage.binary_erosion(lab == cfg.PRINTED, iterations=3)
    r = {"name": it["name"], "kind": it["kind"], "source": sources[it["source"]], "bright_in": [round(float(b), 1) for b in it["bright"]],
         "powder_px": int(pow_m.sum()), "printed_px": int(prt_m.sum()), "real": {}, "gen": []}
    for v, real in enumerate((it["real0"], it["real1"])):
        r["real"][f"v{v}"] = {"median": float(np.median(real)), "powder": float(np.median(real[pow_m])) if pow_m.sum() > 500 else None,
                              "printed": float(np.median(real[prt_m])) if prt_m.sum() > 500 else None,
                              "grain": grain(real, pow_m) if pow_m.sum() > 500 else None, "blocks": blocks(real, pow_m)}
    for si in range(len(SEEDS)):
        g = {}
        for v in (0, 1):
            a = gen[si, i, v]
            g[f"v{v}"] = {"median": float(np.median(a)), "powder": float(np.median(a[pow_m])) if pow_m.sum() > 500 else None,
                          "printed": float(np.median(a[prt_m])) if prt_m.sum() > 500 else None,
                          "grain": grain(a, pow_m) if pow_m.sum() > 500 else None, "blocks": blocks(a, pow_m)}
        r["gen"].append(g)
    recs.append(r)
(OUT / "noframe_check.json").write_text(json.dumps({"run": RUN, "step": ck.get("step"), "seeds": SEEDS, "layers": recs}, indent=1, ensure_ascii=False))
np.savez_compressed(OUT / "generated_seed2000.npz", **{f"{i:02d}": gen[0, i] for i in range(len(items))})

f1 = lambda x: "  –" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:3.0f}"
print("\n레이어마다: 넣은 밝기 (v0/v1) → 그린 사진의 중앙값 (seed 둘)  |  분말 진짜 → 그린 것  |  부품 진짜 → 그린 것  (v0 = 녹인 뒤 · v1 = 도포 뒤)")
for r in recs:
    g = r["gen"]
    print(f"{r['name'][:62]:62s} 밝기 {r['bright_in'][0]:5.1f}/{r['bright_in'][1]:5.1f} → "
          f"{g[0]['v0']['median']:3.0f},{g[1]['v0']['median']:3.0f} / {g[0]['v1']['median']:3.0f},{g[1]['v1']['median']:3.0f}"
          f"  | 분말 v0 {f1(r['real']['v0']['powder'])} → {f1(g[0]['v0']['powder'])},{f1(g[1]['v0']['powder'])}  v1 {f1(r['real']['v1']['powder'])} → {f1(g[0]['v1']['powder'])},{f1(g[1]['v1']['powder'])}"
          f"  | 부품 v0 {f1(r['real']['v0']['printed'])} → {f1(g[0]['v0']['printed'])},{f1(g[1]['v0']['printed'])}  v1 {f1(r['real']['v1']['printed'])} → {f1(g[0]['v1']['printed'])},{f1(g[1]['v1']['printed'])}")

# ── 시트: 한 줄 = 레이어, 열 = 라벨 맵 · 그린 사진 둘 (seed 2000) · 진짜 사진 둘. 줄마다 그린 것과 진짜에 같은 배율을 건다
T = S // 3
f_big, f_mid, f_small = _font(22), _font(18), _font(15)
gap, top, colhead, rowhead = 6, 70, 30, 28
W = 5 * T + 6 * gap
Hrow = rowhead + T + 8


def tile(a: np.ndarray, gain: float = 1.0) -> Image.Image:
    if a.ndim == 2:
        a = np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        return Image.fromarray(a).resize((T, T), Image.BILINEAR)
    return Image.fromarray(a).resize((T, T), Image.NEAREST)


def sheet(rows: list[int], path: Path, title: str):
    im = Image.new("RGB", (W, top + colhead + len(rows) * Hrow), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((8, 6), f"photo model {RUN} (step {ck.get('step')}, EMA) - whole plate drawn with NO real pixels (frame=False): label map + machine + brightness inputs only.  {title}", fill=(0, 0, 0), font=f_big)
    d.text((8, 38), "label map: dark = powder, gray = part, pink IS, purple PS, red RS, yellow RH, cyan SE, magenta SP, green OM, orange DB, violet = unlabeled.   "
                    "each row: the same display gain for generated and real (gain in the row title).  visible 0 = after melting, visible 1 = after recoating", fill=(70, 70, 70), font=f_small)
    for c, h in enumerate(["label map (input)", "GENERATED - visible 0", "GENERATED - visible 1", "REAL - visible 0", "REAL - visible 1"]):
        d.text((gap + c * (T + gap) + 2, top + 2), h, fill=(0, 0, 0), font=f_mid)
    for k, i in enumerate(rows):
        it, r = items[i], recs[i]
        gain = float(np.clip(110.0 / max(np.mean(it["bright"]), 8.0), 1.0, 6.0))
        y = top + colhead + k * Hrow
        note = "  (REAL = nearest real layer of the same build, not this layout's photo)" if it["kind"] == "slicing" and not any(f"/{n:07d}" in it["name"] and f"layer {n} " in it["name"] for n in (115, 130, 159)) else ""
        d.text((8, y + 2), f"{it['name']}    brightness input {it['bright'][0]:.0f}/{it['bright'][1]:.0f}  ->  generated median {r['gen'][0]['v0']['median']:.0f}/{r['gen'][0]['v1']['median']:.0f}"
                           f"    display gain x{gain:.1f}{note}", fill=(0, 0, 120), font=f_mid)
        for c, a in enumerate([PAL[it["label"]], gen[0, i, 0], gen[0, i, 1], it["real0"], it["real1"]]):
            im.paste(tile(a, gain), (gap + c * (T + gap), y + rowhead))
    im.save(path)
    print(path.name, im.size, flush=True)


kinds = {"gt_hbnu": "HBNU GT layers (seen in training)", "gt_legacy": "legacy GT layers, one per machine (seen in training)",
         "ornl": "ORNL builds (CAD layout)", "slicing": "HBNU slicing layouts (no real photo of this layout exists)"}
for kind, title in kinds.items():
    rows = [i for i, it in enumerate(items) if it["kind"] == kind]
    for p in range(0, len(rows), 5):
        sheet(rows[p:p + 5], OUT / f"sheet_{kind}_{p // 5 + 1}.png", title)
