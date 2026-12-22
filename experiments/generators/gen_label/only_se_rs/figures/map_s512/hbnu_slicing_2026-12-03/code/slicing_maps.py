"""HBNU 의 슬라이싱 이미지 (DIVA 의 슬라이싱 내보내기) 를 부품 배치로 넣어 결함 맵을 만든다 (짧은 점검 — 저장소 코드가 아니다).

슬라이싱 단면 → 시계 90° 회전 (HBNU 사진을 데이터셋으로 옮길 때와 같은 회전 — 리코팅 축이 가로가 된다)
            → 공정 PR-2-1363 의 사진 틀 (가로 1726 · 세로 1706) 에 놓는다 (그 공정의 라벨 세 장과 맞춰 구한 자리 — 겹침 IoU 0.89)
            → 512² 의 부품 배치 → 모델 → 결함 맵.  저장하는 라벨 맵은 1036² (pbf-2026.11 의 번호: 0 Powder · 1 Printed · 4 RS · 6 SE).

    cd 3DP_VPPM && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from DefSeg_AM.gen_labelmap import config_labelmap as cfg
from DefSeg_AM.gen_labelmap.data.label_pool import LabelPool
from DefSeg_AM.gen_labelmap.data.maps import MapBatcher, make_coords, reduce_frac, to_targets
from DefSeg_AM.gen_labelmap.models.diffusion import Diffusion, decode, sample_maps
from DefSeg_AM.gen_labelmap.sampling.draw import compose_label, cond_from_part, load_model, part_to_grid
from DefSeg_AM.gen_labelmap.sampling.sheet import COLORS, _font, nearest_overlap, render, train_defects

RUN = "map_s512"
SLICE_DIR = cfg.PROJECT_ROOT / "HBNU_Data" / "Slicing_Img" / "20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm"
OUT = Path(__file__).resolve().parent.parent   # 스크립트는 code/ 안에 있다 — 결과 · 입력은 그 위의 점검 폴더

LAYERS = [3, 60, 99, 115, 130, 159, 200, 250, 300, 340]      # 높이에 따라 단면이 바뀌는 구간을 고루 (1 – 93 같은 단면 · 94 – 125 커진다 · 126 – 281 작은 단면 · 282 – 줄어든다)
GUIDANCES = (8.0, 12.0)
NOISE_SEEDS = (42, 43)
SWITCH = (1, 1)                                               # RS · SE 를 둘 다 켠다 (보여 주려는 것이라 — 빈도대로 뽑지 않는다)

# 회전한 슬라이싱 틀 → PR-2-1363 의 사진 틀: 사진 화소 = 슬라이싱 화소 × (SX, SY) + (OX, OY).  그 공정의 라벨 115 · 130 · 159 층과 맞춰 구했다
FRAME_W, FRAME_H = 1726, 1706
SX, SY, OX, OY = 0.6254, 0.6107, 142.8, 40.3

# 같은 층의 사람 라벨이 있는 것 (참고용) — (풀의 key, 설명)
REAL = {
    3: ("PR-2-1367/0000003", "PR-2-1367 L3 - sibling build, held out"),
    99: ("PR-2-1367/0000099", "PR-2-1367 L99 - sibling build, held out"),
    115: ("PR-2-1363/0000115", "PR-2-1363 L115 - SAME build, in training set"),
    130: ("PR-2-1363/0000130", "PR-2-1363 L130 - SAME build, in training set"),
    159: ("PR-2-1363/0000159", "PR-2-1363 L159 - SAME build, in training set"),
}

device = torch.device("cuda")
model, info = load_model(cfg.ckpt_dir(RUN) / "last.pt", device)
size = info["model_cfg"]["size"]
pool = LabelPool(holdout=info["config"].get("holdout", cfg.DEFAULT_HOLDOUT), sources=info["config"].get("sources", list(cfg.GT_ROOTS)))
train_cls = MapBatcher(pool.frac, device, seed=0, size=size).all_classes()
tdef = train_defects(train_cls)
coords = make_coords(size, device)
diff = Diffusion(cfg.T_STEPS, device)


def place_slice(layer: int) -> np.ndarray:
    """슬라이싱 단면 → 사진 틀 (FRAME_H, FRAME_W) 의 부품 배치 (bool)."""
    sl = np.rot90(np.asarray(Image.open(SLICE_DIR / "slices" / f"layer_{layer:05d}.png")) > 127, -1)
    small = Image.fromarray(sl.astype(np.uint8) * 255).resize((int(round(sl.shape[1] * SX)), int(round(sl.shape[0] * SY))), Image.BOX)
    canvas = Image.new("L", (FRAME_W, FRAME_H), 0)
    canvas.paste(small, (int(round(OX)), int(round(OY))))
    return np.asarray(canvas) >= 128


def real_map(key: str):
    for layers, frac in ((pool.layers, pool.frac), (pool.held_layers, pool.held_frac)):
        for i, m in enumerate(layers):
            if m["key"] == key:
                t = to_targets(reduce_frac(torch.from_numpy(frac[i:i + 1]).to(device), size).float() / 255.0, coords)
                return t["cls"][0].cpu().numpy(), t["part"][0].cpu().numpy(), t["valid_b"][0].cpu().numpy()
    return None


def label_rgb(lab: np.ndarray) -> np.ndarray:
    img = np.empty(lab.shape + (3,), np.uint8)
    img[:] = COLORS["powder"]
    img[lab == cfg.PRINTED] = COLORS["part"]
    img[lab == cfg.RS] = COLORS["RS"]
    img[lab == cfg.SE] = COLORS["SE"]
    return img


# ── 부품 배치
parts_full = {n: place_slice(n) for n in LAYERS}                              # 사진 틀
grids = {n: part_to_grid(parts_full[n], size) for n in LAYERS}               # 512²
parts_out = {n: part_to_grid(parts_full[n], cfg.OUT_SIZE) for n in LAYERS}   # 1036²
cond = torch.cat([cond_from_part(grids[n], device) for n in LAYERS])
sw = torch.tensor([SWITCH] * len(LAYERS), dtype=torch.long, device=device)

# ── 그리기 (guidance 마다 같은 처음 잡음)
variants = [(g, s) for g in GUIDANCES for s in NOISE_SEEDS]
gens = {}
with torch.no_grad():
    for g, s in variants:
        gen = torch.Generator(device=device)
        gen.manual_seed(s)
        gens[(g, s)] = decode(sample_maps(model, diff, cond, sw, steps=cfg.SAMPLE_STEPS, guidance=g, generator=gen, amp=True))
near = {k: nearest_overlap(v, tdef) for k, v in gens.items()}

# ── 저장: 1036² 의 라벨 맵 (npz 하나 + 색을 입힌 PNG)
(OUT / "maps").mkdir(exist_ok=True)
arrays, records = {}, []
for r, n in enumerate(LAYERS):
    arrays[f"L{n:03d}_part"] = parts_out[n]
    for g, s in variants:
        dec = gens[(g, s)][r].cpu().numpy()
        lab = compose_label(dec, parts_out[n])
        name = f"L{n:03d}_g{g:g}_n{s}"
        arrays[name] = lab
        Image.fromarray(label_rgb(lab)).save(OUT / "maps" / f"{name}.png")
        iou, arg = float(near[(g, s)][0][r]), int(near[(g, s)][1][r])
        records.append({"layer": n, "guidance": g, "noise_seed": s, "file": f"maps/{name}.png",
                        "cells_512": {"RS": int((dec == 1).sum()), "SE": int((dec == 2).sum()), "part": int(grids[n].sum())},
                        "px_1036": {"RS": int((lab == cfg.RS).sum()), "SE": int((lab == cfg.SE).sum()), "Printed": int((lab == cfg.PRINTED).sum())},
                        "se_on_part_512": float(((dec == 2) & grids[n]).sum() / max((dec == 2).sum(), 1)),
                        "nearest_train": {"iou": None if not np.isfinite(iou) else round(iou, 3), "key": pool.layers[arg]["key"] if arg >= 0 else None}})
np.savez_compressed(OUT / "label_maps_1036.npz", **arrays)

# ── 시트 (다섯 줄씩 두 장)
f_big, f_mid, f_small = _font(24), _font(20), _font(16)
gap, top, colhead, rowhead, cap = 6, 76, 34, 30, 46
ncol = 2 + len(variants)
W = ncol * size + (ncol + 1) * gap
Hrow = rowhead + cap + size + 10


def sheet(rows: list[int], path: Path):
    im = Image.new("RGB", (W, top + colhead + len(rows) * Hrow), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((8, 6), f"{RUN}  step {info['step']}  EMA copy  DDIM {cfg.SAMPLE_STEPS} steps  -  part layout = HBNU slicing image (downskin_4 STL), switches RS=on SE=on", fill=(0, 0, 0), font=f_big)
    d.text((8, 40), "dark = powder   light gray = part   red = RS (recoater streaking)   cyan = SE (super-elevation)      "
                    "slice rotated 90 deg clockwise and placed in the camera frame of PR-2-1363 (recoater axis horizontal)", fill=(70, 70, 70), font=f_small)
    heads = ["part layout (slicing image)", "REAL label map (reference)"] + [f"generated: guidance {g:g}, noise {s}" for g, s in variants]
    for c, h in enumerate(heads):
        d.text((gap + c * (size + gap) + 2, top + 2), h, fill=(0, 0, 0), font=f_mid)
    for i, n in enumerate(rows):
        r = LAYERS.index(n)
        y = top + colhead + i * Hrow
        d.text((8, y + 2), f"slice layer {n}  (z = {(n - 0.5) * 0.04:.2f} mm)", fill=(0, 0, 120), font=f_mid)

        def paste(c, img, cap1="", cap2=""):
            x = gap + c * (size + gap)
            d.text((x + 2, y + rowhead + 2), cap1, fill=(60, 60, 60), font=f_small)
            d.text((x + 2, y + rowhead + 22), cap2, fill=(110, 110, 110), font=f_small)
            im.paste(Image.fromarray(img), (x, y + rowhead + cap))

        paste(0, render(np.zeros_like(grids[n], dtype=np.int64), grids[n], defects=False), f"part cells {int(grids[n].sum()):,}")
        ref = real_map(REAL[n][0]) if n in REAL else None
        if ref is not None:
            cls, part, valid = ref
            paste(1, render(cls, part, valid), f"RS {int(((cls == 1) & valid).sum()):,} cells   SE {int(((cls == 2) & valid).sum()):,} cells", REAL[n][1])
        else:
            paste(1, np.full((size, size, 3), 235, np.uint8), "no labelled layer at this height")
        for c, k in enumerate(variants):
            dec = gens[k][r].cpu().numpy()
            iou, arg = near[k][0][r], near[k][1][r]
            cap2 = f"nearest train map: IoU {iou:.2f} ({pool.layers[arg]['key']})" if np.isfinite(iou) else "nearest train map: - (almost no defect)"
            paste(2 + c, render(dec, grids[n]), f"RS {int((dec == 1).sum()):,} cells   SE {int((dec == 2).sum()):,} cells", cap2)
    im.save(path)
    print(path, im.size)


sheet(LAYERS[:5], OUT / "sheet_1_layers_003-130.png")
sheet(LAYERS[5:], OUT / "sheet_2_layers_159-340.png")
(OUT / "maps.json").write_text(json.dumps({
    "run": RUN, "step": info["step"], "weights": "ema", "ddim_steps": cfg.SAMPLE_STEPS, "switches": dict(zip(cfg.GEN_ABBRS, SWITCH)),
    "slicing": SLICE_DIR.name, "layers": LAYERS, "rotation": "np.rot90(slice, -1)  (90 deg clockwise)",
    "frame": {"process": "PR-2-1363", "width": FRAME_W, "height": FRAME_H, "sx": SX, "sy": SY, "ox": OX, "oy": OY,
              "note": "photo px = rotated slice px * (sx, sy) + (ox, oy); fitted to the labels of layers 115, 130, 159 (mean IoU 0.886)"},
    "maps": records}, indent=1, ensure_ascii=False))
for rec in records:
    nt = rec["nearest_train"]
    print(f"L{rec['layer']:3d} g{rec['guidance']:g} n{rec['noise_seed']}  RS {rec['cells_512']['RS']:5d}  SE {rec['cells_512']['SE']:5d}  SE on part {rec['se_on_part_512']:.2f}  nearest {nt['iou']} {nt['key']}")
