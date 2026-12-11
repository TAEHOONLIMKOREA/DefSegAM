"""`noframe_check.py` 에서 밝기가 어긋난 레이어를 guidance 를 낮춰 다시 그려 본다 (짧은 점검 — 저장소 코드가 아니다).

guidance 는 라벨 맵에만 걸린다 (장비 · 밝기 입력은 두 예측에 똑같이 들어간다). 가장자리의 진짜 화소가 없을 때 guidance 2 가 부품 · 분말의 밝기를 밀어내는지 본다.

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
from DefSeg_AM.gen_photo.data.gt_pool import GTPool
from DefSeg_AM.gen_photo.sampling.fill import load_generator
from DefSeg_AM.gen_photo.synth.layer import draw_layers
from DefSeg_AM.gen_labelmap.sampling.sheet import _font

RUN = "fill_w256_cond_gtall"
OUT = Path(__file__).resolve().parent
KEYS = ["PR-2-1352/0001510", "PR-2-994/0000081", "PR-2-1363/0000115", "PR-2-1363/0000130", "PR-2-570/0000259",
        "v2022_BJ_H13/0000005", "v2022_Maraging/0000011", "v2021_BJ/0000019"]
GUIDES = (1.0, 1.5)
S = cfg.IMG_SIZE

device = torch.device("cuda")
model, diff, ck = load_generator(cfg.ckpt_dir(RUN) / "last.pt", device)
sources = list(ck["config"]["sources"])
gt = GTPool(holdout="gt_all")
J = [gt.keys.index(k) for k in KEYS]
labels = np.stack([np.where(gt.ann[j] < 0, cfg.UNKNOWN, gt.ann[j]).astype(np.uint8) for j in J])
src = np.array([sources.index(gt.source_names[j]) for j in J], np.int64)
bri = gt.bright[J] / 255.0

before = {r["name"].split()[-1]: r for r in json.loads((OUT / "noframe_check.json").read_text())["layers"] if r["kind"].startswith("gt")}
gen = {}
for g in GUIDES:
    t0 = time.time()
    gen[g] = draw_layers(model, diff, None, None, labels, seeds=[2000 + i for i in range(len(J))], guidance=g, frame=False, source=src, bright=bri)
    print(f"guidance {g:g}: {len(J)} 장 {time.time() - t0:.0f}초", flush=True)

f1 = lambda x: "  –" if x is None else f"{x:3.0f}"
out = []
print("\n분말 · 부품의 중앙값 (v0 녹인 뒤 / v1 도포 뒤):  진짜  |  guidance 2 (noframe_check, seed 2000)  |  " + "  |  ".join(f"guidance {g:g}" for g in GUIDES))
for i, j in enumerate(J):
    lab = labels[i]
    pm = ndimage.binary_erosion(lab == cfg.POWDER, iterations=5)
    qm = ndimage.binary_erosion(lab == cfg.PRINTED, iterations=3)
    med = lambda a, m: float(np.median(a[m])) if m.sum() > 500 else None
    b = before[KEYS[i]]
    rec = {"key": KEYS[i], "bright_in": [float(v) for v in gt.bright[j]],
           "real": {"powder": [med(gt.i0[j], pm), med(gt.i1[j], pm)], "printed": [med(gt.i0[j], qm), med(gt.i1[j], qm)]},
           "g2": {"powder": [b["gen"][0]["v0"]["powder"], b["gen"][0]["v1"]["powder"]], "printed": [b["gen"][0]["v0"]["printed"], b["gen"][0]["v1"]["printed"]]}}
    for g in GUIDES:
        rec[f"g{g:g}"] = {"powder": [med(gen[g][i, 0], pm), med(gen[g][i, 1], pm)], "printed": [med(gen[g][i, 0], qm), med(gen[g][i, 1], qm)]}
    out.append(rec)
    cell = lambda d: f"분말 {f1(d['powder'][0])}/{f1(d['powder'][1])} 부품 {f1(d['printed'][0])}/{f1(d['printed'][1])}"
    print(f"{KEYS[i]:24s} {cell(rec['real'])}  |  {cell(rec['g2'])}  |  " + "  |  ".join(cell(rec[f'g{g:g}']) for g in GUIDES))
(OUT / "guidance_test.json").write_text(json.dumps({"run": RUN, "guidance": GUIDES, "layers": out}, indent=1, ensure_ascii=False))

# 시트: 줄 = 레이어, 열 = guidance 1 의 사진 둘 · guidance 1.5 의 사진 둘 · 진짜 사진 둘 (줄마다 같은 배율)
T = S // 4
f_big, f_mid = _font(20), _font(16)
gap, top, colhead, rowhead = 6, 44, 26, 24
cols = [f"g{g:g} - visible {v}" for g in GUIDES for v in (0, 1)] + ["REAL - visible 0", "REAL - visible 1"]
W = len(cols) * T + (len(cols) + 1) * gap
im = Image.new("RGB", (W, top + colhead + len(J) * (rowhead + T + 6)), (255, 255, 255))
d = ImageDraw.Draw(im)
d.text((8, 8), f"{RUN} - whole plate, no real pixels, lower guidance (default is 2). same display gain for generated and real in each row", fill=(0, 0, 0), font=f_big)
for c, h in enumerate(cols):
    d.text((gap + c * (T + gap) + 2, top + 2), h, fill=(0, 0, 0), font=f_mid)
for i, j in enumerate(J):
    gain = float(np.clip(110.0 / max(float(gt.bright[j].mean()), 8.0), 1.0, 6.0))
    y = top + colhead + i * (rowhead + T + 6)
    d.text((8, y + 2), f"{gt.source_names[j]}  {KEYS[i]}   brightness input {gt.bright[j, 0]:.0f}/{gt.bright[j, 1]:.0f}   display gain x{gain:.1f}", fill=(0, 0, 120), font=f_mid)
    tiles = [gen[g][i, v] for g in GUIDES for v in (0, 1)] + [gt.i0[j], gt.i1[j]]
    for c, a in enumerate(tiles):
        a = np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        im.paste(Image.fromarray(a).resize((T, T), Image.BILINEAR), (gap + c * (T + gap), y + rowhead))
im.save(OUT / "sheet_guidance_test.png")
print("sheet_guidance_test.png", im.size)
