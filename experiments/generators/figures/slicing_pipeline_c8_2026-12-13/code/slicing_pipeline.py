"""HBNU 슬라이싱 단면 → 결함 맵 → 사진 두 장 — 생성 모델 둘을 이어 돌려 본다 (짧은 점검 — 저장소 코드가 아니다. 2026-12-13, 사용자 요청).

모델 둘을 함께 쓴 것이라 어느 한 모델의 폴더가 아니라 `experiments/generators/figures/` 에 둔다 (처음에는 사진 모델의 그림 폴더에 만들었다가 그날 옮겼다 — 사용자 요청).

  ① `Data/HBNU/Slicing_Img/…` 의 단면 367 장에서 무작위로 다섯 장을 고른다 (PICK_SEED)
  ② 단면 → 시계 90° 회전 → 공정 PR-2-1363 의 사진 틀에 놓는다 (CLAUDE.md §2 의 자리 — 리코팅 축이 가로)
  ③ `gen_label/all_8_defects` 의 `map_c8_s512` : 부품 배치 + 스위치 → 결함 여덟 종류의 맵 (512²) → 1036² 의 라벨 맵 (pbf-2026.11 의 번호)
     스위치 (넣을 결함의 조합) 는 HBNU 사람 GT 의 학습 레이어에서 무작위로 뽑는다 — 결함이 하나도 없는 조합이 나오면 다시 뽑는다
  ④ `gen_photo/ornl_hbnu_gt` 의 `fill_w256_cond_gtall` : 라벨 맵 + 장비 (hbnu_mc2) + 밝기 → 사진 두 장 (1036², 진짜 화소 없이 판 전체 — frame=False)
     밝기 입력은 같은 공정 PR-2-1363 의 가까운 층 (115 · 130 · 159) 의 사진 중앙값
  ⑤ 한 장의 시트 — 레이어마다 [단면 · 결함 맵 · 사진 둘] 과, 결함이 가장 많이 모인 280 px 창을 2 배로 키운 것 [결함 맵 · 사진 둘]

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>            # 그린다 + 시트
    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일> --sheet-only                       # 저장해 둔 것으로 시트만 다시
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from DefSeg_AM.experiments.generators.gen_label.all_8_defects import config_labelmap_c8 as lcfg
from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt import config_photo_hbnu as pcfg

OUT = Path(__file__).resolve().parent.parent   # 스크립트는 code/ 안에 있다 — 결과 · 입력은 그 위의 점검 폴더
SLICE_DIR = lcfg.PROJECT_ROOT / "Data" / "HBNU" / "Slicing_Img" / "20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm"
BRIGHT_JSON = pcfg.FIGURE_DIR / "fill_w256_cond_gtall" / "code" / "noframe_check_2026-12-04" / "noframe_check.json"      # PR-2-1363 의 층별 밝기 (사진 두 장의 중앙값)

MAP_RUN, PHOTO_RUN = "map_c8_s512", "fill_w256_cond_gtall"
N_PICK, PICK_SEED = 5, 20261213
MAP_GUIDANCE, MAP_NOISE_SEED = 4.0, 42           # 결함 맵의 guidance — 2026-12-04 의 점검에서 양이 가장 고르게 맞은 값 (사용자의 확정 전)
PHOTO_GUIDANCES = (1.0, 2.0)                     # 사진의 guidance — 2 = 기본값, 1 = 가장자리 없이 그릴 때 HBNU 의 부품 밝기가 진짜에 더 가까웠던 값
PHOTO_SEED = 2000
SOURCE = "hbnu_mc2"

# 회전한 슬라이싱 틀 → PR-2-1363 의 사진 틀: 사진 화소 = 슬라이싱 화소 × (SX, SY) + (OX, OY)
FRAME_W, FRAME_H = 1726, 1706
SX, SY, OX, OY = 0.6254, 0.6107, 142.8, 40.3

AB = lcfg.CLASS_ABBRS                            # ['Pow', 'Prt', 'IS', 'PS', 'RS', 'RH', 'SE', 'SP', 'OM', 'DB'] — pbf-2026.11 의 번호 순
PAL = np.array([lcfg.COLORS["powder"], lcfg.COLORS["part"]] + [lcfg.COLORS[a] for a in AB[2:]], np.uint8)


def place_slice(layer: int) -> np.ndarray:
    """슬라이싱 단면 → 사진 틀 (FRAME_H, FRAME_W) 의 부품 배치 (bool)."""
    sl = np.rot90(np.asarray(Image.open(SLICE_DIR / "slices" / f"layer_{layer:05d}.png").convert("L")) > 127, -1)
    small = Image.fromarray(sl.astype(np.uint8) * 255).resize((int(round(sl.shape[1] * SX)), int(round(sl.shape[0] * SY))), Image.BOX)
    canvas = Image.new("L", (FRAME_W, FRAME_H), 0)
    canvas.paste(small, (int(round(OX)), int(round(OY))))
    return np.asarray(canvas) >= 128


def generate():
    import torch
    from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.label_pool import LabelPool
    from DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.maps import MapBatcher
    from DefSeg_AM.experiments.generators.gen_label.all_8_defects.models.diffusion import Diffusion as MapDiffusion, decode, sample_maps
    from DefSeg_AM.experiments.generators.gen_label.all_8_defects.sampling.draw import (compose_label, cond_from_part, load_model, part_to_grid,
                                                                                       sample_switches, switch_table)
    from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.sampling.fill import load_generator
    from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.synth.layer import draw_layers

    device = torch.device("cuda")
    rng = np.random.default_rng(PICK_SEED)

    # ① 단면 고르기
    with open(SLICE_DIR / "index.csv", encoding="utf-8-sig") as f:
        index = {int(r["layer"]): r for r in csv.DictReader(f)}
    cand = sorted(n for n, r in index.items() if int(r["solid_px"]) > 0)
    layers = sorted(int(n) for n in rng.choice(cand, size=N_PICK, replace=False))
    print(f"단면 {len(cand)} 장 가운데 고른 것: {layers}", flush=True)

    # ② 부품 배치
    parts_full = {n: place_slice(n) for n in layers}
    size, out = lcfg.MAP_SIZE, lcfg.OUT_SIZE
    grids = {n: part_to_grid(parts_full[n], size) for n in layers}
    parts_out = {n: part_to_grid(parts_full[n], out) for n in layers}

    # ③ 결함 맵
    model, info = load_model(lcfg.ckpt_dir(MAP_RUN) / "last.pt", device)
    conf = info["config"]
    pool = LabelPool(holdout=conf.get("holdout", lcfg.DEFAULT_HOLDOUT), sources=conf.get("sources", list(lcfg.DATA_NAMES)), dscnn_classes=conf.get("dscnn_classes"))
    table = switch_table(MapBatcher(pool.frac, device, seed=0, size=size).all_classes())
    hbnu = np.array([l["data"] == "hbnu" for l in pool.layers])
    table = table[hbnu]                                                    # HBNU 사람 GT 의 학습 레이어의 조합만
    sw = sample_switches(table, len(layers), rng)
    while (sw.sum(1) == 0).any():                                          # 결함이 하나도 없는 조합은 다시 뽑는다 (보여 주려는 것이라)
        bad = sw.sum(1) == 0
        sw[bad] = sample_switches(table, int(bad.sum()), rng)
    print(f"스위치 표: HBNU 학습 레이어 {len(table)} 장 (결함 없는 조합 {int((table.sum(1) == 0).sum())} 장)", flush=True)
    cond = torch.cat([cond_from_part(grids[n], device) for n in layers])
    gen = torch.Generator(device=device); gen.manual_seed(MAP_NOISE_SEED)
    t0 = time.time()
    with torch.no_grad():
        dec = decode(sample_maps(model, MapDiffusion(lcfg.T_STEPS, device), cond, torch.from_numpy(sw).to(device), steps=lcfg.SAMPLE_STEPS,
                                 guidance=MAP_GUIDANCE, generator=gen, amp=True)).cpu().numpy()
    labels = np.stack([compose_label(dec[r], parts_out[n]) for r, n in enumerate(layers)]).astype(np.uint8)      # (N, 1036, 1036) pbf-2026.11
    print(f"결함 맵 {len(layers)} 장 {time.time() - t0:.0f}초", flush=True)
    del model
    torch.cuda.empty_cache()

    # ④ 사진
    pmodel, pdiff, ck = load_generator(pcfg.ckpt_dir(PHOTO_RUN) / "last.pt", device)
    sources = list(ck["config"]["sources"])
    real_bright = {}
    for x in json.loads(BRIGHT_JSON.read_text())["layers"]:
        if x["kind"] == "gt_hbnu" and "PR-2-1363/" in x["name"]:
            real_bright[int(x["name"].split("/")[1])] = x["bright_in"]
    near = {n: min(real_bright, key=lambda k: abs(k - n)) for n in layers}
    bri = np.array([real_bright[near[n]] for n in layers], np.float32) / 255.0
    src = np.full(len(layers), sources.index(SOURCE), np.int64)
    photos, secs = {}, {}
    for g in PHOTO_GUIDANCES:
        t0 = time.time()
        photos[g] = draw_layers(pmodel, pdiff, None, None, labels, seeds=[PHOTO_SEED + i for i in range(len(layers))], guidance=g,
                                frame=False, source=src, bright=bri)                                                # (N, 2, 1036, 1036) uint8
        secs[g] = time.time() - t0
        print(f"사진 guidance {g:g}: {len(layers)} 장 {secs[g]:.0f}초", flush=True)

    # 저장
    (OUT / "maps").mkdir(exist_ok=True); (OUT / "photos").mkdir(exist_ok=True)
    recs = []
    for r, n in enumerate(layers):
        Image.fromarray(PAL[labels[r]]).save(OUT / "maps" / f"L{n:03d}_label.png")
        rec = {"slice_layer": n, "z_mm": float(index[n]["z_mm"]), "switches_on": [a for a, s in zip(lcfg.GEN_ABBRS, sw[r]) if s],
               "label_px_1036": {AB[c]: int((labels[r] == c).sum()) for c in range(len(AB))},
               "bright_from": f"PR-2-1363/{near[n]:07d}", "bright_in": [float(b) for b in real_bright[near[n]]], "photos": {}}
        from scipy import ndimage as ndi
        pow_m = ndi.binary_erosion(labels[r] == lcfg.POWDER, iterations=5); prt_m = ndi.binary_erosion(labels[r] == lcfg.PRINTED, iterations=3)
        for g in PHOTO_GUIDANCES:
            for v in (0, 1):
                Image.fromarray(photos[g][r, v]).save(OUT / "photos" / f"L{n:03d}_g{g:g}_visible{v}.png")
            rec["photos"][f"g{g:g}"] = {f"v{v}": {"powder_median": float(np.median(photos[g][r, v][pow_m])),
                                                  "printed_median": float(np.median(photos[g][r, v][prt_m])) if prt_m.sum() > 200 else None} for v in (0, 1)}
        recs.append(rec)
    np.savez_compressed(OUT / "generated.npz", layers=np.array(layers), switches=sw, parts=np.stack([parts_out[n] for n in layers]), labels=labels,
                        **{f"photos_g{g:g}": photos[g] for g in PHOTO_GUIDANCES})
    meta = {"map_model": {"run": MAP_RUN, "step": info["step"], "weights": "ema", "guidance": MAP_GUIDANCE, "ddim_steps": lcfg.SAMPLE_STEPS, "noise_seed": MAP_NOISE_SEED,
                          "switches": "HBNU 사람 GT 의 학습 레이어에서 무작위 (결함 없는 조합은 다시)"},
            "photo_model": {"run": PHOTO_RUN, "step": int(ck.get("step", 0)), "source": SOURCE, "guidances": list(PHOTO_GUIDANCES), "seed": PHOTO_SEED, "frame": False,
                            "seconds": {f"g{g:g}": round(s, 1) for g, s in secs.items()}},
            "pick_seed": PICK_SEED, "slice_dir": str(SLICE_DIR.relative_to(lcfg.PROJECT_ROOT)), "layers": recs}
    (OUT / "generated.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(recs, ensure_ascii=False, indent=1), flush=True)


# ── 시트 ──
NAMES = ["Powder", "Printed", "IS Incomplete Spreading", "PS Powder Slumping", "RS Recoater Streaking", "RH Recoater Hopping",
         "SE Super Elevation", "SP Spatter", "OM Over Melting", "DB Debris"]          # Data/ORNL/DSCNN_Dataset_pbf-2026.11/classes.json 의 이름
ZOOM = 280                                                                             # 확대할 창 (1036² 의 화소)


def font(size: int, bold: bool = False):
    for p in (f"/usr/share/fonts/opentype/noto/NotoSansCJK-{'Bold' if bold else 'Regular'}.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
        if Path(p).exists():
            return ImageFont.truetype(p, size, index=1)                    # ttc 의 1 번 = KR
    return ImageFont.load_default()


def zoom_window(lab: np.ndarray) -> tuple[int, int]:
    """결함이 가장 많이, 여러 종류로 모인 ZOOM × ZOOM 창의 왼쪽 위 (y, x). 종류마다 1,500 px 까지만 센다 (한 종류가 창을 다 차지하지 않게)."""
    S, best, at = lab.shape[0], -1.0, (0, 0)
    ii = [np.pad((lab == c).cumsum(0).cumsum(1), ((1, 0), (1, 0))) for c in range(2, len(NAMES))]
    for y in range(0, S - ZOOM + 1, 20):
        for x in range(0, S - ZOOM + 1, 20):
            sc = sum(min(int(a[y + ZOOM, x + ZOOM] - a[y, x + ZOOM] - a[y + ZOOM, x] + a[y, x]), 1500) for a in ii)
            if sc > best:
                best, at = sc, (y, x)
    return at


def sheet(guidances: tuple, path: Path, cell: int = 560, zoom: bool = True):
    z = np.load(OUT / "generated.npz")
    meta = json.loads((OUT / "generated.json").read_text())
    layers, parts, labels = z["layers"], z["parts"], z["labels"]
    allp = np.concatenate([z[f"photos_g{g:g}"].ravel()[::7] for g in guidances])
    gain = float(min(4.0, 245.0 / np.percentile(allp, 99.7)))               # 표시만 밝게 — 저장한 사진은 그대로다
    f_t, f_h, f_c, f_s = font(34, True), font(24, True), font(21), font(20)
    gap, left, top, head, rowcap = 10, 14, 150, 44, 40
    one = len(guidances) == 1
    ncol = 2 + 2 * len(guidances) + (3 if zoom else 0)
    W = left * 2 + ncol * cell + (ncol - 1) * gap
    H = top + head + len(layers) * (rowcap + cell + 14) + 10
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((left, 10), "HBNU 슬라이싱 단면 → 결함 맵 → 사진  (생성 모델 둘을 이어 그린 것 — 진짜 사진은 한 화소도 쓰지 않았다)", fill=(0, 0, 0), font=f_t)
    mm, pm = meta["map_model"], meta["photo_model"]
    d.text((left, 58), f"결함 맵: gen_label/all_8_defects · {mm['run']} (guidance {mm['guidance']:g})      사진: gen_photo/ornl_hbnu_gt · {pm['run']} (장비 {pm['source']} · 밝기 입력 = 공정 PR-2-1363 의 것"
                       + (f" · guidance {guidances[0]:g})" if one else ")") + f"      사진은 표시만 {gain:.1f} 배 밝게 (저장한 사진은 원래 밝기)", fill=(60, 60, 60), font=f_s)
    x = left                                                                # 범례
    for c, t in enumerate(NAMES):
        d.rectangle([x, 100, x + 26, 126], fill=tuple(int(v) for v in PAL[c]), outline=(0, 0, 0))
        d.text((x + 34, 97), t, fill=(40, 40, 40), font=f_s)
        x += 34 + int(d.textlength(t, font=f_s)) + 26
    heads = ["① 슬라이싱 단면 (부품 배치)", "② 만든 결함 맵"]
    for g in guidances:
        tag = "" if one else f" (guidance {g:g})"
        heads += [f"③ 사진 — 용융 직후{tag}", f"③ 사진 — 도포 직후{tag}"] if not one else ["③ 만든 사진 — 용융 직후 (visible/0)", "③ 만든 사진 — 도포 직후 (visible/1)"]
    if zoom:
        heads += ["확대 (노란 네모) — 결함 맵", "확대 — 용융 직후", "확대 — 도포 직후"]
    for c, h in enumerate(heads):
        d.text((left + c * (cell + gap), top + 4), h, fill=(0, 0, 0), font=f_h)

    def fit(a: np.ndarray, mode) -> Image.Image:
        return Image.fromarray(a).resize((cell, cell), mode)

    def shown(a: np.ndarray) -> np.ndarray:
        return np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    k = cell / labels.shape[1]
    for r, n in enumerate(layers):
        rec = meta["layers"][r]
        y = top + head + r * (rowcap + cell + 14)
        px = rec["label_px_1036"]
        d.text((left, y + 4), f"단면 {int(n)} 층 (z = {rec['z_mm']:.2f} mm)", fill=(0, 0, 130), font=f_h)
        d.text((left + cell + gap, y + 8), "넣은 결함: " + " · ".join(f"{a} {px[a]:,} px" for a in rec["switches_on"]), fill=(60, 60, 60), font=f_c)
        yy = y + rowcap
        zy, zx = zoom_window(labels[r])
        box = [int(zx * k), int(zy * k), int((zx + ZOOM) * k), int((zy + ZOOM) * k)]
        cells = [fit(np.where(parts[r], 235, 30).astype(np.uint8), Image.BOX).convert("RGB"), fit(PAL[labels[r]], Image.NEAREST)]
        for g in guidances:
            cells += [fit(shown(z[f"photos_g{g:g}"][r, v]), Image.LANCZOS).convert("RGB") for v in (0, 1)]
        for c, t in enumerate(cells):
            if zoom and c >= 1:
                ImageDraw.Draw(t).rectangle(box, outline=(255, 220, 0), width=3)
            im.paste(t, (left + c * (cell + gap), yy))
        if zoom:
            g = guidances[-1]
            sl = (slice(zy, zy + ZOOM), slice(zx, zx + ZOOM))
            zs = [fit(PAL[labels[r][sl]], Image.NEAREST)] + [fit(shown(z[f"photos_g{g:g}"][r, v][sl]), Image.BICUBIC).convert("RGB") for v in (0, 1)]
            for c, t in enumerate(zs):
                im.paste(t, (left + (len(cells) + c) * (cell + gap), yy))
    im.save(path)
    print(f"시트 {path.name}  {im.size}  표시 배율 {gain:.2f}", flush=True)


if __name__ == "__main__":
    if "--sheet-only" not in sys.argv:
        generate()
    sheet((2.0,), OUT / "sheet.png")                                         # 한 장으로 보는 시트 — 사진은 guidance 2 (모델의 기본값)
    sheet((1.0,), OUT / "sheet_photo_g1.png")                                # 같은 것 — 사진을 guidance 1 로
    sheet(PHOTO_GUIDANCES, OUT / "sheet_guidance_compare.png", cell=480, zoom=False)
