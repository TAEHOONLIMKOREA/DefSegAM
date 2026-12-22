"""HBNU 슬라이싱 단면 → 결함 맵 (**결함 생성 규칙 + 규모 + 모양의 규칙**) → 사진 두 장 — 생성 모델 둘을 이어 돌린다 (짧은 점검 — 저장소 코드가 아니다. 2026-12-13, 사용자 요청).

`../slicing_pipeline_c8_rules_size_2026-12-13/` (규칙 + 규모 — 그때는 모양의 규칙이 없었다) 를 **모양의 규칙 U3 를 더해 다시** 돌린 것이다: IS · PS 는 판의 가장자리에서 굽은 경계로 들어온다.
단면 다섯 장 · 스위치 · 처음 잡음 · 쪽 · 사진의 seed 가 모두 그쪽과 같다 — 달라진 것은 모양의 규칙뿐이다 (IS · PS 를 켠 22 · 216 · 288 층의 맵이 바뀐다. 3 · 114 층은 그대로다).

  ① – ② 단면 다섯 장 (PICK_SEED — 같은 다섯 장) 을 공정 PR-2-1363 의 사진 틀에 놓는다
  ③ `map_c8_s512` : 부품 배치 + 스위치 → 결함 맵 — **모양을 끄고 한 번** (그쪽의 맵과 같은지 확인) **· 규칙 전부로 한 번** (`draw_maps(use_rules=True, sides=…)` — 지금의 기본)
  ④ `fill_w256_cond_gtall` : 규칙 전부의 라벨 맵 + 장비 (hbnu_mc2) + 밝기 → 사진 두 장 (1036², 진짜 화소 없이, guidance 2)
  ⑤ 시트 — `sheet_photo_g2.png` (레이어마다 [단면 · 결함 맵 · 사진 둘] 과 확대) · `sheet_shape_compare.png` (모양 없음 / 모양 — 맵과 사진을 나란히. 모양 없는 쪽의 사진은 그쪽 폴더의 것)
  ⑥ 사진에서 IS · PS 영역이 둘레의 분말과 얼마나 다른가 (모양 없음 / 모양) — `photo_contrast.json`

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

OUT = Path(__file__).resolve().parent.parent   # 스크립트는 code/ 안에 있다 — 결과는 그 위의 점검 폴더
PREV = OUT.parent / "slicing_pipeline_c8_rules_size_2026-12-13"             # 규칙 + 규모로 그린 것 — 모양의 규칙을 넣기 전 (같은 단면 · 스위치 · 잡음 · 쪽 · seed)
SIDE_KEY = "PR-2-1363/"                                                    # 쪽을 가져올 공정 — 단면이 이 공정의 배치다
SLICE_DIR = lcfg.PROJECT_ROOT / "Data" / "HBNU" / "Slicing_Img" / "20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm"
BRIGHT_JSON = pcfg.FIGURE_DIR / "fill_w256_cond_gtall" / "code" / "noframe_check_2026-12-04" / "noframe_check.json"      # PR-2-1363 의 층별 밝기 (사진 두 장의 중앙값)

MAP_RUN, PHOTO_RUN = "map_c8_s512", "fill_w256_cond_gtall"
N_PICK, PICK_SEED = 5, 20261213
MAP_GUIDANCE, MAP_NOISE_SEED = 4.0, 42           # 결함 맵의 guidance — 2026-12-04 의 점검에서 양이 가장 고르게 맞은 값 (사용자의 확정 전)
PHOTO_GUIDANCES = (2.0,)                         # 사진의 guidance — 2 = 기본값, 1 = 가장자리 없이 그릴 때 HBNU 의 부품 밝기가 진짜에 더 가까웠던 값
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
    from DefSeg_AM.experiments.generators.gen_label.all_8_defects.sampling.draw import (compose_label, draw_maps, load_model, part_to_grid,
                                                                                       sample_switches, switch_table)
    from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules
    from DefSeg_AM.experiments.generators.gen_label.rules import defect_rules as rule_table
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
    rows = [x for x in rules.side_table() if x["key"].startswith(SIDE_KEY) and x["agree"] > 0.6]
    ang = np.radians([x["deg"] for x in rows])
    side = float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())))            # 같은 공정의 진짜 라벨에서 잰 쪽 (세 층의 평균)
    print(f"쪽: {side:+.1f}° — " + " · ".join(f"{x['key']} {x['deg']:+.0f}° (일치도 {x['agree']:.2f})" for x in rows), flush=True)
    grid_arr = np.stack([grids[n] for n in layers])
    diff = MapDiffusion(lcfg.T_STEPS, device)

    def draw(shape: bool) -> np.ndarray:                                   # 규칙은 늘 켠다 (규모까지) — shape = 모양의 규칙 (U3) 을 걸까
        gen = torch.Generator(device=device); gen.manual_seed(MAP_NOISE_SEED)
        keep, rule_table.REGION_FROM_EDGE = rule_table.REGION_FROM_EDGE, shape
        try:
            return draw_maps(model, diff, grid_arr, sw, steps=lcfg.SAMPLE_STEPS, guidance=MAP_GUIDANCE, generator=gen, amp=True, use_rules=True, sides=[side] * len(layers))
        finally:
            rule_table.REGION_FROM_EDGE = keep

    t0 = time.time()
    dec_off, dec = draw(False), draw(True)
    labels_off = np.stack([compose_label(dec_off[r], parts_out[n]) for r, n in enumerate(layers)]).astype(np.uint8)   # 모양 없음 (규칙 + 규모)
    labels = np.stack([compose_label(dec[r], parts_out[n]) for r, n in enumerate(layers)]).astype(np.uint8)      # (N, 1036, 1036) pbf-2026.11 — 규칙 전부 (모양까지)
    zp = np.load(PREV / "generated.npz")
    same_layers, same_sw = bool((zp["layers"] == np.array(layers)).all()), bool((zp["switches"] == sw).all())
    same_off = bool(same_layers and (zp["labels"] == labels_off).all())
    print(f"결함 맵 {len(layers)} 장 × 2 {time.time() - t0:.0f}초  |  전의 실행과: 단면 {same_layers} · 스위치 {same_sw} · 모양을 끈 맵이 화소까지 같다 {same_off}", flush=True)
    chk = [{"off": rules.check(dec_off[r], grid_arr[r], lcfg.GEN_ABBRS), "rules": rules.check(dec[r], grid_arr[r], lcfg.GEN_ABBRS)} for r in range(len(layers))]
    ruled = [a for a in lcfg.GEN_ABBRS if rule_table.RULES[a].from_edge]
    for r, n in enumerate(layers):
        on = [a for a, s in zip(lcfg.GEN_ABBRS, sw[r]) if s]
        t = [f"{a} {100 * chk[r]['off'].get(a, {}).get('bed_share', 0):.1f}% → {100 * chk[r]['rules'].get(a, {}).get('bed_share', 0):.1f}% · 가장자리에 닿은 영역의 칸 {chk[r]['off'].get(a, {}).get('edge_share', 0):.2f} → {chk[r]['rules'].get(a, {}).get('edge_share', 0):.2f}"
             f" ({chk[r]['rules'].get(a, {}).get('regions', 0)} 영역)" for a in ruled if a in on]
        print(f"   단면 {n:>3} 층  켠 결함 {' '.join(on):<16} 판에서의 몫 · 가장자리: " + (" · ".join(t) if t else "— (IS · PS 를 켜지 않았다)")
              + f"  |  IS · PS 밖의 결함은 그대로 {bool((dec[r][~np.isin(dec_off[r], (0, 1, 2))] == dec_off[r][~np.isin(dec_off[r], (0, 1, 2))]).all() and (np.isin(dec[r], (0, 1, 2)) | (dec[r] == dec_off[r])).all())}", flush=True)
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
        Image.fromarray(PAL[labels_off[r]]).save(OUT / "maps" / f"L{n:03d}_label_noshape.png")
        rec = {"slice_layer": n, "z_mm": float(index[n]["z_mm"]), "switches_on": [a for a, s in zip(lcfg.GEN_ABBRS, sw[r]) if s],
               "label_px_1036": {AB[c]: int((labels[r] == c).sum()) for c in range(len(AB))},
               "label_px_1036_noshape": {AB[c]: int((labels_off[r] == c).sum()) for c in range(len(AB))},
               "rule_check_512": chk[r],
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
                        labels_noshape=labels_off, maps512=dec, maps512_noshape=dec_off,
                        **{f"photos_g{g:g}": photos[g] for g in PHOTO_GUIDANCES})
    meta = {"map_model": {"run": MAP_RUN, "step": info["step"], "weights": "ema", "guidance": MAP_GUIDANCE, "ddim_steps": lcfg.SAMPLE_STEPS, "noise_seed": MAP_NOISE_SEED,
                          "switches": "HBNU 사람 GT 의 학습 레이어에서 무작위 (결함 없는 조합은 다시)",
                          "rules": {"on": True, "side_deg": side, "side_from": [x["key"] for x in rows],
                                    "what": "gen_label/rules — T1 자리 (그릴 때) · T3 SP ↔ OM · D1 SE / OM 의 같은 쪽 · T2 RS 줄 · U1 IS / PS 의 영역 · U2 IS / PS 의 규모 · U3 IS / PS 의 모양 — 판 가장자리에서 굽은 경계로 (그린 뒤)",
                                    "min_bed_share": {a: rule_table.RULES[a].min_bed_share for a in ruled}, "from_edge": ruled, "edges": list(rule_table.REGION_EDGES),
                                    "front": {"aspect": list(rule_table.FRONT_ASPECT), "wave": rule_table.FRONT_WAVE}},
                          "same_as_previous_run": {"slices": same_layers, "switches": same_sw, "noshape_label_maps": same_off}},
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
    d.text((left, 10), "HBNU 슬라이싱 단면 → 결함 맵 (결함 생성 규칙 + 규모 + 모양: IS · PS 는 판 가장자리에서 굽은 경계로) → 사진  (생성 모델 둘을 이어 그린 것 — 진짜 사진은 한 화소도 쓰지 않았다)", fill=(0, 0, 0), font=f_t)
    mm, pm = meta["map_model"], meta["photo_model"]
    d.text((left, 58), f"결함 맵: gen_label/all_8_defects · {mm['run']} (guidance {mm['guidance']:g} · 규칙 켬 — SE / OM 의 쪽 {mm['rules']['side_deg']:+.0f}°)      사진: gen_photo/ornl_hbnu_gt · {pm['run']} (장비 {pm['source']} · 밝기 입력 = 공정 PR-2-1363 의 것"
                       + (f" · guidance {guidances[0]:g})" if one else ")") + f"      사진은 표시만 {gain:.1f} 배 밝게 (저장한 사진은 원래 밝기)", fill=(60, 60, 60), font=f_s)
    x = left                                                                # 범례
    for c, t in enumerate(NAMES):
        d.rectangle([x, 100, x + 26, 126], fill=tuple(int(v) for v in PAL[c]), outline=(0, 0, 0))
        d.text((x + 34, 97), t, fill=(40, 40, 40), font=f_s)
        x += 34 + int(d.textlength(t, font=f_s)) + 26
    heads = ["① 슬라이싱 단면 (부품 배치)", "② 만든 결함 맵 (규칙 + 규모 + 모양)"]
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


def compare_sheet(path: Path, g: float = 2.0, cell: int = 440):
    """모양 없음 / 모양 — 레이어마다 [단면 · 맵 (규칙 + 규모, 모양 없음) · 맵 (모양까지) · 용융 직후 (없음 · 모양) · 도포 직후 (없음 · 모양)]. 모양 없는 쪽의 사진은 전의 폴더의 것 (같은 seed)."""
    z, zp = np.load(OUT / "generated.npz"), np.load(PREV / "generated.npz")
    meta = json.loads((OUT / "generated.json").read_text())
    layers, parts, labels, labels_off = z["layers"], z["parts"], z["labels"], z["labels_noshape"]
    ph, ph_off = z[f"photos_g{g:g}"], zp[f"photos_g{g:g}"]
    gain = float(min(4.0, 245.0 / np.percentile(np.concatenate([ph.ravel()[::7], ph_off.ravel()[::7]]), 99.7)))
    f_t, f_h, f_c, f_s = font(34, True), font(22, True), font(20), font(20)
    gap, left, top, head, rowcap = 10, 14, 150, 44, 66
    heads = ["① 슬라이싱 단면", "② 결함 맵 — 모양 없음", "② 결함 맵 — 모양 켬", "③ 용융 직후 — 모양 없음", "③ 용융 직후 — 모양 켬", "③ 도포 직후 — 모양 없음", "③ 도포 직후 — 모양 켬"]
    W = left * 2 + len(heads) * cell + (len(heads) - 1) * gap
    H = top + head + len(layers) * (rowcap + cell + 14) + 10
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    mm, pm = meta["map_model"], meta["photo_model"]
    d.text((left, 10), "모양의 규칙 — 끄고 / 켜고  (둘 다 다른 규칙 · 규모는 켠 것. 같은 단면 · 스위치 · 처음 잡음 · 사진 seed — 달라진 것은 IS · PS 의 모양뿐이다)", fill=(0, 0, 0), font=f_t)
    d.text((left, 58), f"결함 맵: {mm['run']} (guidance {mm['guidance']:g})   모양의 규칙: IS · PS 의 영역이 판의 가장자리에서 굽은 경계로 들어온다 — 끄면 모델이 그린 자리에서 팔각형으로 넓힌다 (규모는 둘 다 IS 40% · PS 20%)"
                       f"      사진: {pm['run']} (guidance {g:g}) · 표시만 {gain:.1f} 배 밝게", fill=(60, 60, 60), font=f_s)
    x = left
    for c, t in enumerate(NAMES):
        d.rectangle([x, 100, x + 26, 126], fill=tuple(int(v) for v in PAL[c]), outline=(0, 0, 0))
        d.text((x + 34, 97), t, fill=(40, 40, 40), font=f_s)
        x += 34 + int(d.textlength(t, font=f_s)) + 26
    for c, h in enumerate(heads):
        d.text((left + c * (cell + gap), top + 4), h, fill=(0, 0, 0), font=f_h)

    def fit(a: np.ndarray, mode) -> Image.Image:
        return Image.fromarray(a).resize((cell, cell), mode)

    def shown(a: np.ndarray) -> np.ndarray:
        return np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    def note(c: dict, on: list) -> str:                                    # 모양의 규칙이 보는 것 — 512² 의 맵에서, 켠 결함만
        t = []
        for a in ("IS", "PS"):
            if a in on and a in c:
                t.append(f"{a} 판의 {100 * c[a]['bed_share']:.1f}% · {c[a]['regions']} 영역 · 가장자리에 닿은 칸 {100 * c[a].get('edge_share', 0):.0f}%")
        return " · ".join(t) if t else "IS · PS 를 켜지 않았다 — 모양의 규칙이 걸리지 않는다"

    def text_fit(xy, t: str, fill, size: int = 20):                        # 칸의 너비를 넘으면 글자를 줄인다
        while size > 11 and d.textlength(t, font=font(size)) > cell - 4:
            size -= 1
        d.text(xy, t, fill=fill, font=font(size))

    for r, n in enumerate(layers):
        rec = meta["layers"][r]
        y = top + head + r * (rowcap + cell + 14)
        d.text((left, y + 4), f"단면 {int(n)} 층", fill=(0, 0, 130), font=f_h)
        d.text((left, y + 34), "켠 결함: " + " ".join(rec["switches_on"]), fill=(60, 60, 60), font=f_c)
        for c, key in ((1, "off"), (2, "rules")):
            px = rec["label_px_1036_noshape" if key == "off" else "label_px_1036"]
            text_fit((left + c * (cell + gap), y + 4), " · ".join(f"{a} {px[a]:,}" for a in rec["switches_on"]) + " px", (60, 60, 60))
            text_fit((left + c * (cell + gap), y + 34), note(rec["rule_check_512"][key], rec["switches_on"]), (150, 60, 0) if key == "off" else (0, 110, 40))
        yy = y + rowcap
        cells = [fit(np.where(parts[r], 235, 30).astype(np.uint8), Image.BOX).convert("RGB"), fit(PAL[labels_off[r]], Image.NEAREST), fit(PAL[labels[r]], Image.NEAREST)]
        for v in (0, 1):
            cells += [fit(shown(ph_off[r, v]), Image.LANCZOS).convert("RGB"), fit(shown(ph[r, v]), Image.LANCZOS).convert("RGB")]
        for c, t in enumerate(cells):
            im.paste(t, (left + c * (cell + gap), yy))
    im.save(path)
    print(f"시트 {path.name}  {im.size}  표시 배율 {gain:.2f}", flush=True)


def photo_contrast(g: float = 2.0):
    """⑥ 사진에서 IS · PS 영역이 그 밖의 분말과 얼마나 다른가 — 영역의 중앙값 − 분말의 중앙값 (원래 밝기의 단계) 과 결 (표준편차). 모양 없음 (전의 폴더) / 모양."""
    from scipy import ndimage as ndi
    z, zp = np.load(OUT / "generated.npz"), np.load(PREV / "generated.npz")
    meta = json.loads((OUT / "generated.json").read_text())
    res = []
    for r, n in enumerate(z["layers"]):
        for a in ("IS", "PS"):
            if a not in meta["layers"][r]["switches_on"]:
                continue
            row = {"slice_layer": int(n), "defect": a}
            for key, lab, ph in (("noshape", z["labels_noshape"][r], zp[f"photos_g{g:g}"][r]), ("shape", z["labels"][r], z[f"photos_g{g:g}"][r])):
                m = ndi.binary_erosion(lab == AB.index(a), iterations=5)
                pw = ndi.binary_erosion(lab == lcfg.POWDER, iterations=5)
                row[key] = {"px": int((lab == AB.index(a)).sum()),
                            **{f"v{v}": {"defect_median": float(np.median(ph[v][m])), "powder_median": float(np.median(ph[v][pw])), "diff": float(np.median(ph[v][m]) - np.median(ph[v][pw])),
                                         "defect_std": float(ph[v][m].std()), "powder_std": float(ph[v][pw].std())} for v in (0, 1)}}
            res.append(row)
            print(f"   단면 {int(n):>3} 층 {a}: " + "  |  ".join(f"{'모양 없음' if k == 'noshape' else '모양'} — 용융 직후 {row[k]['v0']['diff']:+.0f} (결 {row[k]['v0']['defect_std']:.1f} / 분말 {row[k]['v0']['powder_std']:.1f})"
                                                           f" · 도포 직후 {row[k]['v1']['diff']:+.0f} (결 {row[k]['v1']['defect_std']:.1f} / 분말 {row[k]['v1']['powder_std']:.1f})" for k in ("noshape", "shape")), flush=True)
    (OUT / "photo_contrast.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if "--sheet-only" not in sys.argv:
        generate()
    sheet((2.0,), OUT / "sheet_photo_g2.png")                                # 한 장으로 보는 시트 — 사진은 guidance 2 (모델의 기본값)
    compare_sheet(OUT / "sheet_shape_compare.png")                           # 모양 없음 / 모양 — 맵과 사진을 나란히 (사진 guidance 2)
    photo_contrast()
