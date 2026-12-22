"""HBNU 슬라이싱 단면 → 결함 맵 (**두 단계 학습 모델 `finetune_gt_s512`** · 결함 생성 규칙 전부) → 사진 두 장 — 생성 모델 둘을 이어 돌린다 (짧은 점검 — 저장소 코드가 아니다. 2026-12-14, 사용자 요청).

`../slicing_pipeline_c8_rules_size_shape_2026-12-13/` (결함 맵 모델 `map_c8_s512` · 규칙 전부) 를 **결함 맵 모델만 바꿔 다시** 돌린 것이다:
`gen_label/dscnn_pretrain_gt_finetune` 의 `finetune_gt_s512` (1 단계 = DSCNN 예측 전 층 → 2 단계 = 사람 GT, 30,000 + 30,000 step. EMA 사본).
단면 다섯 장 · 스위치 · 처음 잡음 · guidance · 쪽 · 규칙 · 사진의 모델과 seed 가 모두 그쪽과 같다 (그쪽의 `generated.npz` 에서 단면 · 스위치를 읽는다) — 달라진 것은 결함 맵 모델뿐이다.

  ① – ② 같은 단면 다섯 장을 공정 PR-2-1363 의 사진 틀에 놓는다
  ③ `finetune_gt_s512` : 부품 배치 + 스위치 → 결함 맵 — **규칙 없이 한 번** (모델이 그린 그대로 — 참고) **· 규칙 전부로 한 번** (`draw_maps(use_rules=True, sides=…)` — T1 · T3 · D1 · T2 · U1 · U2 · U3)
  ④ `fill_w256_cond_gtall` : 규칙 전부의 라벨 맵 + 장비 (hbnu_mc2) + 밝기 → 사진 두 장 (1036², 진짜 화소 없이, guidance 2)
  ⑤ 시트 — `sheet_photo_g2.png` (레이어마다 [단면 · 결함 맵 · 사진 둘] 과 확대) · `sheet_model_compare.png` (`map_c8_s512` / `finetune_gt_s512` — 맵과 사진을 나란히. `map_c8_s512` 쪽은 그쪽 폴더의 것)
       · `sheet_spatter_zoom.png` (Spatter 가 모인 창을 키워 두 모델을 나란히)
  ⑥ 수치 — Spatter 의 모양 (512² 의 맵, 두 모델 · 규칙 전부) · 결함마다의 칸 수 · 사진에서 IS · PS 영역과 분말의 밝기 차 — `model_compare.json`

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B <이 파일>            # 그린다 + 시트
    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B <이 파일> --sheet-only                       # 저장해 둔 것으로 시트만 다시
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune import config_pretrain_finetune as lcfg
from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt import config_photo_hbnu as pcfg

OUT = Path(__file__).resolve().parent.parent   # 스크립트는 code/ 안에 있다 — 결과는 그 위의 점검 폴더
PREV = OUT.parent / "slicing_pipeline_c8_rules_size_shape_2026-12-13"       # 결함 맵 모델 `map_c8_s512` 로 그린 것 — 같은 단면 · 스위치 · 잡음 · 쪽 · 규칙 · 사진 seed
OTHER = lcfg.FIGURE_DIR / "finetune_gt_s512" / "slicing_maps_2026-12-14" / "maps.npz"   # 같은 날 규칙 없이 맵만 그린 점검 (같은 단면 · 스위치 · 잡음) — 규칙 없는 맵이 같은지 견준다
SIDE_KEY = "PR-2-1363/"                                                    # 쪽을 가져올 공정 — 단면이 이 공정의 배치다
SLICE_DIR = lcfg.PROJECT_ROOT / "Data" / "HBNU" / "Slicing_Img" / "20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm"
BRIGHT_JSON = pcfg.FIGURE_DIR / "fill_w256_cond_gtall" / "code" / "noframe_check_2026-12-04" / "noframe_check.json"      # PR-2-1363 의 층별 밝기 (사진 두 장의 중앙값)

MAP_RUN, PREV_MAP_RUN, PHOTO_RUN = "finetune_gt_s512", "map_c8_s512", "fill_w256_cond_gtall"
N_PICK, PICK_SEED = 5, 20261213
MAP_GUIDANCE, MAP_NOISE_SEED = 4.0, 42           # 결함 맵의 guidance — 앞의 폴더 (`map_c8_s512`) 와 같은 값. 이 모델의 뺀 레이어 점검에서도 끈 결함이 덜 나오는 쪽이다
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
    from scipy import ndimage as ndi
    from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.models.diffusion import Diffusion as MapDiffusion
    from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.sampling.draw import compose_label, draw_maps, load_model, part_to_grid
    from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.sampling.held_check import spatter_layer
    from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules
    from DefSeg_AM.experiments.generators.gen_label.rules import defect_rules as rule_table
    from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.sampling.fill import load_generator
    from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.synth.layer import draw_layers

    device = torch.device("cuda")

    # ① 단면 · 스위치 — 앞의 폴더의 것 그대로
    zp, mp = np.load(PREV / "generated.npz"), json.loads((PREV / "generated.json").read_text())
    layers, sw = [int(n) for n in zp["layers"]], zp["switches"].astype(np.int64)
    with open(SLICE_DIR / "index.csv", encoding="utf-8-sig") as f:
        index = {int(r["layer"]): r for r in csv.DictReader(f)}
    print(f"단면 (앞의 폴더와 같은 것): {layers}", flush=True)

    # ② 부품 배치
    parts_full = {n: place_slice(n) for n in layers}
    size, out = lcfg.MAP_SIZE, lcfg.OUT_SIZE
    grids = {n: part_to_grid(parts_full[n], size) for n in layers}
    parts_out = {n: part_to_grid(parts_full[n], out) for n in layers}
    same_parts = bool((np.stack([parts_out[n] for n in layers]) == zp["parts"]).all())

    # ③ 결함 맵
    model, info = load_model(lcfg.ckpt_dir(MAP_RUN) / "last.pt", device)
    conf = info["config"]
    print(f"결함 맵 모델 {MAP_RUN}: step {info['step']:,} · 단계 {conf.get('stage')} · 출발 가중치 {conf.get('init')}", flush=True)
    rows = [x for x in rules.side_table() if x["key"].startswith(SIDE_KEY) and x["agree"] > 0.6]
    ang = np.radians([x["deg"] for x in rows])
    side = float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())))            # 같은 공정의 진짜 라벨에서 잰 쪽 (세 층의 평균)
    same_side = bool(abs(side - mp["map_model"]["rules"]["side_deg"]) < 1e-9)
    print(f"쪽: {side:+.1f}° — " + " · ".join(f"{x['key']} {x['deg']:+.0f}° (일치도 {x['agree']:.2f})" for x in rows), flush=True)
    grid_arr = np.stack([grids[n] for n in layers])
    diff = MapDiffusion(lcfg.T_STEPS, device)

    def draw(use_rules: bool) -> np.ndarray:
        gen = torch.Generator(device=device); gen.manual_seed(MAP_NOISE_SEED)
        return draw_maps(model, diff, grid_arr, sw, steps=lcfg.SAMPLE_STEPS, guidance=MAP_GUIDANCE, generator=gen, amp=True, use_rules=use_rules,
                         sides=[side] * len(layers) if use_rules else None)

    t0 = time.time()
    dec_raw, dec = draw(False), draw(True)
    labels_raw = np.stack([compose_label(dec_raw[r], parts_out[n]) for r, n in enumerate(layers)]).astype(np.uint8)   # 규칙 없음 — 모델이 그린 그대로
    labels = np.stack([compose_label(dec[r], parts_out[n]) for r, n in enumerate(layers)]).astype(np.uint8)          # (N, 1036, 1036) pbf-2026.11 — 규칙 전부
    same_other = None
    if OTHER.exists():
        zo = np.load(OTHER)
        same_other = bool((zo["layers"] == np.array(layers)).all() and (zo["switches"] == sw).all() and (zo[f"dec_{MAP_RUN}"] == dec_raw).all())
    print(f"결함 맵 {len(layers)} 장 × 2 {time.time() - t0:.0f}초  |  앞의 폴더와: 부품 배치 {same_parts} · 쪽 {same_side}  |  규칙 없는 맵이 같은 날의 점검 (slicing_maps_2026-12-14) 의 맵과 칸까지 같다 {same_other}", flush=True)
    dec_prev = zp["maps512"]                                                # map_c8_s512 · 규칙 전부 (앞의 폴더)
    chk = [{"raw": rules.check(dec_raw[r], grid_arr[r], lcfg.GEN_ABBRS), "rules": rules.check(dec[r], grid_arr[r], lcfg.GEN_ABBRS),
            "prev_rules": rules.check(dec_prev[r], grid_arr[r], lcfg.GEN_ABBRS)} for r in range(len(layers))]
    SPK = lcfg.GEN_ABBRS.index("SP") + 1
    cmp_rows = []
    for r, n in enumerate(layers):
        on = [a for a, s in zip(lcfg.GEN_ABBRS, sw[r]) if s]
        row = {"slice_layer": n, "switches_on": on,
               "cells_512": {k: {a: int((d[r] == i + 1).sum()) for i, a in enumerate(lcfg.GEN_ABBRS)} for k, d in (("prev_rules", dec_prev), ("raw", dec_raw), ("rules", dec))},
               "spatter_512": {k: spatter_layer(d[r] == SPK, grid_arr[r].astype(bool)) for k, d in (("prev_rules", dec_prev), ("raw", dec_raw), ("rules", dec))}}
        cmp_rows.append(row)
        print(f"   단면 {n:>3} 층  켠 결함 {' '.join(on)}", flush=True)
        for k, name in (("prev_rules", f"{PREV_MAP_RUN} · 규칙"), ("raw", f"{MAP_RUN} · 규칙 없음"), ("rules", f"{MAP_RUN} · 규칙")):
            s, c = row["spatter_512"][k], chk[r][k]
            sp = "Spatter 없음" if s is None else f"Spatter 판의 {s['share']:.3f}% · 조각 {s['comps']:.0f} · 큰 조각에 든 몫 {s['big']:.2f} · 부품 위 {s['on_part']:.3f} · 부품에서 4 칸 안 {s['near_part']:.2f}"
            isps = " · ".join(f"{a} {100 * c[a]['bed_share']:.1f}% ({c[a]['regions']} 영역 · 가장자리 {c[a].get('edge_share', 0):.2f})" for a in ("IS", "PS") if a in c)
            print(f"      {name:<34} 칸 " + " ".join(f"{a} {row['cells_512'][k][a]:,}" for a in lcfg.GEN_ABBRS if row['cells_512'][k][a]) + f"  |  {sp}" + (f"  |  {isps}" if isps else ""), flush=True)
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
    same_bright = all(f"PR-2-1363/{near[n]:07d}" == mp["layers"][r]["bright_from"] for r, n in enumerate(layers))
    photos, secs = {}, {}
    for g in PHOTO_GUIDANCES:
        t0 = time.time()
        photos[g] = draw_layers(pmodel, pdiff, None, None, labels, seeds=[PHOTO_SEED + i for i in range(len(layers))], guidance=g,
                                frame=False, source=src, bright=bri)                                                # (N, 2, 1036, 1036) uint8
        secs[g] = time.time() - t0
        print(f"사진 guidance {g:g}: {len(layers)} 장 {secs[g]:.0f}초  (밝기 입력이 앞의 폴더와 같다 {same_bright})", flush=True)

    # 저장
    (OUT / "maps").mkdir(exist_ok=True); (OUT / "photos").mkdir(exist_ok=True)
    recs = []
    for r, n in enumerate(layers):
        Image.fromarray(PAL[labels[r]]).save(OUT / "maps" / f"L{n:03d}_label.png")
        Image.fromarray(PAL[labels_raw[r]]).save(OUT / "maps" / f"L{n:03d}_label_norules.png")
        rec = {"slice_layer": n, "z_mm": float(index[n]["z_mm"]), "switches_on": [a for a, s in zip(lcfg.GEN_ABBRS, sw[r]) if s],
               "label_px_1036": {AB[c]: int((labels[r] == c).sum()) for c in range(len(AB))},
               "label_px_1036_norules": {AB[c]: int((labels_raw[r] == c).sum()) for c in range(len(AB))},
               "label_px_1036_prev_model": {AB[c]: int((zp["labels"][r] == c).sum()) for c in range(len(AB))},
               "rule_check_512": chk[r],
               "bright_from": f"PR-2-1363/{near[n]:07d}", "bright_in": [float(b) for b in real_bright[near[n]]], "photos": {}}
        pow_m = ndi.binary_erosion(labels[r] == lcfg.POWDER, iterations=5); prt_m = ndi.binary_erosion(labels[r] == lcfg.PRINTED, iterations=3)
        for g in PHOTO_GUIDANCES:
            for v in (0, 1):
                Image.fromarray(photos[g][r, v]).save(OUT / "photos" / f"L{n:03d}_g{g:g}_visible{v}.png")
            rec["photos"][f"g{g:g}"] = {f"v{v}": {"powder_median": float(np.median(photos[g][r, v][pow_m])),
                                                  "printed_median": float(np.median(photos[g][r, v][prt_m])) if prt_m.sum() > 200 else None} for v in (0, 1)}
        recs.append(rec)
    np.savez_compressed(OUT / "generated.npz", layers=np.array(layers), switches=sw, parts=np.stack([parts_out[n] for n in layers]), labels=labels,
                        labels_norules=labels_raw, maps512=dec, maps512_norules=dec_raw,
                        **{f"photos_g{g:g}": photos[g] for g in PHOTO_GUIDANCES})
    ruled = [a for a in lcfg.GEN_ABBRS if rule_table.RULES[a].from_edge]
    meta = {"map_model": {"run": MAP_RUN, "experiment": "gen_label/dscnn_pretrain_gt_finetune", "step": info["step"], "stage": conf.get("stage"), "init": str(conf.get("init")),
                          "weights": "ema", "guidance": MAP_GUIDANCE, "ddim_steps": lcfg.SAMPLE_STEPS, "noise_seed": MAP_NOISE_SEED,
                          "switches": f"앞의 폴더 ({PREV.name}) 의 것 그대로 — HBNU 사람 GT 의 학습 레이어에서 무작위로 뽑은 것",
                          "rules": {"on": True, "side_deg": side, "side_from": [x["key"] for x in rows],
                                    "what": "gen_label/rules — T1 자리 (그릴 때) · T3 SP ↔ OM · D1 SE / OM 의 같은 쪽 · T2 RS 줄 · U1 IS / PS 의 영역 · U2 IS / PS 의 규모 · U3 IS / PS 의 모양 — 판 가장자리에서 굽은 경계로 (그린 뒤)",
                                    "min_bed_share": {a: rule_table.RULES[a].min_bed_share for a in ruled}, "from_edge": ruled, "edges": list(rule_table.REGION_EDGES),
                                    "front": {"aspect": list(rule_table.FRONT_ASPECT), "wave": rule_table.FRONT_WAVE}},
                          "same_as_previous_folder": {"folder": PREV.name, "prev_map_run": PREV_MAP_RUN, "slices_and_switches": True, "part_layouts": same_parts, "side": same_side, "photo_brightness_inputs": same_bright},
                          "norules_maps_equal_slicing_maps_2026-12-14": same_other},
            "photo_model": {"run": PHOTO_RUN, "step": int(ck.get("step", 0)), "source": SOURCE, "guidances": list(PHOTO_GUIDANCES), "seed": PHOTO_SEED, "frame": False,
                            "seconds": {f"g{g:g}": round(s, 1) for g, s in secs.items()}},
            "slice_dir": str(SLICE_DIR.relative_to(lcfg.PROJECT_ROOT)), "layers": recs}
    (OUT / "generated.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    (OUT / "model_compare.json").write_text(json.dumps({"what": "512² 의 맵에서 — prev_rules = map_c8_s512 · 규칙 전부 (앞의 폴더), raw = finetune_gt_s512 · 규칙 없음, rules = finetune_gt_s512 · 규칙 전부",
                                                        "layers": cmp_rows}, indent=1, ensure_ascii=False))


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
    d.text((left, 10), "HBNU 슬라이싱 단면 → 결함 맵 (두 단계 학습 모델 finetune_gt_s512 · 결함 생성 규칙 전부) → 사진  (생성 모델 둘을 이어 그린 것 — 진짜 사진은 한 화소도 쓰지 않았다)", fill=(0, 0, 0), font=f_t)
    mm, pm = meta["map_model"], meta["photo_model"]
    d.text((left, 58), f"결함 맵: gen_label/dscnn_pretrain_gt_finetune · {mm['run']} (DSCNN 예측 전 층 → 사람 GT · guidance {mm['guidance']:g} · 규칙 전부 — SE / OM 의 쪽 {mm['rules']['side_deg']:+.0f}° · IS 40% · PS 20% 이상 · 가장자리에서)      사진: gen_photo/ornl_hbnu_gt · {pm['run']} (장비 {pm['source']} · 밝기 입력 = 공정 PR-2-1363 의 것"
                       + (f" · guidance {guidances[0]:g})" if one else ")") + f"      사진은 표시만 {gain:.1f} 배 밝게 (저장한 사진은 원래 밝기)", fill=(60, 60, 60), font=f_s)
    x = left                                                                # 범례
    for c, t in enumerate(NAMES):
        d.rectangle([x, 100, x + 26, 126], fill=tuple(int(v) for v in PAL[c]), outline=(0, 0, 0))
        d.text((x + 34, 97), t, fill=(40, 40, 40), font=f_s)
        x += 34 + int(d.textlength(t, font=f_s)) + 26
    heads = ["① 슬라이싱 단면 (부품 배치)", "② 만든 결함 맵 (규칙 전부)"]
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


def _legend(d, left, f_s, y=100):
    x = left
    for c, t in enumerate(NAMES):
        d.rectangle([x, y, x + 26, y + 26], fill=tuple(int(v) for v in PAL[c]), outline=(0, 0, 0))
        d.text((x + 34, y - 3), t, fill=(40, 40, 40), font=f_s)
        x += 34 + int(d.textlength(t, font=f_s)) + 26


def _sp_note(s) -> str:
    return "Spatter 없음" if s is None else f"SP 판의 {s['share']:.2f}% · 조각 {s['comps']:.0f} · 큰 조각 몫 {s['big']:.2f} · 부품 위 {s['on_part']:.2f}"


def compare_sheet(path: Path, g: float = 2.0, cell: int = 420):
    """결함 맵 모델 둘을 나란히 — 레이어마다 [단면 · 맵 (map_c8_s512, 규칙) · 맵 (finetune, 규칙 없음) · 맵 (finetune, 규칙) · 용융 직후 (c8 · finetune) · 도포 직후 (c8 · finetune)].
    map_c8_s512 쪽의 맵 · 사진은 앞의 폴더의 것 (같은 단면 · 스위치 · 잡음 · 규칙 · 사진 seed)."""
    z, zp = np.load(OUT / "generated.npz"), np.load(PREV / "generated.npz")
    meta, cmpj = json.loads((OUT / "generated.json").read_text()), json.loads((OUT / "model_compare.json").read_text())["layers"]
    layers, parts, labels, labels_raw, labels_prev = z["layers"], z["parts"], z["labels"], z["labels_norules"], zp["labels"]
    ph, ph_prev = z[f"photos_g{g:g}"], zp[f"photos_g{g:g}"]
    gain = float(min(4.0, 245.0 / np.percentile(np.concatenate([ph.ravel()[::7], ph_prev.ravel()[::7]]), 99.7)))
    f_t, f_h, f_c, f_s = font(34, True), font(21, True), font(20), font(20)
    gap, left, top, head, rowcap = 10, 14, 150, 44, 66
    A, B = PREV_MAP_RUN, MAP_RUN
    heads = ["① 슬라이싱 단면", f"② 맵 — {A} · 규칙 전부", f"② 맵 — {B} · 규칙 없음 (참고)", f"② 맵 — {B} · 규칙 전부",
             f"③ 용융 직후 — {A}", f"③ 용융 직후 — {B}", f"③ 도포 직후 — {A}", f"③ 도포 직후 — {B}"]
    W = left * 2 + len(heads) * cell + (len(heads) - 1) * gap
    H = top + head + len(layers) * (rowcap + cell + 14) + 10
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    mm, pm = meta["map_model"], meta["photo_model"]
    d.text((left, 10), f"결함 맵 모델 둘 — {A} (한 번에 학습) / {B} (DSCNN 예측 전 층 → 사람 GT)   같은 단면 · 스위치 · 처음 잡음 · 규칙 · 사진 seed — 달라진 것은 결함 맵 모델뿐이다", fill=(0, 0, 0), font=f_t)
    d.text((left, 58), f"결함 맵: guidance {mm['guidance']:g} · 결함 생성 규칙 전부 (SE / OM 의 쪽 {mm['rules']['side_deg']:+.0f}° · RS 줄 · IS / PS 는 한두 영역 · IS 40% · PS 20% 이상 · 판 가장자리에서 굽은 경계로)"
                       f"      사진: {pm['run']} (장비 {pm['source']} · guidance {g:g}) · 표시만 {gain:.1f} 배 밝게      사진은 규칙 전부의 맵으로 그린 것이다", fill=(60, 60, 60), font=f_s)
    _legend(d, left, f_s)
    for c, h in enumerate(heads):
        size = 21
        while size > 12 and d.textlength(h, font=font(size, True)) > cell - 4:
            size -= 1
        d.text((left + c * (cell + gap), top + 4), h, fill=(0, 0, 0), font=font(size, True))

    def fit(a: np.ndarray, mode) -> Image.Image:
        return Image.fromarray(a).resize((cell, cell), mode)

    def shown(a: np.ndarray) -> np.ndarray:
        return np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    def text_fit(xy, t: str, fill, size: int = 20):                        # 칸의 너비를 넘으면 글자를 줄인다
        while size > 11 and d.textlength(t, font=font(size)) > cell - 4:
            size -= 1
        d.text(xy, t, fill=fill, font=font(size))

    for r, n in enumerate(layers):
        rec, cr = meta["layers"][r], cmpj[r]
        y = top + head + r * (rowcap + cell + 14)
        d.text((left, y + 4), f"단면 {int(n)} 층", fill=(0, 0, 130), font=f_h)
        d.text((left, y + 34), "켠 결함: " + " ".join(rec["switches_on"]), fill=(60, 60, 60), font=f_c)
        for c, key, pxkey, col in ((1, "prev_rules", "label_px_1036_prev_model", (150, 60, 0)), (2, "raw", "label_px_1036_norules", (90, 90, 90)), (3, "rules", "label_px_1036", (0, 110, 40))):
            px = rec[pxkey]
            text_fit((left + c * (cell + gap), y + 4), " · ".join(f"{a} {px[a]:,}" for a in rec["switches_on"]) + " px", (60, 60, 60))
            text_fit((left + c * (cell + gap), y + 34), _sp_note(cr["spatter_512"][key]), col)
        yy = y + rowcap
        cells = [fit(np.where(parts[r], 235, 30).astype(np.uint8), Image.BOX).convert("RGB"), fit(PAL[labels_prev[r]], Image.NEAREST),
                 fit(PAL[labels_raw[r]], Image.NEAREST), fit(PAL[labels[r]], Image.NEAREST)]
        for v in (0, 1):
            cells += [fit(shown(ph_prev[r, v]), Image.LANCZOS).convert("RGB"), fit(shown(ph[r, v]), Image.LANCZOS).convert("RGB")]
        for c, t in enumerate(cells):
            im.paste(t, (left + c * (cell + gap), yy))
    im.save(path)
    print(f"시트 {path.name}  {im.size}  표시 배율 {gain:.2f}", flush=True)


def spatter_zoom_sheet(path: Path, g: float = 2.0, win: int = 230, cell: int = 460):
    """Spatter 가 가장 많이 모인 창 (두 모델의 Spatter 를 모델마다 제 양으로 나눠 더해 고른다 — 두 모델이 같은 창) 을 키워 나란히 — [맵 · 용융 직후 · 도포 직후] × [map_c8_s512 · finetune_gt_s512]. 둘 다 규칙 전부.
    Spatter 를 켜지 않은 층은 결함 전체가 모인 창."""
    from scipy import ndimage as ndi
    z, zp = np.load(OUT / "generated.npz"), np.load(PREV / "generated.npz")
    meta, cmpj = json.loads((OUT / "generated.json").read_text()), json.loads((OUT / "model_compare.json").read_text())["layers"]
    layers, labels, labels_prev = z["layers"], z["labels"], zp["labels"]
    ph, ph_prev = z[f"photos_g{g:g}"], zp[f"photos_g{g:g}"]
    gain = float(min(4.0, 245.0 / np.percentile(np.concatenate([ph.ravel()[::7], ph_prev.ravel()[::7]]), 99.7)))
    SPC, S = AB.index("SP"), labels.shape[1]
    A, B = PREV_MAP_RUN, MAP_RUN
    f_t, f_h, f_c, f_s = font(32, True), font(21, True), font(20), font(20)
    gap, left, top, head, rowcap = 10, 14, 150, 44, 66
    heads = [f"맵 — {A}", f"맵 — {B}", f"용융 직후 — {A}", f"용융 직후 — {B}", f"도포 직후 — {A}", f"도포 직후 — {B}"]
    W = left * 2 + len(heads) * cell + (len(heads) - 1) * gap
    H = top + head + len(layers) * (rowcap + cell + 14) + 10
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((left, 10), f"Spatter 가 모인 곳의 확대 ({win} × {win} 화소의 창 — 1036² 의 맵에서) — {A} / {B}, 둘 다 규칙 전부", fill=(0, 0, 0), font=f_t)
    d.text((left, 58), f"두 모델이 같은 창이다 (두 맵의 Spatter 를 모델마다 제 양으로 나눠 더해 가장 많이 모인 자리). 사진: {meta['photo_model']['run']} (guidance {g:g}) · 표시만 {gain:.1f} 배 밝게      글의 Spatter 수치는 판 전체 (512² 의 맵) 의 것이다", fill=(60, 60, 60), font=f_s)
    _legend(d, left, f_s)
    for c, h in enumerate(heads):
        d.text((left + c * (cell + gap), top + 4), h, fill=(0, 0, 0), font=f_h)
    for r, n in enumerate(layers):
        rec, cr = meta["layers"][r], cmpj[r]
        sp_on = "SP" in rec["switches_on"]
        ma, mb = ((labels_prev[r] == SPC), (labels[r] == SPC)) if sp_on else ((labels_prev[r] >= 2) & (labels_prev[r] != AB.index("IS")), (labels[r] >= 2) & (labels[r] != AB.index("IS")))
        m = ma / max(int(ma.sum()), 1) + mb / max(int(mb.sum()), 1)        # 모델마다 제 양으로 나눠 더한다 — Spatter 를 많이 그린 쪽이 창을 혼자 정하지 않게
        dens = ndi.uniform_filter(m, win, mode="constant")
        cy, cx = np.unravel_index(int(dens.argmax()), dens.shape)
        y1, x1 = int(np.clip(cy - win // 2, 0, S - win)), int(np.clip(cx - win // 2, 0, S - win))
        sl = (slice(y1, y1 + win), slice(x1, x1 + win))
        y = top + head + r * (rowcap + cell + 14)
        d.text((left, y + 4), f"단면 {int(n)} 층   켠 결함: {' '.join(rec['switches_on'])}" + ("" if sp_on else "   (Spatter 를 켜지 않은 층 — 결함이 모인 창)"), fill=(0, 0, 130), font=f_h)
        d.text((left, y + 34), f"{A}: {_sp_note(cr['spatter_512']['prev_rules'])}", fill=(150, 60, 0), font=f_c)
        d.text((left + 3 * (cell + gap), y + 34), f"{B}: {_sp_note(cr['spatter_512']['rules'])}", fill=(0, 110, 40), font=f_c)
        yy = y + rowcap
        cells = [Image.fromarray(PAL[labels_prev[r][sl]]).resize((cell, cell), Image.NEAREST), Image.fromarray(PAL[labels[r][sl]]).resize((cell, cell), Image.NEAREST)]
        for v in (0, 1):
            for p in (ph_prev, ph):
                cells.append(Image.fromarray(np.clip(p[r, v][sl].astype(np.float32) * gain, 0, 255).astype(np.uint8)).resize((cell, cell), Image.BICUBIC).convert("RGB"))
        for c, t in enumerate(cells):
            im.paste(t, (left + c * (cell + gap), yy))
    im.save(path)
    print(f"시트 {path.name}  {im.size}  표시 배율 {gain:.2f}", flush=True)


def photo_contrast(g: float = 2.0):
    """⑥ 사진에서 결함 영역이 그 밖의 분말 (부품 위의 결함은 부품) 과 얼마나 다른가 — 영역의 중앙값 − 바탕의 중앙값 (원래 밝기의 단계). 두 모델의 맵으로 그린 사진에서."""
    from scipy import ndimage as ndi
    z, zp = np.load(OUT / "generated.npz"), np.load(PREV / "generated.npz")
    meta = json.loads((OUT / "generated.json").read_text())
    res = []
    for r, n in enumerate(z["layers"]):
        for a in meta["layers"][r]["switches_on"]:
            row = {"slice_layer": int(n), "defect": a}
            for key, lab, ph in (("prev_model", zp["labels"][r], zp[f"photos_g{g:g}"][r]), ("this_model", z["labels"][r], z[f"photos_g{g:g}"][r])):
                m = lab == AB.index(a)
                core = ndi.binary_erosion(m, iterations=5 if a in ("IS", "PS") else 1)
                base_c = lcfg.PRINTED if a in ("SE", "OM") else lcfg.POWDER
                base = ndi.binary_erosion(lab == base_c, iterations=3)
                if core.sum() < 50:
                    row[key] = {"px": int(m.sum())}
                    continue
                row[key] = {"px": int(m.sum()), "base": "printed" if base_c == lcfg.PRINTED else "powder",
                            **{f"v{v}": {"defect_median": float(np.median(ph[v][core])), "base_median": float(np.median(ph[v][base])), "diff": float(np.median(ph[v][core]) - np.median(ph[v][base]))} for v in (0, 1)}}
            res.append(row)

            def t(k):
                x = row[k]
                return f"{x['px']:,} px " + (f"용융 직후 {x['v0']['diff']:+.0f} · 도포 직후 {x['v1']['diff']:+.0f}" if "v0" in x else "(너무 적다)")
            print(f"   단면 {int(n):>3} 층 {a}: {PREV_MAP_RUN} — {t('prev_model')}  |  {MAP_RUN} — {t('this_model')}", flush=True)
    (OUT / "photo_contrast.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if "--sheet-only" not in sys.argv:
        generate()
    sheet((2.0,), OUT / "sheet_photo_g2.png")                                # 한 장으로 보는 시트 — 사진은 guidance 2 (모델의 기본값)
    compare_sheet(OUT / "sheet_model_compare.png")                           # 결함 맵 모델 둘 — 맵과 사진을 나란히
    spatter_zoom_sheet(OUT / "sheet_spatter_zoom.png")                       # Spatter 가 모인 곳의 확대 — 두 모델
    photo_contrast()
