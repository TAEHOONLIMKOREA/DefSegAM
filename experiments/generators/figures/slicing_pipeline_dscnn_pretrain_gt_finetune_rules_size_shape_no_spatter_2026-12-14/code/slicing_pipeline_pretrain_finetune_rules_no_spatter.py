"""HBNU 슬라이싱 단면 → 결함 맵 (두 단계 학습 모델 `finetune_gt_s512` · 결함 생성 규칙 전부 · **Spatter 는 빼고**) → 사진 두 장 (짧은 점검 — 저장소 코드가 아니다. 2026-12-14, 사용자 요청).

`../slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_2026-12-14/` 를 **Spatter 만 빼고 다시** 돌린 것이다. 단면 다섯 장 · 나머지 스위치 · 처음 잡음 · guidance · 쪽 · 규칙 · 사진의 모델과 seed 가 모두 그쪽과 같다.
Spatter 를 빼는 법은 둘을 함께 건다 (다시 학습하지 않는다 — 그릴 때만):
  (가) Spatter 의 스위치를 끈다 (모델의 조건 — "이 맵에는 Spatter 가 없다")
  (나) 그리는 50 단계마다 Spatter 채널을 모든 칸에서 끈다 (자리의 규칙 T1 과 같은 장치 `sample_maps(allowed=…)` 에 Spatter 의 허용 칸을 비워 준다) — 스위치를 꺼도 모델이 그리는 일이 있어서 (뺀 레이어 점검: guidance 4 에서 끈 Spatter 가 나오는 맵 3%)
(가) 만 건 맵도 한 번 그려 Spatter 가 얼마나 남는지 센다 (참고 — 사진은 (가) + (나) 의 맵으로만 그린다).

  ③ `finetune_gt_s512` : 부품 배치 + 스위치 (Spatter 끔) → 결함 맵 — 규칙 전부 (T1 · T3 · D1 · T2 · U1 · U2 · U3). 부품 밖에 그려진 OM 은 Spatter 로 다시 읽지 않고 지운다 (T3 은 켠 결함으로만 다시 읽는다)
  ④ `fill_w256_cond_gtall` : 그 라벨 맵 + 장비 (hbnu_mc2) + 밝기 → 사진 두 장 (1036², 진짜 화소 없이, guidance 2)
  ⑤ 시트 — `sheet_photo_g2.png` (레이어마다 [단면 · 결함 맵 · 사진 둘] 과 확대) · `sheet_spatter_compare.png` (Spatter 있음 / 없음 — 맵과 사진을 나란히. 있는 쪽은 그쪽 폴더의 것)
  ⑥ 수치 — 결함마다의 칸 수 (Spatter 있음 / 스위치만 끔 / 스위치 + 채널) · 사진의 밝기 차 — `spatter_compare.json` · `photo_contrast.json`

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
PREV = OUT.parent / "slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_2026-12-14"   # 같은 모델 · 같은 규칙으로 Spatter 를 넣어 그린 것 — 같은 단면 · 잡음 · 쪽 · 사진 seed
SIDE_KEY = "PR-2-1363/"                                                    # 쪽을 가져올 공정 — 단면이 이 공정의 배치다
SLICE_DIR = lcfg.PROJECT_ROOT / "Data" / "HBNU" / "Slicing_Img" / "20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm"
BRIGHT_JSON = pcfg.FIGURE_DIR / "fill_w256_cond_gtall" / "code" / "noframe_check_2026-12-04" / "noframe_check.json"      # PR-2-1363 의 층별 밝기 (사진 두 장의 중앙값)

MAP_RUN, PHOTO_RUN = "finetune_gt_s512", "fill_w256_cond_gtall"
DROP = "SP"                                       # 빼는 결함 — Spatter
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
    from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.models.diffusion import Diffusion as MapDiffusion, decode, sample_maps
    from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.sampling.draw import (apply_rules, compose_label, cond_from_part, draw_maps, load_model,
                                                                                                   part_to_grid, rule_masks)
    from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules
    from DefSeg_AM.experiments.generators.gen_label.rules import defect_rules as rule_table
    from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.sampling.fill import load_generator
    from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.synth.layer import draw_layers

    device = torch.device("cuda")
    K = lcfg.GEN_ABBRS.index(DROP)                                          # 스위치 · 채널의 순번. 맵의 값은 K + 1

    # ① 단면 · 스위치 — 앞의 폴더의 것에서 Spatter 만 끈다
    zp, mp = np.load(PREV / "generated.npz"), json.loads((PREV / "generated.json").read_text())
    layers, sw_prev = [int(n) for n in zp["layers"]], zp["switches"].astype(np.int64)
    sw = sw_prev.copy(); sw[:, K] = 0
    with open(SLICE_DIR / "index.csv", encoding="utf-8-sig") as f:
        index = {int(r["layer"]): r for r in csv.DictReader(f)}
    print(f"단면 (앞의 폴더와 같은 것): {layers}  |  Spatter 의 스위치를 끈 층: {[n for n, s in zip(layers, sw_prev) if s[K]]}", flush=True)

    # ② 부품 배치
    parts_full = {n: place_slice(n) for n in layers}
    size, out = lcfg.MAP_SIZE, lcfg.OUT_SIZE
    grids = {n: part_to_grid(parts_full[n], size) for n in layers}
    parts_out = {n: part_to_grid(parts_full[n], out) for n in layers}
    same_parts = bool((np.stack([parts_out[n] for n in layers]) == zp["parts"]).all())

    # ③ 결함 맵
    model, info = load_model(lcfg.ckpt_dir(MAP_RUN) / "last.pt", device)
    side = float(mp["map_model"]["rules"]["side_deg"])                       # 앞의 폴더와 같은 쪽 (공정 PR-2-1363 의 진짜 라벨 세 층의 평균)
    grid_arr = np.stack([grids[n] for n in layers])
    diff = MapDiffusion(lcfg.T_STEPS, device)
    sides = [side] * len(layers)

    def draw(switches: np.ndarray, block: bool) -> np.ndarray:
        """규칙 전부로 그린다 — `draw_maps(use_rules=True)` 와 같은 순서 (다섯 장이 한 묶음). block = Spatter 채널을 모든 칸에서 끈다."""
        gen = torch.Generator(device=device); gen.manual_seed(MAP_NOISE_SEED)
        cond = torch.cat([cond_from_part(p, device) for p in grid_arr])
        allowed = rule_masks(grid_arr, device)
        if block:
            allowed[:, K] = False
        with torch.no_grad():
            dec = decode(sample_maps(model, diff, cond, torch.from_numpy(switches).long().to(device), steps=lcfg.SAMPLE_STEPS, guidance=MAP_GUIDANCE,
                                     generator=gen, amp=True, allowed=allowed)).cpu().numpy()
        return np.stack([apply_rules(d, p, sd, w) for d, p, sd, w in zip(dec, grid_arr, sides, switches)])

    t0 = time.time()
    gen = torch.Generator(device=device); gen.manual_seed(MAP_NOISE_SEED)
    dec_ref = draw_maps(model, diff, grid_arr, sw_prev, steps=lcfg.SAMPLE_STEPS, guidance=MAP_GUIDANCE, generator=gen, amp=True, use_rules=True, sides=sides)
    same_ref = bool((dec_ref == zp["maps512"]).all() and (draw(sw_prev, False) == zp["maps512"]).all())      # Spatter 를 켠 채 다시 그린 맵 = 앞의 폴더의 맵 (이 스크립트의 그리기가 같은 것인지)
    dec_sw, dec = draw(sw, False), draw(sw, True)                            # (가) 스위치만 · (가) + (나)
    assert int((dec == K + 1).sum()) == 0
    labels = np.stack([compose_label(dec[r], parts_out[n]) for r, n in enumerate(layers)]).astype(np.uint8)          # (N, 1036, 1036) pbf-2026.11
    labels_sw = np.stack([compose_label(dec_sw[r], parts_out[n]) for r, n in enumerate(layers)]).astype(np.uint8)
    dec_prev = zp["maps512"]
    print(f"결함 맵 {len(layers)} 장 × 4 {time.time() - t0:.0f}초  |  앞의 폴더와: 부품 배치 {same_parts} · Spatter 를 켠 채 다시 그린 맵이 칸까지 같다 {same_ref}", flush=True)
    chk = [{"with_sp": rules.check(dec_prev[r], grid_arr[r], lcfg.GEN_ABBRS), "switch_only": rules.check(dec_sw[r], grid_arr[r], lcfg.GEN_ABBRS),
            "no_sp": rules.check(dec[r], grid_arr[r], lcfg.GEN_ABBRS)} for r in range(len(layers))]
    cmp_rows = []
    for r, n in enumerate(layers):
        on_prev, on = [a for a, s in zip(lcfg.GEN_ABBRS, sw_prev[r]) if s], [a for a, s in zip(lcfg.GEN_ABBRS, sw[r]) if s]
        others = [i + 1 for i in range(len(lcfg.GEN_ABBRS)) if i != K]
        row = {"slice_layer": n, "switches_on_before": on_prev, "switches_on": on,
               "cells_512": {k: {a: int((d[r] == i + 1).sum()) for i, a in enumerate(lcfg.GEN_ABBRS)} for k, d in (("with_sp", dec_prev), ("switch_only", dec_sw), ("no_sp", dec))},
               "other_defects_iou_vs_with_sp": {a: (lambda x, y: float((x & y).sum() / max((x | y).sum(), 1)) if (x | y).any() else None)(dec_prev[r] == i + 1, dec[r] == i + 1)
                                                for i, a in enumerate(lcfg.GEN_ABBRS) if i != K},
               "switch_only_equals_blocked_outside_sp": bool((np.where(dec_sw[r] == K + 1, 0, dec_sw[r]) == dec[r]).all())}
        cmp_rows.append(row)
        print(f"   단면 {n:>3} 층  켠 결함 {' '.join(on_prev)} → {' '.join(on)}", flush=True)
        for k, name in (("with_sp", "Spatter 있음 (앞의 폴더)"), ("switch_only", "스위치만 끔"), ("no_sp", "스위치 + 채널")):
            c = chk[r][k]
            isps = " · ".join(f"{a} {100 * c[a]['bed_share']:.1f}% ({c[a]['regions']} 영역)" for a in ("IS", "PS") if a in c)
            print(f"      {name:<22} 칸 " + " ".join(f"{a} {row['cells_512'][k][a]:,}" for a in lcfg.GEN_ABBRS if row['cells_512'][k][a]) + (f"  |  {isps}" if isps else ""), flush=True)
        print("      다른 결함이 Spatter 있는 맵과 겹치는 정도 (IoU): " + " · ".join(f"{a} {v:.2f}" for a, v in row["other_defects_iou_vs_with_sp"].items() if v is not None)
              + f"  |  스위치만 끈 맵에서 Spatter 를 지운 것 = 채널까지 끈 맵: {row['switch_only_equals_blocked_outside_sp']}", flush=True)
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
        rec = {"slice_layer": n, "z_mm": float(index[n]["z_mm"]), "switches_on": cmp_rows[r]["switches_on"], "switches_on_before": cmp_rows[r]["switches_on_before"],
               "label_px_1036": {AB[c]: int((labels[r] == c).sum()) for c in range(len(AB))},
               "label_px_1036_switch_only": {AB[c]: int((labels_sw[r] == c).sum()) for c in range(len(AB))},
               "label_px_1036_with_sp": {AB[c]: int((zp["labels"][r] == c).sum()) for c in range(len(AB))},
               "rule_check_512": chk[r],
               "bright_from": f"PR-2-1363/{near[n]:07d}", "bright_in": [float(b) for b in real_bright[near[n]]], "photos": {}}
        pow_m = ndi.binary_erosion(labels[r] == lcfg.POWDER, iterations=5); prt_m = ndi.binary_erosion(labels[r] == lcfg.PRINTED, iterations=3)
        for g in PHOTO_GUIDANCES:
            for v in (0, 1):
                Image.fromarray(photos[g][r, v]).save(OUT / "photos" / f"L{n:03d}_g{g:g}_visible{v}.png")
            rec["photos"][f"g{g:g}"] = {f"v{v}": {"powder_median": float(np.median(photos[g][r, v][pow_m])),
                                                  "printed_median": float(np.median(photos[g][r, v][prt_m])) if prt_m.sum() > 200 else None} for v in (0, 1)}
        recs.append(rec)
    np.savez_compressed(OUT / "generated.npz", layers=np.array(layers), switches=sw, switches_before=sw_prev, parts=np.stack([parts_out[n] for n in layers]), labels=labels,
                        labels_switch_only=labels_sw, maps512=dec, maps512_switch_only=dec_sw,
                        **{f"photos_g{g:g}": photos[g] for g in PHOTO_GUIDANCES})
    ruled = [a for a in lcfg.GEN_ABBRS if rule_table.RULES[a].from_edge]
    meta = {"map_model": {"run": MAP_RUN, "experiment": "gen_label/dscnn_pretrain_gt_finetune", "step": info["step"], "weights": "ema", "guidance": MAP_GUIDANCE,
                          "ddim_steps": lcfg.SAMPLE_STEPS, "noise_seed": MAP_NOISE_SEED,
                          "dropped": {"defect": DROP, "how": "(가) 스위치를 끈다 + (나) 그리는 단계마다 그 채널을 모든 칸에서 끈다 (sample_maps 의 allowed). 다시 학습하지 않았다"},
                          "switches": f"앞의 폴더 ({PREV.name}) 의 것에서 {DROP} 만 끈 것",
                          "rules": {"on": True, "side_deg": side,
                                    "what": "gen_label/rules — T1 자리 (그릴 때) · T3 SP ↔ OM (켠 결함으로만 — 부품 밖의 OM 은 지운다) · D1 SE / OM 의 같은 쪽 · T2 RS 줄 · U1 · U2 · U3 IS / PS 의 영역 · 규모 · 모양 (그린 뒤)",
                                    "min_bed_share": {a: rule_table.RULES[a].min_bed_share for a in ruled}, "from_edge": ruled, "edges": list(rule_table.REGION_EDGES)},
                          "same_as_previous_folder": {"folder": PREV.name, "part_layouts": same_parts, "redrawn_with_sp_equals_saved_maps": same_ref, "photo_brightness_inputs": same_bright}},
            "photo_model": {"run": PHOTO_RUN, "step": int(ck.get("step", 0)), "source": SOURCE, "guidances": list(PHOTO_GUIDANCES), "seed": PHOTO_SEED, "frame": False,
                            "seconds": {f"g{g:g}": round(s, 1) for g, s in secs.items()}},
            "slice_dir": str(SLICE_DIR.relative_to(lcfg.PROJECT_ROOT)), "layers": recs}
    (OUT / "generated.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    (OUT / "spatter_compare.json").write_text(json.dumps({"what": "512² 의 맵에서 — with_sp = Spatter 를 켠 것 (앞의 폴더), switch_only = Spatter 의 스위치만 끈 것, no_sp = 스위치 + 채널 (사진을 그린 맵). 모두 규칙 전부",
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
    d.text((left, 10), "HBNU 슬라이싱 단면 → 결함 맵 (finetune_gt_s512 · 결함 생성 규칙 전부 · Spatter 는 빼고) → 사진  (생성 모델 둘을 이어 그린 것 — 진짜 사진은 한 화소도 쓰지 않았다)", fill=(0, 0, 0), font=f_t)
    mm, pm = meta["map_model"], meta["photo_model"]
    d.text((left, 58), f"결함 맵: gen_label/dscnn_pretrain_gt_finetune · {mm['run']} (DSCNN 예측 전 층 → 사람 GT · guidance {mm['guidance']:g} · 규칙 전부 — SE / OM 의 쪽 {mm['rules']['side_deg']:+.0f}° · IS 40% · PS 20% 이상 · 가장자리에서)      사진: gen_photo/ornl_hbnu_gt · {pm['run']} (장비 {pm['source']} · 밝기 입력 = 공정 PR-2-1363 의 것"
                       + (f" · guidance {guidances[0]:g})" if one else ")") + f"      사진은 표시만 {gain:.1f} 배 밝게 (저장한 사진은 원래 밝기)", fill=(60, 60, 60), font=f_s)
    x = left                                                                # 범례
    for c, t in enumerate(NAMES):
        d.rectangle([x, 100, x + 26, 126], fill=tuple(int(v) for v in PAL[c]), outline=(0, 0, 0))
        d.text((x + 34, 97), t, fill=(40, 40, 40), font=f_s)
        x += 34 + int(d.textlength(t, font=f_s)) + 26
    heads = ["① 슬라이싱 단면 (부품 배치)", "② 만든 결함 맵 (규칙 전부 · Spatter 없음)"]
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
        d.text((left + cell + gap, y + 8), "넣은 결함 (Spatter 뺌): " + " · ".join(f"{a} {px[a]:,} px" for a in rec["switches_on"]), fill=(60, 60, 60), font=f_c)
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


def compare_sheet(path: Path, g: float = 2.0, cell: int = 480):
    """Spatter 있음 / 없음 — 레이어마다 [단면 · 맵 (있음) · 맵 (없음) · 용융 직후 (있음 · 없음) · 도포 직후 (있음 · 없음)]. 있는 쪽의 맵 · 사진은 앞의 폴더의 것 (같은 모델 · 규칙 · 잡음 · 사진 seed)."""
    z, zp = np.load(OUT / "generated.npz"), np.load(PREV / "generated.npz")
    meta, cmpj = json.loads((OUT / "generated.json").read_text()), json.loads((OUT / "spatter_compare.json").read_text())["layers"]
    layers, parts, labels, labels_prev = z["layers"], z["parts"], z["labels"], zp["labels"]
    ph, ph_prev = z[f"photos_g{g:g}"], zp[f"photos_g{g:g}"]
    gain = float(min(4.0, 245.0 / np.percentile(np.concatenate([ph.ravel()[::7], ph_prev.ravel()[::7]]), 99.7)))
    f_t, f_h, f_c, f_s = font(34, True), font(22, True), font(20), font(20)
    gap, left, top, head, rowcap = 10, 14, 150, 44, 66
    heads = ["① 슬라이싱 단면", "② 결함 맵 — Spatter 있음", "② 결함 맵 — Spatter 없음", "③ 용융 직후 — Spatter 있음", "③ 용융 직후 — Spatter 없음", "③ 도포 직후 — Spatter 있음", "③ 도포 직후 — Spatter 없음"]
    W = left * 2 + len(heads) * cell + (len(heads) - 1) * gap
    H = top + head + len(layers) * (rowcap + cell + 14) + 10
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    mm, pm = meta["map_model"], meta["photo_model"]
    d.text((left, 10), "Spatter — 넣고 / 빼고  (같은 결함 맵 모델 finetune_gt_s512 · 같은 단면 · 처음 잡음 · 규칙 전부 · 사진 seed — 달라진 것은 Spatter 를 뺀 것뿐이다)", fill=(0, 0, 0), font=f_t)
    d.text((left, 58), f"Spatter 를 빼는 법: 스위치를 끄고, 그리는 단계마다 Spatter 채널을 모든 칸에서 끈다 (다시 학습하지 않았다)      결함 맵: guidance {mm['guidance']:g}"
                       f"      사진: {pm['run']} (장비 {pm['source']} · guidance {g:g}) · 표시만 {gain:.1f} 배 밝게", fill=(60, 60, 60), font=f_s)
    _legend(d, left, f_s)
    for c, h in enumerate(heads):
        d.text((left + c * (cell + gap), top + 4), h, fill=(0, 0, 0), font=f_h)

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
        text_fit((left, y + 34), "켠 결함: " + " ".join(rec["switches_on_before"]) + " → " + " ".join(rec["switches_on"]), (60, 60, 60))
        for c, pxkey, ons, col in ((1, "label_px_1036_with_sp", rec["switches_on_before"], (150, 60, 0)), (2, "label_px_1036", rec["switches_on_before"], (0, 110, 40))):
            px = rec[pxkey]
            text_fit((left + c * (cell + gap), y + 4), " · ".join(f"{a} {px[a]:,}" for a in ons) + " px", col)
        iou = cr["other_defects_iou_vs_with_sp"]
        text_fit((left + 2 * (cell + gap), y + 34), "Spatter 있는 맵과의 겹침 (IoU): " + " · ".join(f"{a} {v:.2f}" for a, v in iou.items() if v is not None), (90, 90, 90))
        yy = y + rowcap
        cells = [fit(np.where(parts[r], 235, 30).astype(np.uint8), Image.BOX).convert("RGB"), fit(PAL[labels_prev[r]], Image.NEAREST), fit(PAL[labels[r]], Image.NEAREST)]
        for v in (0, 1):
            cells += [fit(shown(ph_prev[r, v]), Image.LANCZOS).convert("RGB"), fit(shown(ph[r, v]), Image.LANCZOS).convert("RGB")]
        for c, t in enumerate(cells):
            im.paste(t, (left + c * (cell + gap), yy))
    im.save(path)
    print(f"시트 {path.name}  {im.size}  표시 배율 {gain:.2f}", flush=True)


def photo_contrast(g: float = 2.0):
    """⑥ 사진에서 결함 화소가 바탕 (분말, SE · OM 은 부품) 과 얼마나 다른가 — 중앙값의 차 (원래 밝기의 단계). Spatter 있음 (앞의 폴더) / 없음.
    그리고 앞의 폴더에서 Spatter 였던 자리가 이번 사진에서는 어떤가 (그 자리가 이번 맵에서 분말인 화소만)."""
    from scipy import ndimage as ndi
    z, zp = np.load(OUT / "generated.npz"), np.load(PREV / "generated.npz")
    meta = json.loads((OUT / "generated.json").read_text())
    SPC = AB.index("SP")
    res = []
    for r, n in enumerate(z["layers"]):
        for a in meta["layers"][r]["switches_on"]:
            row = {"slice_layer": int(n), "defect": a}
            for key, lab, ph in (("with_sp", zp["labels"][r], zp[f"photos_g{g:g}"][r]), ("no_sp", z["labels"][r], z[f"photos_g{g:g}"][r])):
                m = lab == AB.index(a)
                core = ndi.binary_erosion(m, iterations=5 if a in ("IS", "PS") else 1)
                base_c = lcfg.PRINTED if a in ("SE", "OM") else lcfg.POWDER
                base = ndi.binary_erosion(lab == base_c, iterations=3)
                row[key] = {"px": int(m.sum())} if core.sum() < 50 else {"px": int(m.sum()), **{f"v{v}": float(np.median(ph[v][core]) - np.median(ph[v][base])) for v in (0, 1)}}
            res.append(row)

            def t(k):
                x = row[k]
                return f"{x['px']:,} px " + (f"용융 직후 {x['v0']:+.0f} · 도포 직후 {x['v1']:+.0f}" if "v0" in x else "(너무 적다)")
            print(f"   단면 {int(n):>3} 층 {a}: Spatter 있음 — {t('with_sp')}  |  없음 — {t('no_sp')}", flush=True)
        was = (zp["labels"][r] == SPC) & (z["labels"][r] == lcfg.POWDER)
        if was.sum() >= 50:
            row = {"slice_layer": int(n), "defect": "SP 였던 자리 (이번 맵에서는 분말)", "px": int(was.sum())}
            for key, lab, ph in (("with_sp", zp["labels"][r], zp[f"photos_g{g:g}"][r]), ("no_sp", z["labels"][r], z[f"photos_g{g:g}"][r])):
                base = ndi.binary_erosion(lab == lcfg.POWDER, iterations=3)
                row[key] = {f"v{v}": float(np.median(ph[v][was]) - np.median(ph[v][base])) for v in (0, 1)}
            res.append(row)
            print(f"   단면 {int(n):>3} 층 Spatter 였던 자리 {row['px']:,} px: 있음 — 용융 직후 {row['with_sp']['v0']:+.0f} · 도포 직후 {row['with_sp']['v1']:+.0f}  |  없음 — 용융 직후 {row['no_sp']['v0']:+.0f} · 도포 직후 {row['no_sp']['v1']:+.0f}", flush=True)
    (OUT / "photo_contrast.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if "--sheet-only" not in sys.argv:
        generate()
    sheet((2.0,), OUT / "sheet_photo_g2.png")                                # 한 장으로 보는 시트 — 사진은 guidance 2 (모델의 기본값)
    compare_sheet(OUT / "sheet_spatter_compare.png")                         # Spatter 있음 / 없음 — 맵과 사진을 나란히
    photo_contrast()
