"""HBNU 슬라이싱 단면 다섯 장의 결함 맵 — 두 단계 학습 모델과 `map_c8_s512` 를 나란히 (짧은 점검 — 저장소 코드가 아니다. 2026-12-14).

사용자가 "spatter 가 이상한 모양" 이라 본 것이 2026-12-13 의 슬라이싱 파이프라인 (`experiments/generators/figures/slicing_pipeline_c8_2026-12-13/`) 의 맵이다.
그 폴더의 `generated.npz` 에서 **같은 다섯 층 · 같은 스위치** 를 읽고, 같은 처음 잡음 (seed 42) · 같은 guidance (4) 로 모델만 바꿔 다시 그린다.
사진은 그리지 않는다 (맵만).

  줄 = 단면, 칸 = `map_c8_s512` (그때의 모델) · `finetune_gt_s512` (1 단계 → 2 단계) · `pretrain_dscnn_all_s512` (1 단계만 — 참고)
  칸마다 아래에 Spatter 가 가장 많이 모인 창을 3 배로 키운 것이 붙는다 (세 칸이 같은 창).

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from DefSeg_AM.experiments.generators.gen_label.all_8_defects import config_labelmap_c8 as c8cfg
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.models.diffusion import Diffusion as C8Diffusion, decode as c8_decode, sample_maps as c8_sample
from DefSeg_AM.experiments.generators.gen_label.all_8_defects.sampling.draw import load_model as c8_load
from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune import config_pretrain_finetune as cfg
from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.models.diffusion import Diffusion, decode, sample_maps
from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.sampling.draw import compose_label, cond_from_part, load_model, part_to_grid
from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.sampling.held_check import spatter_layer

OUT = Path(__file__).resolve().parent.parent
SRC = cfg.PROJECT_ROOT / "experiments" / "generators" / "figures" / "slicing_pipeline_c8_2026-12-13"
SLICE_DIR = cfg.PROJECT_ROOT / "Data" / "HBNU" / "Slicing_Img" / "20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm"
FRAME_W, FRAME_H = 1726, 1706
SX, SY, OX, OY = 0.6254, 0.6107, 142.8, 40.3
GUIDANCE, NOISE_SEED = 4.0, 42
SP_ID = cfg.CLASS_ABBRS.index("SP")
AB = cfg.CLASS_ABBRS
PAL = np.array([cfg.COLORS["powder"], cfg.COLORS["part"]] + [cfg.COLORS[a] for a in AB[2:]], np.uint8)
TILE, WIN, ZOOM = 620, 207, 3            # 맵 한 칸의 크기 · 키울 창 (1036² 의 화소) · 배율 (207 × 3 = 621)


def place_slice(layer: int) -> np.ndarray:
    """슬라이싱 단면 → PR-2-1363 의 사진 틀의 부품 배치 (12-13 의 파이프라인 스크립트와 같은 식)."""
    sl = np.rot90(np.asarray(Image.open(SLICE_DIR / "slices" / f"layer_{layer:05d}.png").convert("L")) > 127, -1)
    small = Image.fromarray(sl.astype(np.uint8) * 255).resize((int(round(sl.shape[1] * SX)), int(round(sl.shape[0] * SY))), Image.BOX)
    canvas = Image.new("L", (FRAME_W, FRAME_H), 0)
    canvas.paste(small, (int(round(OX)), int(round(OY))))
    return np.asarray(canvas) >= 128


def draw(model, diff_cls, sample_fn, decode_fn, steps, grids, sw, device):
    cond = torch.cat([cond_from_part(g, device) for g in grids])
    gen = torch.Generator(device=device); gen.manual_seed(NOISE_SEED)
    with torch.no_grad():
        return decode_fn(sample_fn(model, diff_cls, cond, torch.from_numpy(sw).to(device), steps=steps, guidance=GUIDANCE, generator=gen, amp=True)).cpu().numpy()


def font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def main():
    device = torch.device("cuda")
    z = np.load(SRC / "generated.npz")
    layers, sw, saved = [int(n) for n in z["layers"]], z["switches"].astype(np.int64), z["labels"]
    full = [place_slice(n) for n in layers]
    grids = [part_to_grid(p, cfg.MAP_SIZE) for p in full]
    parts_out = [part_to_grid(p, cfg.OUT_SIZE) for p in full]

    cols, decs = {}, {}
    m, _ = c8_load(c8cfg.ckpt_dir("map_c8_s512") / "last.pt", device)
    decs["map_c8_s512"] = draw(m, C8Diffusion(c8cfg.T_STEPS, device), c8_sample, c8_decode, c8cfg.SAMPLE_STEPS, grids, sw, device)
    del m
    steps_of = {}
    for run in ("finetune_gt_s512", "pretrain_dscnn_all_s512"):
        m, info = load_model(cfg.ckpt_dir(run) / "last.pt", device)
        steps_of[run] = info["step"]
        decs[run] = draw(m, Diffusion(cfg.T_STEPS, device), sample_maps, decode, cfg.SAMPLE_STEPS, grids, sw, device)
        del m
    for run, dec in decs.items():
        cols[run] = np.stack([compose_label(dec[r], parts_out[r]) for r in range(len(layers))]).astype(np.uint8)
    same = bool(np.array_equal(cols["map_c8_s512"], saved))
    print(f"map_c8_s512 를 다시 그린 맵 = 12-13 에 저장한 맵: {same}", flush=True)

    # ── Spatter 의 모양 (512² 의 격자) ──
    stats = {}
    for run, dec in decs.items():
        stats[run] = []
        for r, n in enumerate(layers):
            s = spatter_layer(dec[r] == (cfg.GEN_ABBRS.index("SP") + 1), grids[r].astype(bool))
            stats[run].append({"slice_layer": n, "sp_on": bool(sw[r, cfg.GEN_ABBRS.index("SP")]), "spatter": s,
                               "cells": {a: int((dec[r] == i + 1).sum()) for i, a in enumerate(cfg.GEN_ABBRS)}})
    for r, n in enumerate(layers):
        on = [a for a, s in zip(cfg.GEN_ABBRS, sw[r]) if s]
        print(f"\n{n} 층  스위치 on: {' '.join(on)}")
        for run in decs:
            s = stats[run][r]["spatter"]
            print(f"  {run:26s} " + ("Spatter 없음 (4 칸 미만)" if s is None else
                  f"몫 {s['share']:.3f}%  조각 {s['comps']:.0f}  큰 조각 {s['big']:.2f}  부품 위 {s['on_part']:.3f}  부품 4 칸 안 {s['near_part']:.2f}"))

    # ── 시트 ──
    names = list(decs)
    f1, f2 = font(22), font(17)
    head, lab_h, gap = 64, 30, 10
    row_h = lab_h + TILE + 4 + WIN * ZOOM + gap
    W = len(names) * (TILE + gap) + gap
    sheet = Image.new("RGB", (W, head + len(layers) * row_h + 40), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((gap, 6), f"HBNU slicing layouts - same layers, switches, initial noise (seed {NOISE_SEED}), guidance {GUIDANCE:g}; only the map model differs", fill=(0, 0, 0), font=f1)
    x = gap
    for i, a in enumerate(AB):
        d.rectangle([x, 38, x + 16, 54], fill=tuple(int(v) for v in PAL[i])); d.text((x + 21, 36), a, fill=(60, 60, 60), font=f2); x += 21 + int(d.textlength(a, font=f2)) + 16
    for r, n in enumerate(layers):
        y0 = head + r * row_h
        # 세 칸이 함께 쓰는 창 — 세 맵의 Spatter 를 합쳐 가장 많이 모인 자리
        sp = np.zeros((cfg.OUT_SIZE, cfg.OUT_SIZE), np.float32)
        for run in names:
            sp += cols[run][r] == SP_ID
        dens = ndi.uniform_filter(sp, WIN, mode="constant")
        cy, cx = np.unravel_index(int(dens.argmax()), dens.shape)
        y1 = int(np.clip(cy - WIN // 2, 0, cfg.OUT_SIZE - WIN)); x1 = int(np.clip(cx - WIN // 2, 0, cfg.OUT_SIZE - WIN))
        for c, run in enumerate(names):
            xx = gap + c * (TILE + gap)
            s = stats[run][r]["spatter"]
            on = " ".join(a for a, v in zip(cfg.GEN_ABBRS, sw[r]) if v)
            txt = f"layer {n} [on: {on}]  {run}" if c == 0 else run
            d.text((xx, y0 + 4), txt, fill=(0, 0, 0), font=f2)
            rgb = PAL[cols[run][r]]
            im = Image.fromarray(rgb).resize((TILE, TILE), Image.NEAREST)
            sheet.paste(im, (xx, y0 + lab_h))
            k = TILE / cfg.OUT_SIZE
            d.rectangle([xx + x1 * k, y0 + lab_h + y1 * k, xx + (x1 + WIN) * k, y0 + lab_h + (y1 + WIN) * k], outline=(255, 255, 255), width=2)
            zo = Image.fromarray(rgb[y1:y1 + WIN, x1:x1 + WIN]).resize((WIN * ZOOM, WIN * ZOOM), Image.NEAREST)
            sheet.paste(zo, (xx, y0 + lab_h + TILE + 4))
            cap = "no Spatter" if s is None else f"SP {s['share']:.2f}% of bed, {s['comps']:.0f} pieces, big-piece share {s['big']:.2f}, within 4 cells of a part {s['near_part']:.2f}"
            d.rectangle([xx, y0 + lab_h + TILE + 4, xx + WIN * ZOOM, y0 + lab_h + TILE + 26], fill=(0, 0, 0))
            d.text((xx + 4, y0 + lab_h + TILE + 6), cap, fill=(255, 255, 255), font=f2)
    sheet.save(OUT / "sheet_slicing_maps.png")
    np.savez_compressed(OUT / "maps.npz", layers=np.array(layers), switches=sw, **{f"dec_{k}": v.astype(np.uint8) for k, v in decs.items()},
                        **{f"label_{k}": v for k, v in cols.items()})
    (OUT / "slicing_maps.json").write_text(json.dumps({
        "source": str(SRC.relative_to(cfg.PROJECT_ROOT)), "guidance": GUIDANCE, "noise_seed": NOISE_SEED, "weights": "ema",
        "steps": {"map_c8_s512": 30000, **steps_of}, "baseline_reproduced": same, "layers": layers, "stats": stats}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {OUT / 'sheet_slicing_maps.png'}", flush=True)


if __name__ == "__main__":
    main()
