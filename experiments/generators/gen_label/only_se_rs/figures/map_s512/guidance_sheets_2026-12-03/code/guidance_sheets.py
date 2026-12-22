"""guidance 를 바꿔 가며 같은 부품 배치 · 같은 처음 잡음으로 그린 결함 맵을 나란히 놓는다 (짧은 점검 — 저장소 코드가 아니다).

시트의 한 줄 = 부품 배치 하나, 열 = [진짜 맵 (ORNL 의 CAD 배치는 부품 배치)] + guidance 마다 만든 맵.
한 줄 안에서는 처음 잡음이 같다 — 열 사이에 다른 것은 guidance 뿐이다.

    cd 3DP_VPPM && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일> [run] [ema|train]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from DefSeg_AM.gen_labelmap import config_labelmap as cfg
from DefSeg_AM.gen_labelmap.data.label_pool import LabelPool
from DefSeg_AM.gen_labelmap.data.maps import make_coords, reduce_frac, to_targets
from DefSeg_AM.gen_labelmap.models.diffusion import Diffusion, decode, sample_maps
from DefSeg_AM.gen_labelmap.sampling.draw import cond_from_part, load_model, part_to_grid
from DefSeg_AM.gen_labelmap.sampling.sheet import _font, render

RUN = sys.argv[1] if len(sys.argv) > 1 else "map_s512"
WEIGHTS = sys.argv[2] if len(sys.argv) > 2 else "ema"
GUIDANCES = (1.0, 2.0, 5.0, 8.0, 12.0, 16.0)
SEED = 42
OUT = Path(__file__).resolve().parent.parent   # 스크립트는 code/ 안에 있다 — 결과 · 입력은 그 위의 점검 폴더

# 뺀 사람 GT 의 레이어 — 스위치의 조합이 고루 들도록 손으로 골랐다 (RS + SE · RS 만 · SE 가 큰 것)
HELD = {
    "legacy": ["v2021_LPBF/0000216", "v2022_Inc718_2/0000014", "v2022_GammaPrint/0000004", "v2021_BJ/0000004"],
    "hbnu": ["PR-2-599/0000356", "PR-2-636/0001390", "PR-41-130/0000076", "PR-2-1367/0000144"],
}
# ORNL 의 CAD 배치 (배경 캐시의 빌드 · 순번) 와 스위치 (RS, SE)
CAD = [("B1", 150, (1, 1)), ("B3", 300, (1, 1)), ("B5", 450, (1, 1)), ("B3", 300, (0, 0))]

device = torch.device("cuda")
model, info = load_model(cfg.ckpt_dir(RUN) / "last.pt", device, weights=WEIGHTS)
size = info["model_cfg"]["size"]
pool = LabelPool(holdout=info["config"].get("holdout", cfg.DEFAULT_HOLDOUT), sources=info["config"].get("sources", list(cfg.GT_ROOTS)))
coords = make_coords(size, device)
diff = Diffusion(cfg.T_STEPS, device)


def sw_text(s) -> str:
    return "  ".join(f"{a}={'on' if v else 'off'}" for a, v in zip(cfg.GEN_ABBRS, s))


def held_rows(keys: list[str]) -> list[dict]:
    rows = []
    for key in keys:
        i = next(j for j, m in enumerate(pool.held_layers) if m["key"] == key)
        f = reduce_frac(torch.from_numpy(pool.held_frac[i:i + 1]).to(device), size).float() / 255.0
        t = to_targets(f, coords)
        rows.append({"title": f"{key}  (held-out human GT)", "cond": t["cond"][0], "sw": t["sw"][0].cpu().numpy(), "part": t["part"][0].cpu().numpy(),
                     "valid": t["valid_b"][0].cpu().numpy(), "real": t["cls"][0].cpu().numpy()})
    return rows


def cad_rows() -> list[dict]:
    rows = []
    for build, k, sw in CAD:
        pm = np.load(cfg.CANVAS_ROOT / build / "part_mask.npy", mmap_mode="r")
        part = part_to_grid(np.asarray(pm[min(k, pm.shape[0] - 1)]) > 0, size)
        rows.append({"title": f"ORNL {build} CAD layout (cache layer #{k})", "cond": cond_from_part(part, device)[0], "sw": np.asarray(sw),
                     "part": part, "valid": np.ones_like(part), "real": None})
    return rows


def cells(cls: np.ndarray, valid: np.ndarray) -> tuple[int, int]:
    return int(((cls == 1) & valid).sum()), int(((cls == 2) & valid).sum())


@torch.no_grad()
def make_sheet(rows: list[dict], name: str, what: str) -> list[dict]:
    cond = torch.stack([r["cond"] for r in rows])
    sw = torch.from_numpy(np.stack([r["sw"] for r in rows])).long().to(device)
    gens = {}
    for g in GUIDANCES:                                             # guidance 마다 같은 seed — 처음 잡음이 같다
        gen = torch.Generator(device=device)
        gen.manual_seed(SEED)
        gens[g] = decode(sample_maps(model, diff, cond, sw, steps=cfg.SAMPLE_STEPS, guidance=g, generator=gen, amp=True)).cpu().numpy()

    f_big, f_mid, f_small = _font(24), _font(20), _font(17)
    gap, top, colhead, rowhead, cap = 6, 76, 34, 30, 26
    ncol = 1 + len(GUIDANCES)
    W = ncol * size + (ncol + 1) * gap
    Hrow = rowhead + cap + size + 10
    sheet = Image.new("RGB", (W, top + colhead + len(rows) * Hrow), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    wname = "EMA copy" if WEIGHTS == "ema" else "TRAIN weights"
    d.text((8, 6), f"{RUN}  step {info['step']}  {wname}  DDIM {cfg.SAMPLE_STEPS} steps  seed {SEED}  -  {what}", fill=(0, 0, 0), font=f_big)
    d.text((8, 40), "dark = powder   light gray = part   red = RS (recoater streaking)   cyan = SE (super-elevation)   purple = unlabeled      "
                    "same start noise across a row: only guidance differs", fill=(70, 70, 70), font=f_small)
    heads = ["REAL label map" if rows[0]["real"] is not None else "part layout (CAD)"] + [f"guidance {g:g}" + (" (default)" if g == cfg.SAMPLE_CFG else "") for g in GUIDANCES]
    for c, h in enumerate(heads):
        d.text((gap + c * (size + gap) + 2, top + 2), h, fill=(0, 0, 0), font=f_mid)

    out = []
    for r, row in enumerate(rows):
        y = top + colhead + r * Hrow
        d.text((8, y + 2), f"{row['title']}      switches: {sw_text(row['sw'])}", fill=(0, 0, 120), font=f_mid)
        rec = {"layout": row["title"], "switches": dict(zip(cfg.GEN_ABBRS, map(int, row["sw"]))), "cells": {}}
        for c in range(ncol):
            x = gap + c * (size + gap)
            if c == 0 and row["real"] is not None:
                img, (n_rs, n_se) = render(row["real"], row["part"], row["valid"]), cells(row["real"], row["valid"])
                text, rec["cells"]["real"] = f"RS {n_rs:,} cells   SE {n_se:,} cells", {"RS": n_rs, "SE": n_se}
            elif c == 0:
                img, text = render(np.zeros_like(row["part"], dtype=np.int64), row["part"], row["valid"], defects=False), ""
            else:
                g = GUIDANCES[c - 1]
                img, (n_rs, n_se) = render(gens[g][r], row["part"], row["valid"]), cells(gens[g][r], row["valid"])
                text, rec["cells"][f"g{g:g}"] = f"RS {n_rs:,} cells   SE {n_se:,} cells", {"RS": n_rs, "SE": n_se}
            d.text((x + 2, y + rowhead + 2), text, fill=(60, 60, 60), font=f_small)
            sheet.paste(Image.fromarray(img), (x, y + rowhead + cap))
        out.append(rec)
    path = OUT / f"{name}{'' if WEIGHTS == 'ema' else '_trainw'}.png"
    sheet.save(path)
    print(f"{path}  {sheet.size}")
    for rec in out:
        print("  ", rec["layout"], rec["switches"], " ".join(f"{k}:RS {v['RS']}/SE {v['SE']}" for k, v in rec["cells"].items()))
    return out


res = {
    "legacy": make_sheet(held_rows(HELD["legacy"]), "guidance_legacy_gt", "layouts of held-out legacy GT (ORNL) layers"),
    "hbnu": make_sheet(held_rows(HELD["hbnu"]), "guidance_hbnu_gt", "layouts of held-out HBNU GT layers"),
    "ornl_cad": make_sheet(cad_rows(), "guidance_ornl_cad", "ORNL CAD layouts (no real map)"),
}
(OUT / f"cells{'' if WEIGHTS == 'ema' else '_trainw'}.json").write_text(json.dumps(
    {"run": RUN, "step": info["step"], "weights": WEIGHTS, "ddim_steps": cfg.SAMPLE_STEPS, "seed": SEED, "guidances": GUIDANCES, "sheets": res}, indent=1))
