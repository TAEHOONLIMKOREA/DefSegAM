"""라벨 풀의 학습 맵을 그림으로 확인한다 (2026-12-03, 모델 없이 — CPU).

    training_maps_gt.png      사람 GT 8 장 (기존 GT 4 · HBNU 4 — 여덟 종류가 고루 보이게) : [라벨에서 뽑은 부품 배치 | 모델이 보는 512² 의 정답 맵]
    training_maps_dscnn.png   DSCNN 예측의 SE 층 6 장 : [CAD 의 부품 배치 | DSCNN 의 결함을 전부 받은 맵 | 기본 (Spatter 를 뺀) 맵]

실행 (CWD = 3DP_VPPM/):
    PYTHONPATH=. DefSeg_AM/venv/bin/python DefSeg_AM/figures/gen_labelmap_c8/pool_check_2026-12-03/view_training_maps.py
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from DefSeg_AM.gen_labelmap_c8 import config_labelmap_c8 as cfg
from DefSeg_AM.gen_labelmap_c8.data.label_pool import LabelPool
from DefSeg_AM.gen_labelmap_c8.data.maps import make_coords, to_targets
from DefSeg_AM.gen_labelmap_c8.sampling.sheet import _font, _pick_rows, render, sw_text

OUT = Path(__file__).resolve().parent
S, CAP = cfg.MAP_SIZE, 44
F_BIG, F_SMALL = _font(20), _font(16)
ALL = [cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_MAPPED]


def targets(frac_one):
    t = to_targets(torch.from_numpy(frac_one[None]).float() / 255.0, make_coords(S, "cpu"))
    return t["cls"][0].numpy(), t["part"][0].numpy(), t["valid_b"][0].numpy(), t["sw"][0].numpy()


def legend(d):
    x = 8
    for key, text in [("powder", "powder"), ("part", "part")] + [(a, a) for a in cfg.GEN_ABBRS] + [("invalid", "unlabeled")]:
        d.rectangle([x, 36, x + 16, 52], fill=cfg.COLORS[key], outline=(0, 0, 0))
        d.text((x + 22, 34), text, fill=(70, 70, 70), font=F_SMALL)
        x += 22 + int(d.textlength(text, font=F_SMALL)) + 18


def sheet(cols, rows, title):
    im = Image.new("RGB", (cols * S + (cols + 1) * 6, 64 + rows * (S + CAP + 6)), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((8, 6), title, fill=(0, 0, 0), font=F_BIG)
    legend(d)
    return im, d


def paste(im, d, img, r, c, cap1, cap2=""):
    x, y = 6 + c * (S + 6), 64 + r * (S + CAP + 6)
    d.text((x + 2, y + 2), cap1, fill=(0, 0, 0), font=F_SMALL)
    if cap2:
        d.text((x + 2, y + 22), cap2, fill=(90, 90, 90), font=F_SMALL)
    im.paste(Image.fromarray(img), (x, y + CAP))


def main():
    pool = LabelPool("f0")                                   # 기본 (Spatter 를 뺀 DSCNN 층)
    pool_all = LabelPool("f0", dscnn_classes=ALL)            # DSCNN 의 결함을 전부 받은 것
    # ── 사람 GT ──
    covered, picks = set(), []
    for data in cfg.GT_ROOTS:
        picks += _pick_rows(pool.layers, data, 4, covered)
    im, d = sheet(4, (len(picks) + 1) // 2, "gen_labelmap_c8 - training maps from human GT (512x512): part layout taken from the label | target map")
    for j, i in enumerate(picks):
        cls, part, valid, sw = targets(pool.frac[i])
        m = pool.layers[i]
        r, c = j // 2, (j % 2) * 2
        paste(im, d, render(np.zeros_like(cls), part, valid, defects=False), r, c, "part layout (from label)", f"{m['key']}  [{m['data']}]")
        paste(im, d, render(cls, part, valid), r, c + 1, "target map", sw_text(sw))
    im.save(OUT / "training_maps_gt.png")
    # ── DSCNN 층 ──
    ds = [i for i, m in enumerate(pool.layers) if m["data"] == "dscnn"]
    by_se = sorted(ds, key=lambda i: pool.layers[i]["px"]["SE"])
    want = [by_se[0], by_se[len(by_se) // 3], by_se[2 * len(by_se) // 3], by_se[-4], by_se[-2], by_se[-1]]
    im, d = sheet(3, len(want), "gen_labelmap_c8 - training maps from DSCNN-predicted SE layers (512x512): CAD layout | all mapped DSCNN classes | default (no Spatter)")
    for r, i in enumerate(want):
        m = pool.layers[i]
        assert pool_all.layers[i]["key"] == m["key"]
        cls_a, part, valid, sw_a = targets(pool_all.frac[i])
        cls_d, _, _, sw_d = targets(pool.frac[i])
        px = pool_all.layers[i]["px"]
        paste(im, d, render(np.zeros_like(cls_a), part, valid, defects=False), r, 0, "part layout (CAD)", f"{m['key']}  unmapped {m['unmapped_px']:.0f} px")
        paste(im, d, render(cls_a, part, valid), r, 1, f"all mapped classes  [{sw_text(sw_a)}]", "px@1036: " + " ".join(f"{a} {px[a]:.0f}" for a in ALL if px[a] >= 1))
        paste(im, d, render(cls_d, part, valid), r, 2, f"default (no SP)  [{sw_text(sw_d)}]")
    im.save(OUT / "training_maps_dscnn.png")
    # ── 수치: 학습 맵의 칸 수 (출처마다) ──
    for name, p in (("default", pool), ("all DSCNN classes", pool_all)):
        tot = {dn: np.zeros(cfg.N_GEN) for dn in cfg.DATA_NAMES}
        for i, m in enumerate(p.layers):
            cls = targets(p.frac[i])[0]
            tot[m["data"]] += np.bincount(cls.ravel(), minlength=cfg.N_MAP_CH)[1:]
        print(f"[{name}] training cells per class (512 grid):")
        for dn in cfg.DATA_NAMES:
            print(f"   {dn:7s} " + " ".join(f"{a} {int(v):>9,d}" for a, v in zip(cfg.GEN_ABBRS, tot[dn])))


if __name__ == "__main__":
    main()
