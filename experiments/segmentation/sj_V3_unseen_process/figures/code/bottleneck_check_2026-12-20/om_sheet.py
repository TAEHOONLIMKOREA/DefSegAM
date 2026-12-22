"""sj_V3 — OM 이 있는 레이어를 눈으로 본다: 용융 직후 사진 · 정답 · 기준선 J 의 예측 (2026-12-20, 추론만).

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/om_sheet.py
내는 것 (이 폴더): om_sheet_val.png (본 적 없는 공정) · om_sheet_fit.png (학습한 공정)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gap_check_2026-12-19"))
from gap_check import RUN_J, logits_whole  # noqa: E402

from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples  # noqa: E402

VAL = ["PR-2-1210/0000103", "PR-2-1050/0000075", "PR-2-1367/0000140", "PR-2-1369/0000091", "PR-2-1086/0000143", "PR-2-636/0001538"]
FIT_N = 6
COL = np.array([[0, 0, 0], [110, 110, 110], [255, 200, 0], [0, 200, 255], [255, 0, 255], [150, 80, 255], [0, 255, 0], [255, 120, 0], [255, 0, 0], [0, 90, 255]], np.uint8)
ABBR = ["Powder", "Printed", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]


def crop_box(gt):
    """OM 이 가장 많이 든 512² 창."""
    om = (gt == 8).astype(np.float32)
    H, W = gt.shape
    best, box = -1, (0, 0)
    for y in range(0, H - 512 + 1, 128):
        for x in range(0, W - 512 + 1, 128):
            v = om[y:y + 512, x:x + 512].sum()
            if v > best:
                best, box = v, (y, x)
    return box


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.18)
    model, _ = load_model(v6cfg.run_ckpt_dir(RUN_J, "f0") / "last.pt", dev)
    om_layers = json.loads((HERE / "om_part_level.json").read_text())["layers"]
    fit_keys = [l["key"] for l in sorted([l for l in om_layers if l["split"] == "fit"], key=lambda l: -l["om_px"])]
    seen_groups, fit_pick = set(), []
    for k in fit_keys:                                   # 공정마다 한 장
        g = k.split("/")[0]
        if g not in seen_groups:
            seen_groups.add(g); fit_pick.append(k)
        if len(fit_pick) == FIT_N:
            break
    by_key = {s.key: s for s in data_samples("hbnu")}
    for name, keys in (("val", VAL), ("fit", fit_pick)):
        fig, axes = plt.subplots(len(keys), 4, figsize=(16, 4 * len(keys)))
        for r, k in enumerate(keys):
            i0, i1, gt = load_sample_native(by_key[k])
            pred = logits_whole(model, i0, i1, v6cfg.IMG_SIZE, dev).argmax(0).cpu().numpy()
            y, x = crop_box(gt)
            sl = (slice(y, y + 512), slice(x, x + 512))
            a0, a1, g, p = i0[sl], i1[sl], gt[sl], pred[sl]
            lo, hi = np.percentile(a0, 1), np.percentile(a0, 99)
            show = lambda a: np.clip((a.astype(np.float32) - lo) / max(1, hi - lo), 0, 1)
            for c, (img, t) in enumerate(((show(a0), f"{k}\nafter melt (stretched)"), (show(a1), "after recoat (same stretch)"),
                                          (COL[np.clip(g, 0, 9)] * (g >= 0)[..., None], "GT (red = OM, green = SE, gray = Printed)"), (COL[p], "baseline J prediction"))):
                ax = axes[r, c]
                ax.imshow(img, cmap="gray", vmin=0, vmax=1) if img.ndim == 2 else ax.imshow(img)
                ax.set_title(t, fontsize=9); ax.axis("off")
        fig.tight_layout()
        fig.savefig(HERE / f"om_sheet_{name}.png", dpi=70)
        plt.close(fig)
        print(f"→ om_sheet_{name}.png  ({keys})")


if __name__ == "__main__":
    main()
