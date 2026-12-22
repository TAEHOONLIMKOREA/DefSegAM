"""gap_check 의 그림 — 기준선 J 가 본 적 없는 HBNU 공정에서 크게 틀리는 레이어 몇 장을 정답 옆에 그린다 (2026-12-19, 추론만).

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/gap_check_2026-12-19/gap_panels.py

사진은 보기 좋게 밝기를 늘려 그린다 (1 – 99 백분위 — 모델에는 원본을 넣는다). 내는 것 (이 폴더): gap_panels_om.png · gap_panels_rs.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

from DefSeg_AM.experiments.segmentation.sj_V1_soma import config_sjv1 as sj1cfg
from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native
from DefSeg_AM.experiments.segmentation.v6_diva.inference.evaluate import predict_pair
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

HERE = Path(__file__).resolve().parent
RUN_J = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"
AB = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
COL = np.array([(40, 40, 40)] + [tuple(c) for c in v6cfg.DIVA_COLORS], dtype=np.uint8)
SETS = {
    "om": ["PR-2-1210/0000103", "PR-2-1050/0000075", "PR-2-1367/0000140", "PR-2-1369/0000091", "PR-2-636/0001538"],
    "rs": ["PR-2-1365/0000695", "PR-2-636/0001390", "PR-2-1071/0001624", "PR-2-1331/0000185", "PR-2-1086/0000144"],
}


def stretch(a):
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a.astype(np.float32) - lo) / max(1.0, hi - lo), 0, 1)


def main():
    sj1cfg.install()
    dev = torch.device("cuda")
    model, _ = load_model(v6cfg.run_ckpt_dir(RUN_J, "f0") / "last.pt", dev)
    by = {s.key: s for s in data_samples("hbnu")}
    for name, keys in SETS.items():
        fig, ax = plt.subplots(len(keys), 4, figsize=(16, 4 * len(keys)))
        for r, k in enumerate(keys):
            i0, i1, gt = load_sample_native(by[k])
            with torch.no_grad():
                pred = predict_pair(model, i0, i1, 1036, dev, resolutions=("native",))["native"].cpu().numpy()
            st = 2
            for c, (im, title) in enumerate(((stretch(i0), "after melt"), (stretch(i1), "after recoat"),
                                             (COL[gt + 1], "human GT"), (COL[pred + 1], "baseline J"))):
                ax[r, c].imshow(im[::st, ::st], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                if r == 0:
                    ax[r, c].set_title(title)
            px = {AB[c]: int((gt == c).sum()) for c in range(2, 10) if (gt == c).sum() > 0}
            ax[r, 0].set_ylabel(k + "\n" + " ".join(f"{a} {v // 1000}k" for a, v in px.items()), fontsize=8)
        fig.legend(handles=[Patch(color=COL[i + 1] / 255, label=AB[i]) for i in range(10)], loc="lower center", ncol=10, frameon=False)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(HERE / f"gap_panels_{name}.png", dpi=70)
        plt.close(fig)
        print("→", HERE / f"gap_panels_{name}.png")


if __name__ == "__main__":
    main()
