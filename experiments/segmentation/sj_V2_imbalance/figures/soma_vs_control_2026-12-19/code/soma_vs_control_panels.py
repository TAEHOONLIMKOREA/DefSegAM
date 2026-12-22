"""대조군 (얼린 백본) 과 SoMA 의 예측을 정답 옆에 나란히 그린다 — 밤사이 실행 (2026-12-19) 의 모델 넷, fold 0 의 본 적 없는 레이어.

추론만 한다 (학습 없음 · GPU 한 대 · 2 – 3분). 채점은 하지 않는다 — 그림에 적는 값은 그 레이어 한 장의 결함 mIoU (정답이 200 화소 이상인 결함 클래스의 평균) 다.

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V2_imbalance/figures/soma_vs_control_2026-12-19/code/soma_vs_control_panels.py

내는 것 (이 폴더의 위): legacy_soma_gain.png · hbnu_is_ps.png · per_layer.json
  legacy — SoMA 둘의 평균이 대조군 둘의 평균보다 가장 많이 오른 다섯 장 + 가장 많이 내린 한 장
  hbnu   — IS + PS 의 정답 화소가 가장 많은 네 장 (두 클래스가 서로 바뀌는 자리) + 가장 많이 오른 한 장 + 가장 많이 내린 한 장
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

from DefSeg_AM.experiments.segmentation.sj_V1_soma import config_sjv1 as sjcfg  # noqa: F401
from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native
from DefSeg_AM.experiments.segmentation.v6_diva.inference.evaluate import predict_pair
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

OUT = Path(__file__).resolve().parent.parent
REPO = OUT.parents[4]
PRE = "vitb14_reg_dpt_dual_sz1036_10cls_sjV2-"
MODELS = [("ctl42", "control (frozen, wCE) s42", "J-1gpu-frozen-w10-s42"), ("ctl43", "control s43", "J-1gpu-frozen-w10-s43"),
          ("soma", "SoMA + wCE", "J-1gpu-soma-w10-s42"), ("somatv", "SoMA + CE+Tversky", "J-1gpu-soma-w10-tv0.7-s42")]
AB = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
COL = np.array([(40, 40, 40)] + [tuple(c) for c in v6cfg.DIVA_COLORS], dtype=np.uint8)   # 0 번 = 미레이블 (−1)
IMG = 1036
MINPX = 200


def layer_miou(pred, gt):
    v = []
    for c in range(2, 10):
        g = gt == c
        if g.sum() < MINPX:
            continue
        p = (pred == c) & (gt >= 0)
        v.append((p & g).sum() / max(1, (p | g).sum()))
    return float(np.mean(v)) if v else float("nan")


def small(a, step):
    return a[::step, ::step]


def main():
    dev = torch.device("cuda")
    samples = {}
    for data in ("legacy", "hbnu"):
        keys = json.loads(v9cfg.cv_list_file(data, 0).read_text(encoding="utf-8"))["val"]
        by = {s.key: s for s in data_samples(data)}
        samples[data] = [by[k] for k in keys]
    store = {d: {s.key: {} for s in samples[d]} for d in samples}
    for key, _, run in MODELS:
        model, _ = load_model(REPO / "checkpoints" / (PRE + run) / "cv" / "f0" / "last.pt", dev)
        for d in samples:
            for s in samples[d]:
                i0, i1, gt = load_sample_native(s)
                p = predict_pair(model, i0, i1, IMG, dev, resolutions=("native",))["native"].cpu().numpy().astype(np.int8)
                step = int(np.ceil(max(gt.shape) / 640))
                e = store[d][s.key]
                e.setdefault("i0", small(i0, step)); e.setdefault("i1", small(i1, step)); e.setdefault("gt", small(gt, step).astype(np.int8))
                e.setdefault("px", {AB[c]: int((gt == c).sum()) for c in range(2, 10)})
                e.setdefault("pred", {})[key] = small(p, step)
                e.setdefault("miou", {})[key] = layer_miou(p, gt)
        del model
        torch.cuda.empty_cache()
        print(f"[panels] {key} 끝", flush=True)

    per = {d: {k: {"miou": e["miou"], "gt_px": e["px"]} for k, e in store[d].items()} for d in store}
    (OUT / "per_layer.json").write_text(json.dumps(per, ensure_ascii=False, indent=1), encoding="utf-8")

    def gain(e):
        m = e["miou"]
        return np.nanmean([m["soma"], m["somatv"]]) - np.nanmean([m["ctl42"], m["ctl43"]])

    picks = {}
    order = sorted(store["legacy"], key=lambda k: -np.nan_to_num(gain(store["legacy"][k]), nan=-9))
    worst = min(store["legacy"], key=lambda k: np.nan_to_num(gain(store["legacy"][k]), nan=9))
    picks["legacy"] = order[:5] + ([worst] if worst not in order[:5] else [])
    h = store["hbnu"]
    isps = sorted(h, key=lambda k: -(h[k]["px"]["IS"] + h[k]["px"]["PS"]))[:4]
    rest = [k for k in h if k not in isps]
    best = max(rest, key=lambda k: np.nan_to_num(gain(h[k]), nan=-9))
    worst = min(rest, key=lambda k: np.nan_to_num(gain(h[k]), nan=9))
    picks["hbnu"] = isps + [best, worst]

    names = {"legacy": "legacy_soma_gain.png", "hbnu": "hbnu_is_ps.png"}
    heads = ["after melt", "after recoat", "human GT"] + [n for _, n, _ in MODELS]
    for d, keys in picks.items():
        fig, axes = plt.subplots(len(keys), 7, figsize=(21, 3.05 * len(keys) + 0.6), squeeze=False)
        for r, k in enumerate(keys):
            e = store[d][k]
            top = sorted(e["px"].items(), key=lambda kv: -kv[1])[:3]
            lab = k + "\n" + " ".join(f"{a} {v / 1e3:.0f}k" for a, v in top if v > 0)
            panels = [("gray", e["i0"]), ("gray", e["i1"]), ("lab", e["gt"])] + [("lab", e["pred"][m]) for m, _, _ in MODELS]
            for c, (kind, a) in enumerate(panels):
                ax = axes[r][c]
                if kind == "gray":
                    ax.imshow(a, cmap="gray", vmin=0, vmax=255)
                else:
                    ax.imshow(COL[a.astype(np.int16) + 1])
                ax.set_xticks([]); ax.set_yticks([])
                t = heads[c] if r == 0 else ""
                if c >= 3:
                    t = (t + "\n" if t else "") + f"layer defect mIoU {e['miou'][MODELS[c - 3][0]]:.2f}"
                ax.set_title(t, fontsize=10)
                if c == 0:
                    ax.set_ylabel(lab, fontsize=8)
        hnd = [Patch(color=COL[i + 1] / 255, label=AB[i]) for i in range(10)] + [Patch(color=COL[0] / 255, label="unlabeled")]
        fig.legend(handles=hnd, loc="lower center", ncol=11, fontsize=10, frameon=False)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(OUT / names[d], dpi=80)
        plt.close(fig)
        print(f"[panels] {OUT / names[d]}  ({len(keys)} 장: {keys})")


if __name__ == "__main__":
    main()
