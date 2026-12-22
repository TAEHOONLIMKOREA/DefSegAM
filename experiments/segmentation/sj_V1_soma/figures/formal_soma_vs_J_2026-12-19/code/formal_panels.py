"""기준선 J (얼린 백본) 와 정식 조건의 SoMA + 가중 CE 의 예측을 정답 옆에 나란히 그리고, 레이어마다의 결함 mIoU 를 센다 (2026-12-19).

두 모델은 같은 조건 (GPU 4대 × 4 장 · 10,000 step · fold 0 · seed 42 · 사람 GT 만) 으로 학습한 것이고, 그리는 것은 fold 0 의 본 적 없는 레이어다.
추론만 한다 (학습 없음 · GPU 한 대 · 2분 안팎). 채점은 하지 않는다 — 그림에 적는 값은 그 레이어 한 장의 결함 mIoU (정답이 200 화소 이상인 결함 클래스의 평균) 다.

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V1_soma/figures/formal_soma_vs_J_2026-12-19/code/formal_panels.py

내는 것 (이 폴더의 위): legacy_soma_vs_J.png · hbnu_soma_vs_J.png · per_layer.json · per_layer_counts.md
  legacy — SoMA 가 J 보다 가장 많이 오른 다섯 장 + 가장 많이 내린 한 장
  hbnu   — IS + PS 의 정답 화소가 가장 많은 네 장 (두 클래스가 서로 바뀌는 자리) + 가장 많이 오른 한 장 + 가장 많이 내린 한 장
"""
import argparse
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

FIGDIR = Path(__file__).resolve().parent.parent
REPO = FIGDIR.parents[4]
B = "vitb14_reg_dpt_dual_sz1036_10cls_"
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


def counts(per, data, drop_prefix=None):
    d = []
    for k, e in per[data].items():
        if drop_prefix and k.startswith(drop_prefix):
            continue
        a, b = e["miou"]["J"], e["miou"]["soma"]
        if a != a or b != b:
            continue
        d.append(b - a)
    d = np.array(d)
    return dict(n=int(len(d)), up=int((d > 0).sum()), down=int((d < 0).sum()), mean=float(d.mean()), median=float(np.median(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soma-run", default=B + "sjV1-J-soma-s42", help="SoMA 쪽 run (기본: 정식 조건의 실행)")
    ap.add_argument("--j-run", default=B + "v9-J-s42-J")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="스모크용: 데이터마다 앞 N 레이어만")
    ap.add_argument("--out", type=Path, default=FIGDIR)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    models = [("J", "baseline J (frozen, wCE)", args.j_run), ("soma", "SoMA + wCE (same recipe)", args.soma_run)]
    dev = torch.device(args.device)

    samples = {}
    for data in ("legacy", "hbnu"):
        keys = json.loads(v9cfg.cv_list_file(data, 0).read_text(encoding="utf-8"))["val"]
        by = {s.key: s for s in data_samples(data)}
        samples[data] = [by[k] for k in keys][: args.limit]
    store = {d: {s.key: {} for s in samples[d]} for d in samples}
    for key, _, run in models:
        model, _ = load_model(REPO / "checkpoints" / run / "cv" / "f0" / "last.pt", dev)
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
                # 그 레이어에서 정답이 IS · PS 인 화소를 모델이 무엇이라 했나 (가장 많은 것) — IS ↔ PS 의 뒤바뀜을 레이어마다 읽으려고
                for c in (2, 3):
                    g = gt == c
                    if g.sum() >= MINPX:
                        cnt = np.bincount(p[g].astype(np.int64).clip(0), minlength=10)
                        e.setdefault("called", {}).setdefault(AB[c], {})[key] = {AB[i]: round(float(cnt[i] / g.sum()), 3) for i in np.argsort(-cnt)[:2]}
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[panels] {key} 끝 ({run})", flush=True)

    per = {d: {k: {"miou": e["miou"], "gt_px": e["px"], "called": e.get("called", {})} for k, e in store[d].items()} for d in store}
    (out / "per_layer.json").write_text(json.dumps({"runs": {k: r for k, _, r in models}, **per}, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── 레이어로 센 것 ──
    L = ["# 레이어로 센 것 — 정식 조건의 SoMA − 기준선 J (2026-12-19)", "",
         "레이어 한 장의 결함 mIoU (정답이 200 화소 이상인 결함 클래스의 평균) 를 두 모델에서 견준 것이다. seed 하나씩의 비교다.", "",
         "| 검증 몫 | 레이어 | SoMA 가 높다 | 낮다 | 차이의 평균 | 중앙값 |", "|---|---|---|---|---|---|"]
    cj = {}
    for d, name, drop in (("legacy", "기존 GT", None), ("legacy", "기존 GT — `v2021_LPBF` 를 뺀 것", "v2021_LPBF"), ("hbnu", "HBNU", None)):
        if not per[d]:
            continue
        try:
            c = counts(per, d, drop)
        except ValueError:
            continue
        cj[name] = c
        L.append(f"| {name} | {c['n']} | {c['up']} | {c['down']} | {c['mean']:+.3f} | {c['median']:+.3f} |")
    L += ["", "## 가장 많이 오른 · 내린 레이어", ""]
    for d, name in (("legacy", "기존 GT"), ("hbnu", "HBNU")):
        rows = [(k, e["miou"]["J"], e["miou"]["soma"], e["gt_px"]) for k, e in per[d].items() if e["miou"]["J"] == e["miou"]["J"] and e["miou"]["soma"] == e["miou"]["soma"]]
        rows.sort(key=lambda r: -(r[2] - r[1]))
        L += [f"### {name}", "", "| 레이어 | J | SoMA | 차이 | 정답이 가장 많은 결함 |", "|---|---|---|---|---|"]
        show = rows[:6] + ([None] if len(rows) > 9 else []) + (rows[-3:] if len(rows) > 9 else [])
        for r in show:
            if r is None:
                L.append("| … | | | | |")
                continue
            top = " · ".join(f"{a} {v / 1e3:.0f}k" for a, v in sorted(r[3].items(), key=lambda kv: -kv[1])[:2] if v > 0)
            L.append(f"| {r[0]} | {r[1]:.2f} | {r[2]:.2f} | {r[2] - r[1]:+.2f} | {top} |")
        L.append("")
    (out / "per_layer_counts.md").write_text("\n".join(L), encoding="utf-8")
    (out / "per_layer_counts.json").write_text(json.dumps(cj, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))

    # ── 그림 ──
    def gain(e):
        return e["miou"]["soma"] - e["miou"]["J"]

    picks = {}
    lg = store["legacy"]
    order = sorted(lg, key=lambda k: -np.nan_to_num(gain(lg[k]), nan=-9))
    worst = min(lg, key=lambda k: np.nan_to_num(gain(lg[k]), nan=9))
    picks["legacy"] = order[:5] + ([worst] if worst not in order[:5] else [])
    h = store["hbnu"]
    isps = sorted(h, key=lambda k: -(h[k]["px"]["IS"] + h[k]["px"]["PS"]))[:4]
    rest = [k for k in h if k not in isps]
    if rest:
        best = max(rest, key=lambda k: np.nan_to_num(gain(h[k]), nan=-9))
        worst = min(rest, key=lambda k: np.nan_to_num(gain(h[k]), nan=9))
        picks["hbnu"] = isps + [best] + ([worst] if worst != best else [])
    else:
        picks["hbnu"] = isps

    names = {"legacy": "legacy_soma_vs_J.png", "hbnu": "hbnu_soma_vs_J.png"}
    heads = ["after melt", "after recoat", "human GT"] + [n for _, n, _ in models]
    ncol = len(heads)
    for d, keys in picks.items():
        fig, axes = plt.subplots(len(keys), ncol, figsize=(3.0 * ncol, 3.05 * len(keys) + 0.6), squeeze=False)
        for r, k in enumerate(keys):
            e = store[d][k]
            top = sorted(e["px"].items(), key=lambda kv: -kv[1])[:3]
            lab = k + "\n" + " ".join(f"{a} {v / 1e3:.0f}k" for a, v in top if v > 0)
            panels = [("gray", e["i0"]), ("gray", e["i1"]), ("lab", e["gt"])] + [("lab", e["pred"][m]) for m, _, _ in models]
            for c, (kind, a) in enumerate(panels):
                ax = axes[r][c]
                if kind == "gray":
                    ax.imshow(a, cmap="gray", vmin=0, vmax=255)
                else:
                    ax.imshow(COL[a.astype(np.int16) + 1])
                ax.set_xticks([]); ax.set_yticks([])
                t = heads[c] if r == 0 else ""
                if c >= 3:
                    t = (t + "\n" if t else "") + f"layer defect mIoU {e['miou'][models[c - 3][0]]:.2f}"
                ax.set_title(t, fontsize=10)
                if c == 0:
                    ax.set_ylabel(lab, fontsize=8)
        hnd = [Patch(color=COL[i + 1] / 255, label=AB[i]) for i in range(10)] + [Patch(color=COL[0] / 255, label="unlabeled")]
        fig.legend(handles=hnd, loc="lower center", ncol=11, fontsize=9, frameon=False)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / names[d], dpi=80)
        plt.close(fig)
        print(f"[panels] {out / names[d]}  ({len(keys)} 장: {keys})")


if __name__ == "__main__":
    main()
