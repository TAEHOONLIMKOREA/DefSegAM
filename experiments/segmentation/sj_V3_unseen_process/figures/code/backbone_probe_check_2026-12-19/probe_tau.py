"""선형 탐침의 ViT-B 와 ViT-L 을 "칠하는 양" 에 끌려가지 않게 견준다 — τ 를 옮겨 다시 센 것 (2026-12-19).

`backbone_probe.py` 의 "아무 결함 IoU" 는 τ = 0 한 자리의 값이다. 그 지표는 칠하는 양에 크게 끌려간다 (`../gap_check_2026-12-19/tau_any_check.md`) —
그래서 두 백본 (지금의 ViT-B/14 + register · ViT-L/14) 만 같은 탐침을 다시 학습해 (같은 seed) logit 에서 τ·log(클래스 가중치) 를 빼며 본 적 없는 레이어에서 다시 센다.
τ 를 고른 값끼리도 ViT-L 이 높으면 "더 잘 가른다" 이고, τ = 0 에서만 높으면 동작점의 차이다.

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/backbone_probe_check_2026-12-19/probe_tau.py

내는 것 (이 폴더): probe_tau.json · probe_tau.md      (얼린 특징 위의 분류기만 학습한다 — GPU 한 대 · 5분 안팎, 사람 GT 259 장)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from backbone_probe import C, CONFIGS, G, S, extract, load_all, scores, token_x, train_probe  # noqa: E402

TAUS = (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
PICK = ("B-reg (지금의 백본)", "L (register 없음)")
SEEDS = (0, 1)


@torch.no_grad()
def confusions(probe, feats, labs, idx, logw, dev) -> dict:
    cm = {t: torch.zeros(C * C, dtype=torch.int64, device=dev) for t in TAUS}
    D = feats.shape[2]
    for i in idx:
        x = feats[i].to(dev).permute(2, 3, 0, 1).reshape(-1, 2, D)
        z = probe(token_x(x)).reshape(G, G, C).permute(2, 0, 1)[None]
        z = F.interpolate(z, size=(S, S), mode="bilinear", align_corners=False)[0]
        lab = labs[i].to(dev).long()
        ok = lab >= 0
        for t in TAUS:
            cm[t] += torch.bincount(lab[ok] * C + (z - t * logw).argmax(0)[ok], minlength=C * C)
    return {t: v.reshape(C, C).cpu().numpy() for t, v in cm.items()}


def main():
    dev = torch.device("cuda")
    t0 = time.time()
    meta, imgs, labs, frac, has, cw = load_all()
    w = torch.tensor(cw, device=dev)
    logw = torch.log(w.clamp(min=1e-6))[:, None, None]
    sel = {(d, sp): [i for i, m in enumerate(meta) if m["data"] == d and m["split"] == sp] for d in ("hbnu", "legacy") for sp in ("fit", "val")}
    train_idx = sel[("hbnu", "fit")] + sel[("legacy", "fit")]
    out = {"taus": list(TAUS), "seeds": list(SEEDS), "configs": {}}
    for cname in PICK:
        bb, stretch = CONFIGS[cname]
        feats = extract(bb, imgs, stretch, dev)
        res = {}
        for kind in ("linear", "mlp"):
            runs = []
            for seed in SEEDS:
                probe = train_probe(kind, feats, frac, has, train_idx, w, dev, seed)
                r = {}
                for d in ("hbnu", "legacy"):
                    cms = confusions(probe, feats, labs, sel[(d, "val")], logw, dev)
                    r[d] = {f"{t:g}": scores(cms[t]) for t in TAUS}
                runs.append(r)
                print(f"[{cname}] {kind} seed {seed}: " + "  ".join(
                    f"{d} τ0 {r[d]['0']['any_iou']:.3f} → 최고 {max(v['any_iou'] for v in r[d].values()):.3f} · 합침 τ0 {r[d]['0']['merged_miou']:.3f} → 최고 {max(v['merged_miou'] for v in r[d].values()):.3f}"
                    for d in ("hbnu", "legacy")) + f"  ({time.time() - t0:.0f}s)", flush=True)
            res[kind] = runs
        out["configs"][cname] = res
        del feats
        (HERE / "probe_tau.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    def mean_at(runs, d, key, t):
        return float(np.mean([r[d][f"{t:g}"][key] for r in runs]))

    def best(runs, d, key):
        """τ 마다 두 seed 의 평균을 낸 뒤 가장 좋은 τ."""
        t = max(TAUS, key=lambda t: mean_at(runs, d, key, t))
        return t, mean_at(runs, d, key, t)

    L = ["# 선형 탐침의 ViT-B 와 ViT-L — τ 를 옮겨 다시 센 것 (2026-12-19)", "",
         "같은 탐침을 같은 seed 로 다시 학습해 logit 에서 τ·log(클래스 가중치) 를 빼며 (τ > 0 = 덜 칠한다) 본 적 없는 레이어에서 셌다. 1036² 의 틀 · 두 seed 의 평균. 스크립트 `probe_tau.py`.",
         "\"τ 를 고른 값\" 은 검증 레이어에서 가장 좋은 τ 를 고른 것이라 낙관적이다 — 두 백본을 같은 조건으로 견주려는 값이다.", ""]
    for d, title in (("hbnu", "HBNU 의 본 적 없는 43 장"), ("legacy", "기존 GT 의 본 적 없는 22 장")):
        L += [f"## {title}", "", "| 특징 | 탐침 | 아무 결함 IoU: τ = 0 | τ 를 고른 값 (τ) | 그때의 정밀도 · 재현율 | IS/PS 합침: τ = 0 | τ 를 고른 값 (τ) | 결함 mIoU: τ = 0 | τ 를 고른 값 (τ) |", "|---|---|---|---|---|---|---|---|---|"]
        for cname, res in out["configs"].items():
            for kind, runs in res.items():
                ta, a = best(runs, d, "any_iou")
                tm, m = best(runs, d, "merged_miou")
                tq, q = best(runs, d, "defect_miou")
                L.append(f"| {cname} | {kind} | {mean_at(runs, d, 'any_iou', 0.0):.3f} | {a:.3f} ({ta:+g}) | {mean_at(runs, d, 'any_precision', ta):.2f} · {mean_at(runs, d, 'any_recall', ta):.2f} | "
                         f"{mean_at(runs, d, 'merged_miou', 0.0):.3f} | {m:.3f} ({tm:+g}) | {mean_at(runs, d, 'defect_miou', 0.0):.3f} | {q:.3f} ({tq:+g}) |")
        L.append("")
    (HERE / "probe_tau.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
