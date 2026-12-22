"""sj_V3 — **새 공정의 앞 레이어 한두 장에 라벨이 있을 때** 그 공정의 나머지 레이어가 얼마나 오르는가 — 탐침으로 미리 본다 (2026-12-20, 탐침 — decoder 를 학습하지 않는다).

정식 실행 D (`…sjV3-J-calib-s42`) 와 같은 나눔 (`splits/joint_f0_calib_v1.json`): HBNU 검증 15 공정 가운데 9 공정의 가장 앞선 레이어 14 장을 "라벨이 있는 장" 으로 쓰고,
그 9 공정의 남은 23 장 (seenproc) · 한 장뿐이라 옮기지 못한 6 공정의 6 장 (unseenproc — 대조) · 기존 GT 22 장에서 잰다. 세 가지 방법:

    probe-J     fold 0 의 학습 레이어 259 장으로 학습한 MLP 탐침 (라벨 있는 장을 쓰지 않는다 — 기준)
    probe-D     259 + 14 장으로 학습한 MLP 탐침 (정식 실행 D 의 탐침판 — 다시 학습한다)
    kNN-mem     **학습 없이**: 그 공정의 라벨 있는 장의 토큰을 기억해 두고, 시험 토큰마다 가장 닮은 k 개의 클래스 비율을 평균한다 (few-shot AD 의 "같은 영역의 기준" 을 라벨까지 옮기는 것)
    probe-J × kNN-mem   두 확률을 곱한 것 (log p + log(q + 0.01))

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/calib_probe.py
내는 것 (이 폴더): calib_probe.json · calib_probe.md
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backbone_probe_check_2026-12-19"))
from backbone_probe import ABBR, C, G, S, extract, load_all, scores, token_x, train_probe  # noqa: E402

BACKBONE = "dinov2_vitb14_reg"
SPLIT = HERE.parents[2] / "splits" / "joint_f0_calib_v1.json"
SEEDS = (0, 1)
KS = (1, 5, 20)


@torch.no_grad()
def token_probs(probe, feats, i, dev):
    D = feats.shape[2]
    x = feats[i].to(dev).permute(2, 3, 0, 1).reshape(-1, 2, D)
    return probe(token_x(x)).softmax(1)                                          # [T, C]


@torch.no_grad()
def cm_from_token_scores(score, lab, dev):
    """score [T, C] (토큰마다의 점수) → 1036² 로 올려 argmax → 혼동 행렬."""
    z = score.reshape(G, G, C).permute(2, 0, 1)[None].float()
    pred = F.interpolate(z, size=(S, S), mode="bilinear", align_corners=False)[0].argmax(0)
    lab = lab.to(dev).long()
    ok = lab >= 0
    return torch.bincount(lab[ok] * C + pred[ok], minlength=C * C).reshape(C, C).cpu().numpy()


@torch.no_grad()
def knn_votes(feats, frac, has, mem_idx, i, k, dev):
    D = feats.shape[2]
    def tok(j):
        return F.normalize(token_x(feats[j].to(dev).permute(2, 3, 0, 1).reshape(-1, 2, D)), dim=1)
    M = torch.cat([tok(j)[has[j].reshape(-1).to(dev)] for j in mem_idx])
    L = torch.cat([frac[j].permute(1, 2, 0).reshape(-1, C)[has[j].reshape(-1)] for j in mem_idx]).float().to(dev)
    sim = tok(i) @ M.T                                                           # [T, M]
    top = sim.topk(min(k, M.shape[0]), dim=1).indices
    return L[top].mean(1)                                                        # [T, C]


def main():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.21)
    t0 = time.time()
    sp = json.loads(SPLIT.read_text())
    moved = set(sp["moved_to_train"])
    subsets = {k: set(v) for k, v in sp["subsets"].items()}
    meta, imgs, labs, frac, has, cw = load_all()
    w = torch.tensor(cw, device=dev)
    key2i = {m["key"]: i for i, m in enumerate(meta)}
    fit = [i for i, m in enumerate(meta) if m["split"] == "fit"]
    cal = [key2i[k] for k in sorted(moved)]
    test = {name: [key2i[k] for k in sorted(keys)] for name, keys in subsets.items()}
    assert not (set(cal) & {i for v in test.values() for i in v})
    feats = extract(BACKBONE, imgs, False, dev)
    del imgs
    print(f"학습 {len(fit)} · 라벨 있는 장 {len(cal)} · 시험 " + " · ".join(f"{k} {len(v)}" for k, v in test.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
    mem_of = defaultdict(list)
    for i in cal:
        mem_of[meta[i]["group"]].append(i)

    cms = defaultdict(lambda: defaultdict(lambda: np.zeros((C, C), np.int64)))       # 방법 → (부분집합 | 공정) → 혼동 행렬
    for seed in SEEDS:
        pj = train_probe("mlp", feats, frac, has, fit, w, dev, seed)
        pd_ = train_probe("mlp", feats, frac, has, fit + cal, w, dev, seed)
        for name, idx in test.items():
            for i in idx:
                g = meta[i]["group"]
                a, b = token_probs(pj, feats, i, dev), token_probs(pd_, feats, i, dev)
                for method, sc in (("probe-J", a), ("probe-D", b)):
                    cm = cm_from_token_scores(sc, labs[i], dev)
                    cms[method][name] += cm; cms[method][f"proc:{g}"] += cm
                if name == "hbnu-seenproc":
                    for k in KS:
                        q = knn_votes(feats, frac, has, mem_of[g], i, k, dev)
                        for method, sc in ((f"kNN-mem (k={k})", q), (f"probe-J × kNN-mem (k={k})", a.log() + (q + 0.01).log())):
                            cm = cm_from_token_scores(sc, labs[i], dev)
                            cms[method][name] += cm; cms[method][f"proc:{g}"] += cm
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

    out = {"backbone": BACKBONE, "seeds": list(SEEDS), "n": {k: len(v) for k, v in test.items()}, "methods": {}}
    for method, d in cms.items():
        out["methods"][method] = {k: scores(v) for k, v in d.items() if v[2:].sum() > 0}
    (HERE / "calib_probe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    L = ["# 새 공정의 앞 레이어 한두 장에 라벨이 있을 때 — 탐침으로 미리 본 것 (2026-12-20)", "",
         f"얼린 `{BACKBONE}` 의 마지막 층 토큰. 나눔은 정식 실행 D 와 같다 (라벨 있는 장 14 · 그 9 공정의 남은 23 장 · 대조 6 장 · 기존 GT 22 장). 값은 seed {list(SEEDS)} 의 혼동 행렬을 합쳐 낸 것 (1036² 의 틀).",
         "**탐침의 절대값은 decoder 보다 낮다 — 방법끼리의 차이를 본다.** 스크립트 `calib_probe.py`.", ""]
    for name, title in (("hbnu-seenproc", "라벨 있는 장과 같은 공정의 남은 23 장 (9 공정)"), ("hbnu-unseenproc", "대조 — 라벨이 한 장도 없는 6 공정의 6 장"), ("legacy", "기존 GT 검증 22 장")):
        L += [f"## {title}", "", "| 방법 | 결함 mIoU | IS · PS 합침 | 아무 결함 IoU | " + " | ".join(ABBR[2:]) + " |", "|---|---|---|---|" + "---|" * 8]
        for method, d in out["methods"].items():
            if name not in d:
                continue
            v = d[name]
            L.append(f"| {method} | {v['defect_miou']:.3f} | {v['merged_miou']:.3f} | {v['any_iou']:.3f} | " + " | ".join("—" if v["per_class"][a] is None else f"{v['per_class'][a]:.2f}" for a in ABBR[2:]) + " |")
        L.append("")
    procs = sorted(k for k in out["methods"]["probe-J"] if k.startswith("proc:") and k in out["methods"].get("kNN-mem (k=5)", {}))
    L += ["## 공정마다 (seenproc — 결함 mIoU)", "", "| 공정 | probe-J | probe-D | kNN-mem (k=5) | probe-J × kNN-mem (k=5) |", "|---|---|---|---|---|"]
    wins = defaultdict(int)
    for p in procs:
        vals = {m: out["methods"][m][p]["defect_miou"] for m in ("probe-J", "probe-D", "kNN-mem (k=5)", "probe-J × kNN-mem (k=5)")}
        for m in list(vals)[1:]:
            wins[m] += vals[m] > vals["probe-J"]
        L.append(f"| {p[5:]} | " + " | ".join(f"{v:.3f}" for v in vals.values()) + " |")
    L.append("| **probe-J 보다 높은 공정 수** | — | " + " | ".join(f"{wins[m]} / {len(procs)}" for m in ("probe-D", "kNN-mem (k=5)", "probe-J × kNN-mem (k=5)")) + " |")
    (HERE / "calib_probe.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
