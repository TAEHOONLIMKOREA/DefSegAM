"""sj_V3 — **같은 레이어의 가장 닮은 토큰을 뺀 잔차 특징** 을 더하면 본 적 없는 공정의 탐침 점수가 오르는가 (2026-12-20, 탐침 — decoder 를 학습하지 않는다).

문헌 조사의 A4 (ResAD NeurIPS 2024 · MuSc ICLR 2024 · AnomalyDINO WACV 2025 · INP-Former CVPR 2025): 토큰마다 같은 영역 (여기서는 같은 사진) 의 기준 토큰을 빼면
영역마다의 겉모습이 지워져 이상 탐지가 다른 영역으로 옮겨 간다. 우리 문제 (결함의 종류를 가린다 · 결함이 레이어 안에서 드물지 않다) 에서도 그런지 싸게 걸러 본다.

    f              특징 그대로 (기준)
    f ⊕ g_self     g = f − (같은 사진에서 가장 닮은 토큰, 자기 둘레 3 토큰 안은 빼고 찾는다)                         — MuSc · INP-Former 의 "그 사진 안에서 기준을 찾는다"
    f ⊕ g_normal   g = f − (같은 사진에서, 첫 탐침이 Powder · Printed 라 확신한 (0.9 이상) 토큰 가운데 가장 닮은 것)  — ResAD 의 "정상 기준을 뺀다" (정상은 모델의 첫 예측으로 정한다)

탐침 · 평가는 backbone_probe 와 같다 (선형 · MLP, fold 0 의 학습 레이어 259 장 → 본 적 없는 HBNU 43 · 기존 GT 22 장). 특징이 두 배라 메모리 때문에 **세 구성 모두 학습 토큰의 40% 만** 쓴다 (같은 토큰).
**읽는 법**: f 와의 차이가 seed 의 폭 · 공정 bootstrap 의 폭 (decoder 기준 ±0.05) 보다 뚜렷이 커야 decoder 에 넣어 볼 값이 있다.

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/nn_residual_probe.py
내는 것 (이 폴더): nn_residual_probe.json · nn_residual_probe.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backbone_probe_check_2026-12-19"))
from backbone_probe import ABBR, G, confusion, extract, load_all, scores, token_x, train_probe  # noqa: E402

BACKBONE = "dinov2_vitb14_reg"
RADIUS = 3
KEEP_FRAC = 0.4
CONF = 0.9
SEEDS = (0, 1)


@torch.no_grad()
def residual(feats, dev, bank=None):
    """feats [N, 2, D, G, G] half → 잔차 [N, 2, D, G, G] half. bank [N, G·G] bool (기준으로 쓸 토큰) — None 이면 그 사진의 모든 토큰."""
    yy, xx = torch.meshgrid(torch.arange(G, device=dev), torch.arange(G, device=dev), indexing="ij")
    pos = torch.stack([yy.reshape(-1), xx.reshape(-1)], 1)
    near = (pos[:, None] - pos[None]).abs().amax(-1) <= RADIUS                     # [T, T] 자기 둘레
    out = torch.empty_like(feats)
    n_fallback = 0
    for i in range(feats.shape[0]):
        for j in range(2):
            f = feats[i, j].to(dev).float().reshape(feats.shape[2], -1).T          # [T, D]
            fn = F.normalize(f, dim=1)
            sim = fn @ fn.T
            sim[near] = -2
            if bank is not None:
                b = bank[i].to(dev)
                if int(b.sum()) >= 50:
                    sim[:, ~b] = -2
                else:
                    n_fallback += 1
            g = f - f[sim.argmax(1)]
            out[i, j] = g.T.reshape(feats.shape[2], G, G).half().cpu()
    return out, n_fallback


@torch.no_grad()
def normal_bank(probe, feats, dev):
    """첫 탐침이 Powder · Printed 라 확신한 토큰 [N, G·G]."""
    D = feats.shape[2]
    bank = torch.zeros(feats.shape[0], G * G, dtype=torch.bool)
    for i in range(feats.shape[0]):
        x = feats[i].to(dev).permute(2, 3, 0, 1).reshape(-1, 2, D)
        p = probe(token_x(x)).softmax(1)
        bank[i] = ((p[:, :2].sum(1) >= CONF)).cpu()
    return bank


def main():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.21)
    t0 = time.time()
    meta, imgs, labs, frac, has, cw = load_all()
    w = torch.tensor(cw, device=dev)
    sel = {(d, sp): [i for i, m in enumerate(meta) if m["data"] == d and m["split"] == sp] for d in ("hbnu", "legacy") for sp in ("fit", "val")}
    train_idx = sel[("hbnu", "fit")] + sel[("legacy", "fit")]
    raw = extract(BACKBONE, imgs, False, dev)
    del imgs
    gsub = torch.Generator().manual_seed(7)
    has_sub = has & (torch.rand(has.shape, generator=gsub) < KEEP_FRAC)            # 학습에 쓰는 토큰 (세 구성이 같다)
    print(f"특징 {tuple(raw.shape)} · 학습 토큰 {int(has_sub[train_idx].sum()):,}  ({time.time() - t0:.0f}s)", flush=True)
    out = {"backbone": BACKBONE, "radius": RADIUS, "keep_frac": KEEP_FRAC, "variants": {}}

    def evaluate(name, feats):
        res = {}
        for kind in ("linear", "mlp"):
            runs = []
            for seed in SEEDS:
                probe = train_probe(kind, feats, frac, has_sub, train_idx, w, dev, seed)
                r = {f"{d}_{sp}": scores(confusion(probe, feats, labs, sel[(d, sp)], dev)) for d in ("hbnu", "legacy") for sp in ("val", "fit")}
                runs.append(r)
                print(f"[{name}] {kind} seed {seed}: " + "  ".join(f"{k} {r[k]['defect_miou']:.3f} (합침 {r[k]['merged_miou']:.3f} · 아무 결함 {r[k]['any_iou']:.3f})" for k in ("hbnu_val", "legacy_val", "hbnu_fit"))
                      + f"  ({time.time() - t0:.0f}s)", flush=True)
                if name == "f" and kind == "linear" and seed == 0:
                    out["_first"] = probe
            res[kind] = runs
        out["variants"][name] = res
        (HERE / "nn_residual_probe.json").write_text(json.dumps({k: v for k, v in out.items() if k != "_first"}, indent=1, ensure_ascii=False))

    evaluate("f", raw)
    bank = normal_bank(out["_first"], raw, dev)
    print(f"정상이라 확신한 토큰의 몫: {float(bank.float().mean()):.2f}", flush=True)
    g, _ = residual(raw, dev)
    evaluate("f ⊕ g_self", torch.cat([raw, g], dim=2))
    del g
    g, nfb = residual(raw, dev, bank)
    print(f"정상 기준이 50 개 미만이라 모든 토큰에서 찾은 사진: {nfb}", flush=True)
    evaluate("f ⊕ g_normal", torch.cat([raw, g], dim=2))
    del g

    L = ["# 같은 레이어의 가장 닮은 토큰을 뺀 잔차 특징을 더했을 때의 탐침 점수 (2026-12-20)", "",
         f"얼린 `{BACKBONE}` 의 마지막 층 토큰. g = f − (같은 사진의 가장 닮은 토큰, 둘레 {RADIUS} 토큰 밖에서). 세 구성 모두 학습 토큰의 {KEEP_FRAC:.0%} (같은 토큰) 로 학습한다. 값은 seed {list(SEEDS)} 의 평균 (±폭).",
         "스크립트 `nn_residual_probe.py`.", ""]
    for data, title in (("hbnu", "HBNU 의 본 적 없는 43 장"), ("legacy", "기존 GT 의 본 적 없는 22 장")):
        L += [f"## {title}", "", "| 특징 | 탐침 | 결함 mIoU | IS · PS 합침 | 아무 결함 IoU | " + " | ".join(ABBR[2:]) + " |", "|---|---|---|---|---|" + "---|" * 8]
        for name, res in out["variants"].items():
            for kind, runs in res.items():
                v = [r[f"{data}_val"] for r in runs]

                def avg(key):
                    xs = [x[key] for x in v]
                    return f"{np.mean(xs):.3f} (±{(max(xs) - min(xs)) / 2:.3f})"
                pc = []
                for a in ABBR[2:]:
                    xs = [x["per_class"][a] for x in v if x["per_class"][a] is not None]
                    pc.append(f"{np.mean(xs):.2f}" if xs else "—")
                L.append(f"| {name} | {kind} | {avg('defect_miou')} | {avg('merged_miou')} | {avg('any_iou')} | " + " | ".join(pc) + " |")
        L.append("")
    (HERE / "nn_residual_probe.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
