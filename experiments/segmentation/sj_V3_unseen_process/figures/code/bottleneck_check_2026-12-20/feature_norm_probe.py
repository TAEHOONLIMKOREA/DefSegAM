"""sj_V3 — 얼린 특징을 **레이어 · 공정 단위로 표준화** 하면 본 적 없는 공정의 탐침 점수가 오르는가 (2026-12-20, 선형 탐침 — decoder 를 학습하지 않는다).

가설 (error_budget.md 에서): 본 적 없는 공정에서 OM 은 거의 전부 Printed 로, IS 와 PS 는 서로로 읽힌다 — "그 공정의 정상에 견줘야 보이는" 클래스다.
얼린 특징에서 공정마다의 치우침을 빼면 (그 공정의 토큰 평균을 빼고 표준편차로 나눈다 — 라벨을 쓰지 않는다) 그 클래스가 옮겨 가는지 본다.

    none      특징 그대로 (backbone_probe 의 "B-reg" 와 같은 값이 다시 나와야 한다)
    layer     레이어 · 사진마다: 그 사진의 토큰 5,476 개의 채널별 평균 · 표준편차로 표준화
    process   공정 (기존 GT 는 소스) · 사진마다: 그 공정의 라벨 레이어 전부의 토큰으로 표준화 (검증 공정은 자기 검증 레이어의 사진으로 — 라벨은 쓰지 않는다)

탐침 · 학습 자료 · 평가는 `backbone_probe_check_2026-12-19/backbone_probe.py` 그대로다 (fold 0 의 학습 레이어 259 장 → 본 적 없는 HBNU 43 · 기존 GT 22 장, 1036² 의 틀).
**읽는 법**: none 과의 차이를 본다. 탐침의 차이가 decoder 를 학습한 뒤에도 남는다는 보장은 없다 (거르는 용도).

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/feature_norm_probe.py
내는 것 (이 폴더): feature_norm_probe.json · feature_norm_probe.md
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backbone_probe_check_2026-12-19"))
from backbone_probe import ABBR, confusion, extract, load_all, scores, train_probe  # noqa: E402

BACKBONE = "dinov2_vitb14_reg"
VARIANTS = ("none", "layer", "process")


def standardize(feats: torch.Tensor, meta: list, how: str) -> torch.Tensor:
    """feats [N, 2, D, G, G] (half, CPU) → 같은 모양. 채널별 (x − 평균) / 표준편차 — 평균 · 표준편차를 내는 범위가 how."""
    if how == "none":
        return feats
    out = torch.empty_like(feats)
    if how == "layer":
        for i in range(feats.shape[0]):
            x = feats[i].float()                                    # [2, D, G, G]
            mu, sd = x.mean(dim=(2, 3), keepdim=True), x.std(dim=(2, 3), keepdim=True)
            out[i] = ((x - mu) / sd.clamp(min=1e-3)).half()
        return out
    groups = defaultdict(list)
    for i, m in enumerate(meta):
        groups[(m["data"], m["group"])].append(i)
    for idx in groups.values():
        x = feats[idx].float()                                      # [n, 2, D, G, G]
        mu, sd = x.mean(dim=(0, 3, 4), keepdim=True), x.std(dim=(0, 3, 4), keepdim=True)
        out[idx] = ((x - mu) / sd.clamp(min=1e-3)).half()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--kinds", nargs="+", default=["linear", "mlp"])
    args = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    meta, imgs, labs, frac, has, cw = load_all()
    w = torch.tensor(cw, device=dev)
    sel = {(d, sp): [i for i, m in enumerate(meta) if m["data"] == d and m["split"] == sp] for d in ("hbnu", "legacy") for sp in ("fit", "val")}
    train_idx = sel[("hbnu", "fit")] + sel[("legacy", "fit")]
    raw = extract(BACKBONE, imgs, False, dev)
    del imgs
    print(f"레이어 {len(meta)} 장 · 특징 {tuple(raw.shape)} ({time.time() - t0:.0f}s)", flush=True)
    out = {"backbone": BACKBONE, "seeds": args.seeds, "variants": {}}
    for how in VARIANTS:
        feats = standardize(raw, meta, how)
        res = {}
        for kind in args.kinds:
            runs = []
            for seed in args.seeds:
                probe = train_probe(kind, feats, frac, has, train_idx, w, dev, seed)
                r = {f"{d}_{sp}": scores(confusion(probe, feats, labs, sel[(d, sp)], dev)) for d in ("hbnu", "legacy") for sp in ("val", "fit")}
                runs.append(r)
                print(f"[{how}] {kind} seed {seed}: " + "  ".join(f"{k} {r[k]['defect_miou']:.3f} (합침 {r[k]['merged_miou']:.3f} · 아무 결함 {r[k]['any_iou']:.3f})"
                                                                for k in ("hbnu_val", "legacy_val", "hbnu_fit", "legacy_fit")), flush=True)
            res[kind] = runs
        out["variants"][how] = res
        if how != "none":
            del feats
        (HERE / "feature_norm_probe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    L = ["# 얼린 특징을 레이어 · 공정 단위로 표준화했을 때의 탐침 점수 (2026-12-20)", "",
         f"백본 `{BACKBONE}` (얼림) 의 마지막 층 토큰 위의 탐침. 학습 = fold 0 의 학습 레이어 259 장, 평가 = 본 적 없는 레이어 (1036² 의 틀). 값은 seed {args.seeds} 의 평균 (괄호 = 평균에서 벗어난 폭).",
         "표준화는 라벨을 쓰지 않는다 — layer = 그 사진의 토큰, process = 그 공정 (기존 GT 는 소스) 의 레이어들의 토큰으로 채널별 평균을 빼고 표준편차로 나눈다.", ""]
    for data, title in (("hbnu", "HBNU 의 본 적 없는 43 장"), ("legacy", "기존 GT 의 본 적 없는 22 장")):
        L += [f"## {title}", "", "| 표준화 | 탐침 | 결함 mIoU | IS · PS 합침 | 아무 결함 IoU | " + " | ".join(ABBR[2:]) + " | 학습한 레이어의 결함 mIoU |",
              "|---|---|---|---|---|" + "---|" * 8 + "---|"]
        for how, res in out["variants"].items():
            for kind, runs in res.items():
                v = [r[f"{data}_val"] for r in runs]
                f = [r[f"{data}_fit"]["defect_miou"] for r in runs]

                def avg(key):
                    xs = [x[key] for x in v]
                    return f"{np.mean(xs):.3f} (±{(max(xs) - min(xs)) / 2:.3f})"
                pc = []
                for a in ABBR[2:]:
                    xs = [x["per_class"][a] for x in v if x["per_class"][a] is not None]
                    pc.append(f"{np.mean(xs):.3f}" if xs else "—")
                L.append(f"| {how} | {kind} | {avg('defect_miou')} | {avg('merged_miou')} | {avg('any_iou')} | " + " | ".join(pc) + f" | {np.mean(f):.3f} |")
        L.append("")
    (HERE / "feature_norm_probe.md").write_text("\n".join(L) + "\n")
    print(f"→ {HERE}/feature_norm_probe.{{json,md}}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
