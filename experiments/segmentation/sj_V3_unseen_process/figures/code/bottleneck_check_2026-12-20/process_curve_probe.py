"""sj_V3 — **학습에 넣는 HBNU 공정의 수** 에 따라 본 적 없는 공정의 탐침 점수가 어떻게 자라는가 (2026-12-20, 탐침 — decoder 를 학습하지 않는다).

물음 (문헌 조사의 A3 · DomainBed / WILDS: 영역 밖의 성능은 학습 영역의 다양성을 따른다): 라벨을 더 모은다면 **공정을 늘리는 쪽** 인가 **공정마다의 레이어를 늘리는 쪽** 인가.

    procs p     HBNU 학습 공정 53 개 가운데 무작위 p (0 · 25 · 50 · 75 · 100%) 의 레이어 전부 + 기존 GT 의 학습 레이어 103 장 (늘 넣는다)
    1 / proc    HBNU 학습 공정 전부에서 레이어 한 장씩 (무작위) + 기존 GT — 레이어 수가 비슷한 "procs 34%" 와 견준다 (같은 레이어 수 · 공정이 세 배)

탐침 = backbone_probe 의 MLP 탐침 (얼린 `dinov2_vitb14_reg` 의 마지막 층 토큰), 평가 = fold 0 의 본 적 없는 HBNU 43 장 · 기존 GT 22 장 (1036² 의 틀).
**읽는 법**: 탐침의 절대값은 decoder 보다 낮다 (전부 넣었을 때 0.13 — decoder 는 0.218). 보는 것은 기울기 (아직 오르는 중인가) 와 두 방식의 차이다.

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/process_curve_probe.py
내는 것 (이 폴더): process_curve_probe.json · process_curve_probe.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backbone_probe_check_2026-12-19"))
from backbone_probe import ABBR, confusion, extract, load_all, scores, train_probe  # noqa: E402

BACKBONE = "dinov2_vitb14_reg"
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)
SUBSETS = (0, 1, 2)                      # 공정을 뽑는 seed
MATCH_FRAC = 0.34                        # "1 / proc" 과 레이어 수가 비슷한 공정 몫


def main():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.21)        # 정식 학습과 같은 GPU — 넘치면 이쪽이 멈추게 (약 6.8 GB)
    t0 = time.time()
    meta, imgs, labs, frac, has, cw = load_all()
    w = torch.tensor(cw, device=dev)
    sel = {(d, sp): [i for i, m in enumerate(meta) if m["data"] == d and m["split"] == sp] for d in ("hbnu", "legacy") for sp in ("fit", "val")}
    feats = extract(BACKBONE, imgs, False, dev)
    del imgs
    procs = sorted({meta[i]["group"] for i in sel[("hbnu", "fit")]})
    by_proc = {p: [i for i in sel[("hbnu", "fit")] if meta[i]["group"] == p] for p in procs}
    print(f"HBNU 학습 공정 {len(procs)} 개 · 레이어 {len(sel[('hbnu', 'fit')])} 장  ({time.time() - t0:.0f}s)", flush=True)
    runs = []

    def run(name, hb_idx, seed, n_proc):
        train_idx = sel[("legacy", "fit")] + hb_idx
        probe = train_probe("mlp", feats, frac, has, train_idx, w, dev, 0)
        r = {"name": name, "subset_seed": seed, "n_proc": n_proc, "n_hbnu_layers": len(hb_idx),
             **{f"{d}_val": scores(confusion(probe, feats, labs, sel[(d, 'val')], dev)) for d in ("hbnu", "legacy")}}
        runs.append(r)
        print(f"[{name}] seed {seed}: 공정 {n_proc} · HBNU {len(hb_idx)} 장 → hbnu_val {r['hbnu_val']['defect_miou']:.3f} (합침 {r['hbnu_val']['merged_miou']:.3f} · 아무 결함 {r['hbnu_val']['any_iou']:.3f})"
              f"  legacy_val {r['legacy_val']['defect_miou']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        (HERE / "process_curve_probe.json").write_text(json.dumps({"backbone": BACKBONE, "n_procs": len(procs), "runs": runs}, indent=1, ensure_ascii=False))

    for f in FRACS:
        for seed in (SUBSETS if 0 < f < 1 else (0,)):
            rng = np.random.default_rng(100 + seed)
            pick = list(rng.permutation(procs)[: int(round(f * len(procs)))])
            run(f"procs {f:.0%}", [i for p in pick for i in by_proc[p]], seed, len(pick))
    for seed in SUBSETS:
        rng = np.random.default_rng(200 + seed)
        run("1 / proc", [int(rng.choice(by_proc[p])) for p in procs], seed, len(procs))
        rng = np.random.default_rng(300 + seed)
        pick = list(rng.permutation(procs)[: int(round(MATCH_FRAC * len(procs)))])
        run(f"procs {MATCH_FRAC:.0%}", [i for p in pick for i in by_proc[p]], seed, len(pick))

    names = []
    for r in runs:
        if r["name"] not in names:
            names.append(r["name"])
    L = ["# 학습에 넣는 HBNU 공정의 수에 따른 탐침 점수 (2026-12-20)", "",
         f"얼린 `{BACKBONE}` 의 마지막 층 토큰 위의 MLP 탐침. 기존 GT 의 학습 레이어 103 장은 늘 넣는다. 평가 = fold 0 의 본 적 없는 레이어. 값은 공정을 뽑는 seed 들의 평균 (최소 – 최대).",
         "**탐침의 절대값은 decoder 보다 낮다 — 기울기와 두 방식의 차이를 본다.** 스크립트 `process_curve_probe.py`.", "",
         "| 학습에 넣은 HBNU | 공정 | 레이어 | HBNU 검증 43 장: 결함 mIoU | IS · PS 합침 | 아무 결함 IoU | " + " | ".join(ABBR[2:9]) + " | 기존 GT 검증 22 장 |", "|---|---|---|---|---|---|" + "---|" * 7 + "---|"]
    for n in names:
        rs = [r for r in runs if r["name"] == n]

        def stat(fn):
            xs = [fn(r) for r in rs]
            return f"{np.mean(xs):.3f}" + (f" ({min(xs):.3f} – {max(xs):.3f})" if len(xs) > 1 else "")
        pc = []
        for a in ABBR[2:9]:
            xs = [r["hbnu_val"]["per_class"][a] for r in rs if r["hbnu_val"]["per_class"][a] is not None]
            pc.append(f"{np.mean(xs):.2f}" if xs else "—")
        L.append(f"| {n} | {np.mean([r['n_proc'] for r in rs]):.0f} | {np.mean([r['n_hbnu_layers'] for r in rs]):.0f} | {stat(lambda r: r['hbnu_val']['defect_miou'])} | {stat(lambda r: r['hbnu_val']['merged_miou'])} | "
                 f"{stat(lambda r: r['hbnu_val']['any_iou'])} | " + " | ".join(pc) + f" | {stat(lambda r: r['legacy_val']['defect_miou'])} |")
    (HERE / "process_curve_probe.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
