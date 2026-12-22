"""sj_V3 — RS 는 **판을 가로지르는 줄** 이라는 구조를 쓰면 본 적 없는 공정의 RS 가 오르는가 (2026-12-20, 추론만 — 기준선 J 를 다시 학습하지 않는다).

기준선 J 는 본 적 없는 공정의 RS 를 줄 단위로는 대부분 찾지만 화소 재현율은 0.30 이다 (토막만 칠한다). 예측을 가로로 잇는 것 (rule_checks.md 의 닫기) 은 효과가 없었다 —
토막 사이가 멀다. 여기서는 **행 전체의 증거** 를 본다:

    e(y) = 그 행의 화소들의 P(RS) 평균 (softmax, 위 · 아래 2 행을 함께 평균)
    e(y) ≥ t 인 행에서, J 가 Powder 라 한 화소를 RS 로 바꾼다 (다른 결함 · Printed 는 그대로)

먼저 정답을 센다 — RS 정답 화소 가운데 "정답 RS 가 그 행의 절반 이상을 덮는 행" 에 든 몫 (RS 가 정말 판을 가로지르는 줄인가).
t 는 **다른 공정에서 고른다**: 검증 공정 하나를 뺀 나머지 검증 공정에서 RS 의 IoU 가 가장 높은 t 를 그 공정에 건다 (공정 단위로 돌아가며 — 학습 레이어에서는 J 가 이미 RS 를 다 칠해 고를 수 없다).

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/rs_row_prior.py
내는 것 (이 폴더): rs_row_prior.json · rs_row_prior.md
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
sys.path.insert(0, str(HERE.parent / "gap_check_2026-12-19"))
from gap_check import RUN_J, logits_whole  # noqa: E402

from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples  # noqa: E402

POW, RS = 0, 4
T_GRID = (0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 2.0)        # 2.0 = 규칙을 걸지 않는다
BAND = 5


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.18)
    t0 = time.time()
    model, _ = load_model(v6cfg.run_ckpt_dir(RUN_J, "f0") / "last.pt", dev)
    rows = []
    for data in ("hbnu", "legacy"):
        val = set(json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"])
        for s in data_samples(data):
            split = "val" if s.key in val else "fit"
            if data == "legacy" and split != "val":
                continue
            i0, i1, gt = load_sample_native(s)
            g = torch.from_numpy(gt.astype(np.int64)).to(dev)
            ok = g >= 0
            prob = logits_whole(model, i0, i1, v6cfg.IMG_SIZE, dev).softmax(0)
            pred = prob.argmax(0)
            e = prob[RS].mean(1)                                                      # [H]
            e = F.avg_pool1d(e[None, None], BAND, stride=1, padding=BAND // 2, count_include_pad=False)[0, 0]
            gt_rs = (g == RS)
            cover = gt_rs.float().mean(1)
            cover = F.max_pool1d(cover[None, None], BAND, stride=1, padding=BAND // 2)[0, 0]
            n_rs = int(gt_rs.sum())
            rec = {"data": data, "key": s.key, "group": s.group, "split": split, "rs_px": n_rs,
                   "rs_px_fullrow": int(gt_rs[cover >= 0.5].sum()), "rs_px_row25": int(gt_rs[cover >= 0.25].sum()), "t": {}}
            for t in T_GRID:
                p = (pred == RS) | ((e >= t)[:, None] & (pred == POW))
                rec["t"][str(t)] = [int((p & gt_rs & ok).sum()), int((p & ~gt_rs & ok).sum()), int((~p & gt_rs & ok).sum())]
            rows.append(rec)
        print(f"  {data} done ({time.time() - t0:.0f}s)", flush=True)

    def agg(rs, t):
        a = np.sum([r["t"][str(t)] for r in rs], axis=0) if rs else np.zeros(3)
        tp, fp, fn = a
        return {"iou": float(tp / max(1, tp + fp + fn)), "precision": float(tp / max(1, tp + fp)), "recall": float(tp / max(1, tp + fn))}

    f3 = lambda d: f"{d['iou']:.3f} ({d['precision']:.2f} · {d['recall']:.2f})"
    sets = {"hbnu_fit": [r for r in rows if r["data"] == "hbnu" and r["split"] == "fit"], "hbnu_val": [r for r in rows if r["data"] == "hbnu" and r["split"] == "val"],
            "legacy_val": [r for r in rows if r["data"] == "legacy"]}
    out = {"run": RUN_J, "band": BAND, "t_grid": list(T_GRID), "sets": {k: {str(t): agg(v, t) for t in T_GRID} for k, v in sets.items()}, "gt": {}}
    md = ["# RS 의 \"행 전체의 증거\" 규칙 — 기준선 J 의 예측에 건 것 (2026-12-20)", "",
          f"e(y) = 그 행의 P(RS) 평균 (위 · 아래 {BAND // 2} 행을 함께). e(y) ≥ t 인 행에서 J 가 Powder 라 한 화소를 RS 로 바꾼다. 값은 RS 의 IoU (정밀도 · 재현율), 화소를 합쳐 센다. 스크립트 `rs_row_prior.py`.", "",
          "## 정답의 RS 는 판을 가로지르는 줄인가", "", "| | RS 화소 | 정답 RS 가 행의 절반 이상을 덮는 행에 든 몫 | 1/4 이상을 덮는 행에 든 몫 |", "|---|---|---|---|"]
    for k, title in (("hbnu_fit", "HBNU 학습 156 장"), ("hbnu_val", "HBNU 검증 43 장"), ("legacy_val", "기존 GT 검증 22 장")):
        n = sum(r["rs_px"] for r in sets[k]); a = sum(r["rs_px_fullrow"] for r in sets[k]); b = sum(r["rs_px_row25"] for r in sets[k])
        out["gt"][k] = {"rs_px": n, "share_fullrow": a / max(1, n), "share_row25": b / max(1, n)}
        md.append(f"| {title} | {n:,} | {a / max(1, n):.0%} | {b / max(1, n):.0%} |")
    md += ["", "## t 를 훑은 것", "", "| t | " + " | ".join("규칙 없음" if t > 1 else str(t) for t in T_GRID) + " |", "|---|" + "---|" * len(T_GRID)]
    for k, title in (("hbnu_fit", "HBNU 학습 156 장"), ("hbnu_val", "**HBNU 검증 43 장**"), ("legacy_val", "기존 GT 검증 22 장")):
        md.append(f"| {title} | " + " | ".join(f3(out["sets"][k][str(t)]) for t in T_GRID) + " |")
    # 공정 하나를 빼고 고른 t 를 그 공정에 건다
    for k in ("hbnu_val", "legacy_val"):
        groups = defaultdict(list)
        for r in sets[k]:
            groups[r["group"]].append(r)
        tot = np.zeros(3); picks = {}
        for gname, rs in groups.items():
            rest = [r for g2, r2 in groups.items() if g2 != gname for r in r2]
            t = max(T_GRID, key=lambda t: agg(rest, t)["iou"])
            picks[gname] = t
            tot += np.sum([r["t"][str(t)] for r in rs], axis=0)
        tp, fp, fn = tot
        lopo = {"iou": float(tp / max(1, tp + fp + fn)), "precision": float(tp / max(1, tp + fp)), "recall": float(tp / max(1, tp + fn))}
        out[f"{k}_lopo"] = {"score": lopo, "picked_t": picks}
        md += ["", f"**{'HBNU 검증' if k == 'hbnu_val' else '기존 GT 검증'} — 공정 (소스) 하나를 빼고 고른 t 를 그 공정에 건 것**: {f3(lopo)}  ← 규칙 없음 {f3(out['sets'][k]['2.0'])}  (고른 t: {sorted(set(picks.values()))})"]
    (HERE / "rs_row_prior.json").write_text(json.dumps({**out, "rows": rows}, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "rs_row_prior.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
