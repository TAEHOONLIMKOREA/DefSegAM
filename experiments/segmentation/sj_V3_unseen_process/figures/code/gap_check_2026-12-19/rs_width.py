"""gap_check — Recoater Streaking (RS) 의 정답은 얼마나 굵게 칠해져 있나, 그리고 기준선 J 는 줄의 "자리" 를 찾는가 (2026-12-19, 추론만).

RS 는 리코팅 축과 나란한 가는 줄이다 (데이터셋의 틀에서 가로 줄). 화소 IoU 는 줄의 굵기에 민감하다 — 정답이 줄을 굵게 칠한 레이어와 가늘게 칠한 레이어가 섞여 있으면
모델이 줄을 다 찾아도 IoU 가 낮다. 두 가지를 잰다.

1. 정답 RS 의 굵기 — 레이어마다: RS 가 있는 행 (그 행의 RS 화소가 너비의 2% 이상) 을 이어진 묶음 (띠) 으로 나눠 띠의 높이 (화소) 를 잰다. 레이어의 대표값 = 띠 높이의 중앙값.
2. 행 단위의 검출 (검증 레이어) — 정답 띠 가운데 J 의 예측 RS 행이 ±TOL 행 안에 있는 몫 (띠 재현율), 예측 띠 가운데 정답 RS 행이 ±TOL 행 안에 있는 몫 (띠 정밀도).

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/gap_check_2026-12-19/rs_width.py
내는 것 (이 폴더): rs_width.json
"""
import json
from pathlib import Path

import numpy as np
import torch

from DefSeg_AM.experiments.segmentation.sj_V1_soma import config_sjv1 as sj1cfg
from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native
from DefSeg_AM.experiments.segmentation.v6_diva.inference.evaluate import predict_pair
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

HERE = Path(__file__).resolve().parent
RUN_J = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"
RS = 4
ROW_FRAC = 0.02
TOL = 6          # 행 (원본 해상도)


def bands(rows: np.ndarray) -> list[tuple[int, int]]:
    """bool [H] → 이어진 True 구간의 (시작, 끝+1) 목록."""
    d = np.diff(np.concatenate([[0], rows.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def rs_rows(mask: np.ndarray) -> np.ndarray:
    return mask.sum(1) >= ROW_FRAC * mask.shape[1]


def main():
    sj1cfg.install()
    dev = torch.device("cuda")
    model, _ = load_model(v6cfg.run_ckpt_dir(RUN_J, "f0") / "last.pt", dev)
    out = {"row_frac": ROW_FRAC, "tol_rows": TOL, "data": {}}
    for data in ("hbnu", "legacy"):
        val = set(json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"])
        layers = {}
        agg = {"gt_bands": 0, "gt_hit": 0, "pred_bands": 0, "pred_hit": 0}
        for s in data_samples(data):
            i0, i1, gt = load_sample_native(s)
            g = gt == RS
            if g.sum() == 0 and s.key not in val:
                continue
            gr = rs_rows(g)
            gb = bands(gr)
            e = {"split": "val" if s.key in val else "fit", "group": s.group, "h": int(gt.shape[0]), "gt_px": int(g.sum()),
                 "gt_band_heights": [b - a for a, b in gb]}
            if s.key in val:
                with torch.no_grad():
                    pred = predict_pair(model, i0, i1, 1036, dev, resolutions=("native",))["native"].cpu().numpy()
                p = (pred == RS) & (gt >= 0)
                pr = rs_rows(p)
                pb = bands(pr)
                pr_d = np.convolve(pr.astype(np.int32), np.ones(2 * TOL + 1, dtype=np.int32), mode="same") > 0
                gr_d = np.convolve(gr.astype(np.int32), np.ones(2 * TOL + 1, dtype=np.int32), mode="same") > 0
                e.update({"pred_px": int(p.sum()), "pred_band_heights": [b - a for a, b in pb],
                          "gt_bands_hit": int(sum(pr_d[a:b].any() for a, b in gb)), "pred_bands_hit": int(sum(gr_d[a:b].any() for a, b in pb))})
                agg["gt_bands"] += len(gb); agg["gt_hit"] += e["gt_bands_hit"]
                agg["pred_bands"] += len(pb); agg["pred_hit"] += e["pred_bands_hit"]
            layers[s.key] = e
        out["data"][data] = {"layers": layers, "val_rows": agg}
        hs = [np.median(e["gt_band_heights"]) for e in layers.values() if e["gt_band_heights"]]
        print(f"{data}: RS 가 있는 레이어 {len(hs)} 장 — 띠 높이의 레이어별 중앙값: p10 {np.percentile(hs, 10):.0f} · 중앙 {np.median(hs):.0f} · p90 {np.percentile(hs, 90):.0f} · 최대 {max(hs):.0f} 화소")
        print(f"   검증: 정답 띠 {agg['gt_bands']} 개 가운데 찾은 것 {agg['gt_hit']} ({agg['gt_hit'] / max(1, agg['gt_bands']):.2f}) · "
              f"예측 띠 {agg['pred_bands']} 개 가운데 정답 근처 {agg['pred_hit']} ({agg['pred_hit'] / max(1, agg['pred_bands']):.2f})")
        ph = [h for e in layers.values() for h in e.get("pred_band_heights", [])]
        gh = [h for e in layers.values() if e["split"] == "val" for h in e["gt_band_heights"]]
        if ph and gh:
            print(f"   검증: 정답 띠의 높이 중앙 {np.median(gh):.0f} (p90 {np.percentile(gh, 90):.0f}) · 예측 띠의 높이 중앙 {np.median(ph):.0f} (p90 {np.percentile(ph, 90):.0f}) 화소")
    (HERE / "rs_width.json").write_text(json.dumps(out, indent=1))
    print("→", HERE / "rs_width.json")


if __name__ == "__main__":
    main()
