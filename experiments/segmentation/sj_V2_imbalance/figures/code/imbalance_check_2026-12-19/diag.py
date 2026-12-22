"""불균형이 점수를 어디서 깎는가 — (1) 기준선 J (fold 0) 의 혼동 행렬에서 클래스별 정밀도 · 재현율 · 오류의 행선지,
(2) 해상도 한계: 정답 라벨을 1036² 로 줄였다가 (학습이 보는 라벨) 원본 크기로 되돌린 것의 IoU — 모델이 완벽해도 넘지 못하는 값."""
import json, sys
from pathlib import Path
import numpy as np
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_label
from DefSeg_AM.common.data.image_utils import resize_label

AB = list(v6cfg.CLASS_ABBRS_V6); C = len(AB)
out = {}
FIG = Path("DefSeg_AM/experiments/segmentation/v9_staged/figures/vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J/v6/cv/f0")
for data in ("hbnu", "legacy"):
    cm = np.load(FIG / f"val-f0-{data}_native_last" / "confusion_counts.npy").astype(np.float64)   # [정답, 예측]
    cm = cm[:C, :C]
    tp = np.diag(cm); gt = cm.sum(1); pr = cm.sum(0)
    rows = {}
    for c in range(2, C):
        if gt[c] == 0 and pr[c] == 0: continue
        fn = cm[c].copy(); fn[c] = 0; fp = cm[:, c].copy(); fp[c] = 0
        rows[AB[c]] = {"iou": round(tp[c] / max(1, gt[c] + pr[c] - tp[c]), 3), "precision": round(tp[c] / max(1, pr[c]), 3), "recall": round(tp[c] / max(1, gt[c]), 3),
                       "gt_px": int(gt[c]), "pred_px": int(pr[c]), "pred_over_gt": round(pr[c] / max(1, gt[c]), 2),
                       "miss_to": {AB[j]: round(fn[j] / max(1, gt[c]), 3) for j in np.argsort(-fn)[:3] if fn[j] > 0},
                       "false_from": {AB[j]: round(fp[j] / max(1, pr[c]), 3) for j in np.argsort(-fp)[:3] if fp[j] > 0}}
    out[f"J_f0_{data}"] = rows

if "ceil" in sys.argv:
    import torch, torch.nn.functional as F
    S = 1036
    for data in ("hbnu", "legacy"):
        keys = json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"]
        by = {s.key: s for s in data_samples(data)}
        inter = np.zeros(C); union = np.zeros(C); gtpx = np.zeros(C); kept = np.zeros(C)
        for k in list(by):                                   # 전체 레이어 (검증만이 아니라) — 데이터의 성질이다
            lab = load_label(by[k].ann_path)
            small = resize_label(lab, S)
            back = F.interpolate(torch.from_numpy(small.astype(np.float32))[None, None], size=lab.shape, mode="nearest")[0, 0].numpy().astype(np.int64)
            valid = lab >= 0
            for c in range(2, C):
                g = (lab == c) & valid; p = (back == c) & valid
                inter[c] += (g & p).sum(); union[c] += (g | p).sum(); gtpx[c] += g.sum()
                kept[c] += (small == c).sum() * (lab.size / small.size)
        out[f"ceiling_{data}"] = {AB[c]: {"iou_ceiling": round(inter[c] / max(1, union[c]), 3), "px_kept_ratio": round(kept[c] / max(1, gtpx[c]), 3)} for c in range(2, C)}
print(json.dumps(out, indent=1, ensure_ascii=False))
json.dump(out, open(Path(__file__).resolve().parent / "diag.json", "w"), indent=1, ensure_ascii=False)
