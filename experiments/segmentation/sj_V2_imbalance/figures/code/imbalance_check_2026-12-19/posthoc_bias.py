"""진단 (학습 없음): 가중 CE 로 배운 기준선 J (fold 0) 의 logit 에서 τ·log(클래스 가중치) 를 빼면 점수가 어떻게 되는가.
가중 CE 의 최적 출력은 w_c·p(c|x) 에 비례한다 — τ=1 이면 가중치가 준 치우침을 다 걷어낸 것이다. τ 를 검증에서 고르면 낙관적이므로 경향만 본다."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from DefSeg_AM.common.data.image_utils import normalize_image, resize_image_uint8
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg
from DefSeg_AM.experiments.segmentation.v6_diva.inference.evaluate import load_model, load_sample_native
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

RUN = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"
dev = torch.device("cuda"); S = 1036; C = v6cfg.N_CLASSES_V6; AB = list(v6cfg.CLASS_ABBRS_V6)
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0]
model, ck = load_model(v6cfg.run_ckpt_dir(RUN, "f0") / "last.pt", dev)
rj = json.loads((v6cfg.run_fig_dir(RUN, "f0") / "run.json").read_text())
w = torch.tensor(rj["class_weights"], device=dev).clamp(min=1e-6)
print("class weights", dict(zip(AB, rj["class_weights"])))
logw = torch.log(w)[:, None, None]
res = {}
with torch.no_grad():
    for data in ("hbnu", "legacy"):
        keys = json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"]
        by = {s.key: s for s in data_samples(data)}
        cms = {t: torch.zeros(C * C, dtype=torch.long, device=dev) for t in TAUS}
        for k in keys:
            i0, i1, gt = load_sample_native(by[k])
            t0 = torch.from_numpy(normalize_image(resize_image_uint8(i0, S))).unsqueeze(0).to(dev)
            t1 = torch.from_numpy(normalize_image(resize_image_uint8(i1, S))).unsqueeze(0).to(dev)
            z = F.interpolate(model(t0, t1), size=i0.shape, mode="bilinear", align_corners=False)[0]
            g = torch.from_numpy(gt.astype(np.int64)).to(dev); ok = g >= 0
            for t in TAUS:
                p = (z - t * logw).argmax(0)
                cms[t] += torch.bincount(g[ok] * C + p[ok], minlength=C * C)
        res[data] = {}
        for t in TAUS:
            cm = cms[t].reshape(C, C).double().cpu().numpy()
            tp = np.diag(cm); gtp = cm.sum(1); prp = cm.sum(0)
            iou = tp / np.maximum(1, gtp + prp - tp)
            present = [c for c in range(2, C) if gtp[c] > 0]
            res[data][str(t)] = {"defect_miou": float(np.mean([iou[c] for c in present])), "iou": {AB[c]: round(float(iou[c]), 3) for c in range(C)},
                                 "pred_over_gt": {AB[c]: round(float(prp[c] / max(1, gtp[c])), 2) for c in range(2, C)}}
            print(data, f"tau={t:4.2f}  defect mIoU {res[data][str(t)]['defect_miou']:.3f}  ", {AB[c]: round(float(iou[c]), 3) for c in range(2, C)}, flush=True)
json.dump(res, open(Path(__file__).resolve().parent / "posthoc_bias.json", "w"), indent=1)
