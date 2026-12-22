"""sj_V3 제안의 근거 — "아무 결함 IoU" 는 칠하는 양 (동작점) 에 얼마나 끌려가나 (2026-12-19, 학습 없음 · 추론만).

`robust_metrics.py` 에서 "아무 결함 IoU" 로 다시 세면 덜 칠하는 실행 (CE + Tversky · CE + Lovász · SoMA) 이 동시 방식의 대조군보다 높게 나왔다.
그것이 "더 잘 가른다" 인지 "덜 칠하는 자리에 있다" 인지를 가른다: 실행마다 logit 에서 τ·log(클래스 가중치) 를 빼며 (τ > 0 = 덜 칠한다 — sj_V2 의 재현율 보고서와 같은 정의)
아무 결함의 정밀도 · 재현율 · IoU 를 다시 센다. 대조군을 τ 로 옮겼을 때 같은 값에 닿으면 동작점의 차이다.

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/gap_check_2026-12-19/tau_any_check.py

내는 것 (이 폴더): tau_any_check.json · tau_any_check.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gap_check import C, logits_whole  # noqa: E402
from robust_metrics import PRE, scores  # noqa: E402

from DefSeg_AM.experiments.segmentation.sj_V1_soma import config_sjv1 as sj1cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples  # noqa: E402

TAUS = (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
RUNS = [  # (표에 적는 이름, 조건, run)
    ("기준선 J (가중 CE)", "정식", f"{PRE}v9-J-s42-J"),
    ("SoMA + 가중 CE", "정식", f"{PRE}sjV1-J-soma-s42"),
    ("대조군 (가중 CE) · seed 42", "동시", f"{PRE}sjV2-J-1gpu-frozen-w10-s42"),
    ("대조군 (가중 CE) · seed 43", "동시", f"{PRE}sjV2-J-1gpu-frozen-w10-s43"),
    ("CE + Tversky · seed 42", "동시", f"{PRE}sjV2-J-1gpu-frozen-w10-tv0.7-s42"),
    ("CE + Tversky · seed 43", "동시", f"{PRE}sjV2-J-1gpu-frozen-w10-tv0.7-s43"),
    ("CE + Lovász · seed 42", "동시", f"{PRE}sjV2-J-1gpu-frozen-w10-lov-s42"),
    ("SoMA + 가중 CE · seed 42", "동시", f"{PRE}sjV2-J-1gpu-soma-w10-s42"),
    ("SoMA + CE + Tversky · seed 42", "동시", f"{PRE}sjV2-J-1gpu-soma-w10-tv0.7-s42"),
]


@torch.no_grad()
def main():
    sj1cfg.install()
    dev = torch.device("cuda")
    S = v6cfg.IMG_SIZE
    samples = {}
    for data in ("hbnu", "legacy"):
        by = {s.key: s for s in data_samples(data)}
        keys = json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"]
        samples[data] = [(k, *load_sample_native(by[k])) for k in keys]
    out = {"taus": list(TAUS), "runs": []}
    for name, cond, run in RUNS:
        t0 = time.time()
        model, _ = load_model(v6cfg.run_ckpt_dir(run, "f0") / "last.pt", dev)
        rj = json.loads((v6cfg.run_fig_dir(run, "f0") / "run.json").read_text())
        seen = set(rj.get("train_samples") or [])
        logw = torch.log(torch.tensor(rj["class_weights"], device=dev).clamp(min=1e-6))[:, None, None]
        row = {"name": name, "condition": cond, "run": run}
        for data, items in samples.items():
            assert not any(k in seen for k, *_ in items), f"{run}: {data} 의 검증 레이어를 학습에서 봤다"
            cms = {t: np.zeros((C, C), np.int64) for t in TAUS}
            for k, i0, i1, gt_np in items:
                z = logits_whole(model, i0, i1, S, dev)
                gt = torch.from_numpy(gt_np.astype(np.int64)).to(dev)
                ok = gt >= 0
                for t in TAUS:
                    pred = (z - t * logw).argmax(0)
                    cms[t] += torch.bincount(gt[ok] * C + pred[ok], minlength=C * C).reshape(C, C).cpu().numpy()
            row[data] = {f"{t:g}": scores(cms[t]) for t in TAUS}
        out["runs"].append(row)
        del model
        torch.cuda.empty_cache()
        print(f"{name:34s} " + "  ".join(f"{d}: τ0 any {row[d]['0']['any_iou']:.3f} · 최고 {max(v['any_iou'] for v in row[d].values()):.3f}" for d in samples)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        (HERE / "tau_any_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# \"아무 결함 IoU\" 는 칠하는 양에 얼마나 끌려가나 — τ 를 옮겨 다시 센 것 (2026-12-19)", "",
         "실행마다 logit 에서 τ·log(클래스 가중치) 를 뺀 예측 (τ > 0 = 덜 칠한다) 으로 다시 셌다. 추론만 · 원본 해상도 · 본 적 없는 레이어 · fold 0. 스크립트 `tau_any_check.py`.",
         "\"τ 를 고른 값\" 은 검증 레이어에서 가장 좋은 τ 를 고른 것이라 낙관적이다 — 실행끼리 같은 조건으로 견주려는 값이지 성능이 아니다.", ""]
    for data, title in (("hbnu", "HBNU 검증 43 장"), ("legacy", "기존 GT 검증 22 장")):
        L += [f"## {title}", "",
              "| 실행 | 조건 | τ = 0: 아무 결함 IoU (정밀도 · 재현율) | τ 를 고른 값: 아무 결함 IoU (τ · 정밀도 · 재현율) | τ = 0: 결함 mIoU · IS/PS 합침 | τ 를 고른 값: IS/PS 합침 (τ) |",
              "|---|---|---|---|---|---|"]
        for r in out["runs"]:
            d = r[data]
            z = d["0"]
            ta, a = max(d.items(), key=lambda kv: kv[1]["any_iou"])
            tm, m = max(d.items(), key=lambda kv: kv[1]["merged_miou"])
            L.append(f"| {r['name']} | {r['condition']} | {z['any_iou']:.3f} ({z['any_precision']:.2f} · {z['any_recall']:.2f}) | "
                     f"{a['any_iou']:.3f} (τ {float(ta):+g} · {a['any_precision']:.2f} · {a['any_recall']:.2f}) | {z['defect_miou']:.3f} · {z['merged_miou']:.3f} | {m['merged_miou']:.3f} (τ {float(tm):+g}) |")
        L.append("")
        L += [f"### {title} — τ 마다의 아무 결함 IoU", "", "| 실행 | " + " | ".join(f"τ {t:+g}" for t in TAUS) + " |", "|---|" + "---|" * len(TAUS)]
        for r in out["runs"]:
            L.append(f"| {r['name']} ({r['condition']}) | " + " | ".join(f"{r[data][f'{t:g}']['any_iou']:.3f}" for t in TAUS) + " |")
        L.append("")
    (HERE / "tau_any_check.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
