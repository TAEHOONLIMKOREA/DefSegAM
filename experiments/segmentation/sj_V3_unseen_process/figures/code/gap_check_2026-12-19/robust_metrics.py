"""sj_V3 제안의 근거 — 지금까지의 실행을 "덜 흔들리는 지표" 로 다시 센다 (2026-12-19, 학습 · 추론 없음).

이미 있는 채점 파일 (`val-f0-<data>_native_last/confusion_counts.npy` — 원본 해상도의 혼동 행렬, 행 = 정답 · 열 = 예측) 만 읽는다.

    결함 mIoU        지금의 판정 지표 — 결함 여덟 클래스의 IoU 평균 (정답이 있는 클래스만)
    IS · PS 합침     IS 와 PS 를 한 클래스로 보고 다시 센 결함 mIoU (정답이 200 화소에 못 미치는 클래스는 뺀다 — HBNU 의 DB 39 화소)
    아무 결함 IoU    결함 여덟을 하나로 묶어 "결함 / 정상" 만 가른 IoU (+ 그 정밀도 · 재현율)

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/gap_check_2026-12-19/robust_metrics.py

"IS · PS 합침" · "아무 결함 IoU" 의 정의와 200 화소의 문턱은 Claude 가 정했다 (확인 전).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEG = HERE.parents[3]
PRE = "vitb14_reg_dpt_dual_sz1036_10cls_"
MIN_GT_PX = 200

# (표에 적는 이름, 조건, run 폴더)
RUNS = [
    ("기준선 J (얼린 백본 · 가중 CE)", "정식 (GPU 4대 × 4 장)", SEG / "v9_staged" / "figures" / f"{PRE}v9-J-s42-J"),
    ("SoMA + 가중 CE", "정식 (GPU 4대 × 4 장)", SEG / "sj_V1_soma" / "figures" / f"{PRE}sjV1-J-soma-s42"),
]
LABEL_1GPU = {"J-1gpu-frozen-w10": "대조군 (얼린 백본 · 가중 CE)", "J-1gpu-frozen-w10-tv0.7": "CE + Tversky", "J-1gpu-frozen-w10-lov": "CE + Lovász",
              "J-1gpu-soma-w10": "SoMA + 가중 CE", "J-1gpu-soma-w10-tv0.7": "SoMA + CE + Tversky"}
ORDER_1GPU = list(LABEL_1GPU)


def scores(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)

    def iou(m, c):
        g, p, tp = m[c].sum(), m[:, c].sum(), m[c, c]
        return float(tp / (g + p - tp)) if g > 0 else None

    per = [iou(cm, c) for c in range(2, 10)]
    m = cm.copy()
    m[2] += m[3]
    m[:, 2] += m[:, 3]
    m = np.delete(np.delete(m, 3, 0), 3, 1)                      # IS + PS 를 한 클래스로
    merged = [iou(m, c) for c in range(2, 9) if m[c].sum() >= MIN_GT_PX]
    gd, pd, both = cm[2:].sum(), cm[:, 2:].sum(), cm[2:, 2:].sum()
    return {"defect_miou": float(np.mean([x for x in per if x is not None])), "merged_miou": float(np.mean(merged)),
            "any_iou": float(both / (gd + pd - both)), "any_precision": float(both / pd), "any_recall": float(both / gd)}


def main():
    runs = list(RUNS)
    one = []
    for d in (SEG / "sj_V2_imbalance" / "figures").glob(f"{PRE}sjV2-*"):
        variant, seed = d.name[len(PRE) + len("sjV2-"):].rsplit("-s", 1)     # 예: J-1gpu-frozen-w10-tv0.7 · 42
        one.append((ORDER_1GPU.index(variant) if variant in ORDER_1GPU else 99, int(seed), LABEL_1GPU.get(variant, variant), d))
    for _, seed, label, d in sorted(one, key=lambda x: x[:2]):
        runs.append((f"{label} · seed {seed}", "동시 (GPU 한 대 × 4 장)", d))
    out = {"min_gt_px": MIN_GT_PX, "runs": []}
    for name, cond, d in runs:
        row = {"name": name, "condition": cond, "run": d.name}
        for data in ("hbnu", "legacy"):
            f = d / "v6" / "cv" / "f0" / f"val-f0-{data}_native_last" / "confusion_counts.npy"
            row[data] = scores(np.load(f)) if f.is_file() else None
        out["runs"].append(row)
    (HERE / "robust_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# 지금까지의 실행을 덜 흔들리는 지표로 다시 센 것 (2026-12-19)", "",
         "기존 채점의 혼동 행렬만 읽었다 (학습 · 추론 없음). 원본 해상도 · 본 적 없는 레이어 · fold 0. 스크립트 `robust_metrics.py`.",
         "**같은 조건끼리만 견준다** — 정식 조건의 두 줄끼리, 동시 방식은 대조군의 두 줄 (seed 42 · 43 — 그 차이가 seed 의 흔들림이다) 과.", ""]
    for data, title in (("hbnu", "HBNU 검증 43 장 (본 적 없는 공정)"), ("legacy", "기존 GT 검증 22 장")):
        L += [f"## {title}", "", "| 실행 | 조건 | 결함 mIoU | IS · PS 합침 | 아무 결함 IoU | 아무 결함 정밀도 · 재현율 |", "|---|---|---|---|---|---|"]
        for r in out["runs"]:
            s = r[data]
            if s:
                L.append(f"| {r['name']} | {r['condition']} | {s['defect_miou']:.3f} | {s['merged_miou']:.3f} | {s['any_iou']:.3f} | {s['any_precision']:.3f} · {s['any_recall']:.3f} |")
        L.append("")
    (HERE / "robust_metrics.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
