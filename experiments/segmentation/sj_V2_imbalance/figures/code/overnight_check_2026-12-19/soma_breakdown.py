"""밤사이 실행 — 결함 mIoU 의 차이가 어디서 오는가를 가른다 (2026-12-19).

읽는 것: 실행마다의 채점 결과 (metrics.json · confusion_counts.npy) 뿐이다 — 모델을 돌리지 않는다.
내는 것: 이 폴더의 breakdown.md · breakdown.json

  ① IS ↔ PS — 두 클래스가 서로 바뀌는 정도 (HBNU 의 결함 mIoU 가 흔들리는 자리)
  ② IS 와 PS 를 한 클래스로 합쳐 다시 센 결함 mIoU (혼동 행렬에서 다시 계산)
  ③ 기존 GT — 소스 (장비) 마다의 결함 mIoU
  ④ HBNU — 공정마다의 결함 mIoU 가 대조군 둘보다 높은 공정의 수
  ⑤ 1036² 에서의 결함 mIoU

실행: cd /home/taehoon && DefSeg_AM/venv/bin/python -B <이 파일>
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parent.parent
PRE = "vitb14_reg_dpt_dual_sz1036_10cls_sjV2-"
RUNS = [
    ("ctl42", "대조군 seed 42", "J-1gpu-frozen-w10-s42"),
    ("ctl43", "대조군 seed 43", "J-1gpu-frozen-w10-s43"),
    ("tv42", "얼린 백본 · CE + Tversky", "J-1gpu-frozen-w10-tv0.7-s42"),
    ("tv43", "얼린 백본 · CE + Tversky seed 43", "J-1gpu-frozen-w10-tv0.7-s43"),
    ("lov42", "얼린 백본 · CE + Lovász", "J-1gpu-frozen-w10-lov-s42"),
    ("soma", "SoMA · 기준선의 손실", "J-1gpu-soma-w10-s42"),
    ("somatv", "SoMA · CE + Tversky", "J-1gpu-soma-w10-tv0.7-s42"),
]
AB = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
DEF = list(range(2, 10))


def load(run, data, res="native"):
    d = FIG / (PRE + run) / "v6" / "cv" / "f0" / f"val-f0-{data}_{res}_last"
    if not (d / "metrics.json").exists():
        return None, None
    return json.loads((d / "metrics.json").read_text()), np.load(d / "confusion_counts.npy")


def iou_from(c):
    tp = np.diag(c).astype(float)
    den = c.sum(0) + c.sum(1) - tp
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan), c.sum(1)


def merged_miou(c, min_px=1000):
    """IS (2) 와 PS (3) 를 한 클래스로 합친 뒤의 결함 mIoU. 정답이 min_px 에 못 미치는 클래스는 뺀다."""
    keep = [0, 1, 2, 4, 5, 6, 7, 8, 9]
    m = c.copy()
    m[2, :] += m[3, :]
    m[:, 2] += m[:, 3]
    m = m[np.ix_(keep, keep)]
    iou, sup = iou_from(m)
    idx = [i for i in range(2, len(keep)) if sup[i] >= min_px]
    return float(np.nanmean(iou[idx])), float(iou[2])


def plain_miou(c, min_px=1000, drop=()):
    iou, sup = iou_from(c)
    idx = [i for i in DEF if sup[i] >= min_px and AB[i] not in drop]
    return float(np.nanmean(iou[idx]))


out = {}
L = ["# 밤사이 실행 — 차이가 어디서 오는가 (2026-12-19)", "",
     "채점 결과의 혼동 행렬에서 다시 센 것이다 (모델을 돌리지 않았다). 원본 해상도 · 본 적 없는 레이어 · fold 0 · "
     "동시 방식 (GPU 한 대 × 4 장). 아직 끝나지 않은 실행은 줄이 없다.", ""]

for data, dname in (("hbnu", "HBNU 43"), ("legacy", "기존 GT 22")):
    L += [f"## {dname}", "", "### ① IS ↔ PS", "",
          "| 실행 | 결함 mIoU | IS IoU | PS IoU | PS 를 IS 라 함 | IS 를 PS 라 함 | PS 를 분말이라 함 | IS ∪ PS 의 IoU | "
          "IS · PS 를 합쳐 센 결함 mIoU | PS 를 뺀 결함 mIoU | IS · PS 를 둘 다 뺀 결함 mIoU |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    out[data] = {}
    for key, name, run in RUNS:
        m, c = load(run, data)
        if m is None:
            continue
        o = m["overall"]
        row = c[3].astype(float)
        rowi = c[2].astype(float)
        mm, u = merged_miou(c)
        nops = plain_miou(c, drop=("PS",))
        noisps = plain_miou(c, drop=("IS", "PS"))
        out[data][key] = dict(defect_miou=o["defect_miou"], is_iou=o["iou"][2], ps_iou=o["iou"][3],
                              ps_as_is=row[2] / row.sum(), is_as_ps=rowi[3] / rowi.sum(),
                              ps_as_powder=row[0] / row.sum(), union_iou=u, merged_miou=mm, miou_no_ps=nops, miou_no_isps=noisps)
        r = out[data][key]
        L.append(f"| {name} | {r['defect_miou']:.3f} | {r['is_iou']:.3f} | {r['ps_iou']:.3f} | {r['ps_as_is']:.2f} | "
                 f"{r['is_as_ps']:.2f} | {r['ps_as_powder']:.2f} | {r['union_iou']:.3f} | {r['merged_miou']:.3f} | {r['miou_no_ps']:.3f} | {r['miou_no_isps']:.3f} |")
    L += ["", "IS · PS 를 합쳐 센 값 = 두 클래스를 한 클래스로 보고 (서로 바뀐 것을 틀린 것으로 세지 않는다) 나머지 여섯 결함과 평균한 것. "
          "정답이 1,000 화소에 못 미치는 클래스 (HBNU 의 DB 39 화소) 는 뺐다 — 그래서 표의 '결함 mIoU' (여덟 클래스) 와 분모가 다르다.", ""]

    # ③ / ④ 소스 · 공정마다
    groups = None
    per = {}
    for key, name, run in RUNS:
        m, _ = load(run, data)
        if m is None:
            continue
        per[key] = {g: (v["defect_miou"], int(sum(v["support_px"][2:]))) for g, v in m["by_group"].items()}
        groups = list(m["by_group"].keys())
    keys = [k for k, _, _ in RUNS if k in per]
    names = {k: n for k, n, _ in RUNS}
    if data == "legacy":
        L += ["### ③ 소스 (장비) 마다의 결함 mIoU", "", "| 소스 | 결함 화소 | " + " | ".join(names[k] for k in keys) + " |",
              "|---|---|" + "---|" * len(keys)]
        for g in groups:
            L.append(f"| {g} | {per[keys[0]][g][1]:,} | " + " | ".join(
                "—" if per[k][g][0] is None else f"{per[k][g][0]:.3f}" for k in keys) + " |")
        L += ["", "소스마다의 값은 그 소스의 레이어에 정답이 있는 결함 클래스만의 평균이다 (v6 의 채점 그대로).", ""]
    else:
        L += ["### ④ 공정마다의 결함 mIoU — 대조군 둘과 견준 수", ""]
        if "ctl42" in per and "ctl43" in per:
            L += ["| 실행 | 두 대조군보다 높은 공정 | 두 대조군 사이 | 두 대조군보다 낮은 공정 | 공정 평균 |", "|---|---|---|---|---|"]
            for k in keys:
                hi = mid = lo = 0
                vals = []
                for g in groups:
                    v = per[k][g][0]
                    a, b = per["ctl42"][g][0], per["ctl43"][g][0]
                    if v is None or a is None or b is None:
                        continue
                    vals.append(v)
                    if v > max(a, b) + 1e-9:
                        hi += 1
                    elif v < min(a, b) - 1e-9:
                        lo += 1
                    else:
                        mid += 1
                L.append(f"| {names[k]} | {hi} | {mid} | {lo} | {np.mean(vals):.3f} |")
            L += ["", f"공정 {len(groups)} 개. 대조군 자신의 줄은 정의대로 전부 '사이' 다.", ""]
        out[data + "_by_group"] = {k: {g: per[k][g][0] for g in groups} for k in keys}
    if data == "legacy":
        out[data + "_by_group"] = {k: {g: per[k][g][0] for g in groups} for k in keys}

# ⑤ 1036²
L += ["## ⑤ 1036² 에서의 결함 mIoU", "", "| 실행 | HBNU 43 — 원본 해상도 | 1036² | 기존 GT 22 — 원본 해상도 | 1036² |", "|---|---|---|---|---|"]
out["resized"] = {}
for key, name, run in RUNS:
    vals = []
    for data in ("hbnu", "legacy"):
        for res in ("native", "resized"):
            m, _ = load(run, data, res)
            vals.append(None if m is None else m["overall"]["defect_miou"])
    if vals[0] is None:
        continue
    out["resized"][key] = vals
    L.append(f"| {name} | " + " | ".join("—" if v is None else f"{v:.3f}" for v in vals) + " |")
L.append("")

(HERE / "breakdown.md").write_text("\n".join(L), encoding="utf-8")
(HERE / "breakdown.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n".join(L))
