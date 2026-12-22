"""정식 조건 (GPU 4대 × 4 장) 의 SoMA + 가중 CE 를 기준선 J 와 견준다 (2026-12-19).

읽는 것: 두 실행의 채점 결과 (metrics.json · confusion_counts.npy) · 학습 기록 (result.json · curve.csv · soma_curve.csv) ·
재현율 보고서 (sj_V2_imbalance/figures/recall_report/<run>__f0/recall_report.json) 뿐이다 — 모델을 돌리지 않는다.
참고 줄로 밤사이의 동시 방식 (GPU 한 대 × 4 장) 실행 셋 (대조군 seed 42 · 43, SoMA) 도 읽는다 — 정식 조건의 두 줄과 바로 견주는 값이 아니다.

내는 것: 이 폴더의 formal_vs_J.md · formal_vs_J.json

  ① 결함 mIoU — 원본 해상도 · 1036², 두 검증 몫, 기준선 J 와의 차이 (문턱 ±0.02)
  ② 클래스마다의 IoU
  ③ IS ↔ PS — 두 클래스를 합쳐 센 값 · 뺀 값 · 서로 바뀐 몫
  ④ 기존 GT 의 소스마다 · HBNU 의 공정마다
  ⑤ 재현율 쪽 — 정밀도 · 재현율 · F2 · 객체 재현율 · 헛짚은 객체, 같은 재현율에서의 정밀도
  ⑥ 칠한 양
  ⑦ 학습 — 시간 · 백본이 움직인 정도 · 학습 중의 검증 곡선

실행: cd /home/taehoon && DefSeg_AM/venv/bin/python -B <이 파일>
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEG = HERE.parents[3]                                  # experiments/segmentation
RR = SEG / "sj_V2_imbalance" / "figures" / "recall_report"
B = "vitb14_reg_dpt_dual_sz1036_10cls_"
THRESH = 0.02
# (열쇠, 표의 이름, run 이름, run 의 그림 폴더가 있는 실험, 정식 조건인가)
RUNS = [
    ("J", "기준선 J — 얼린 백본 · 가중 CE (정식 조건)", B + "v9-J-s42-J", "v9_staged", True),
    ("soma", "SoMA · 가중 CE (정식 조건)", B + "sjV1-J-soma-s42", "sj_V1_soma", True),
    ("ctl42_1gpu", "(참고 · 동시 방식) 대조군 seed 42", B + "sjV2-J-1gpu-frozen-w10-s42", "sj_V2_imbalance", False),
    ("ctl43_1gpu", "(참고 · 동시 방식) 대조군 seed 43", B + "sjV2-J-1gpu-frozen-w10-s43", "sj_V2_imbalance", False),
    ("soma_1gpu", "(참고 · 동시 방식) SoMA · 가중 CE", B + "sjV2-J-1gpu-soma-w10-s42", "sj_V2_imbalance", False),
]
AB = ["Pow", "Prt", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
DEF = list(range(2, 10))
DATA = (("hbnu", "HBNU 43 장"), ("legacy", "기존 GT 22 장"))


def fold_dir(exp, run):
    return SEG / exp / "figures" / run / "v6" / "cv" / "f0"


def load(exp, run, data, res="native"):
    d = fold_dir(exp, run) / f"val-f0-{data}_{res}_last"
    if not (d / "metrics.json").exists():
        return None, None
    return json.loads((d / "metrics.json").read_text()), np.load(d / "confusion_counts.npy")


def jload(p):
    return json.loads(p.read_text()) if p.exists() else None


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


def f(v, nd=3, sign=False):
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def bold_if(d):
    """문턱을 넘는 차이는 굵게."""
    if d is None:
        return "—"
    s = f"{d:+.3f}"
    return f"**{s}**" if abs(d) >= THRESH else s


def tau_curve(rr, data, xk, yk):
    pts = sorted((t["mean"][xk], t["mean"][yk]) for t in rr["data"][data]["taus"].values())
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def at(rr, data, xk, yk, x):
    xs, ys = tau_curve(rr, data, xk, yk)
    if not (xs.min() <= x <= xs.max()):
        return None
    return float(np.interp(x, xs, ys))


def main():
    have = {}
    for key, name, run, exp, formal in RUNS:
        m, c = load(exp, run, "hbnu")
        if m is not None:
            have[key] = (name, run, exp, formal)
    if "J" not in have:
        raise SystemExit("FATAL: 기준선 J 의 채점 결과가 없다")
    done = "soma" in have
    keys = [k for k, *_ in RUNS if k in have]
    out = {"threshold": THRESH, "formal_soma_done": done, "runs": {k: have[k][1] for k in keys}}
    L = ["# 정식 조건의 SoMA + 가중 CE — 기준선 J 와 견준 것 (2026-12-19)", "",
         "두 실행은 같은 조건이다: GPU 4대 × 4 장 · 10,000 step · fold 0 · seed 42 · 사람 GT 만 학습 (기존 GT 103 + HBNU 156 장) · 가중 CE (가중치 상한 10). "
         "다른 것은 백본 하나 — J 는 얼리고, SoMA 는 block 3 – 11 의 attention · MLP 층을 rank 16 으로 학습한다 (AWD 없음 · fp32).",
         "채점은 본 적 없는 레이어 (fold 0 의 HBNU 43 장 · 기존 GT 22 장), 주 지표는 원본 해상도의 결함 mIoU. "
         f"**seed 하나씩의 비교다** — 차이는 문턱 ±{THRESH} 를 넘어야 읽는다 (넘는 값은 굵게). "
         "참고로 동시 방식의 대조군 둘은 seed 만 바꿔 HBNU 0.027 · 기존 GT 0.010 이 달랐다.", ""]
    if not done:
        L += ["**정식 조건의 SoMA 실행이 아직 채점되지 않았다 — 아래는 기준선과 참고 줄뿐이다.**", ""]

    # ① 결함 mIoU
    L += ["## ① 결함 mIoU", "", "| 실행 | HBNU 43 — 원본 해상도 | 1036² | 기존 GT 22 — 원본 해상도 | 1036² |", "|---|---|---|---|---|"]
    out["defect_miou"] = {}
    for k in keys:
        name, run, exp, formal = have[k]
        vals = []
        for data, _ in DATA:
            for res in ("native", "resized"):
                m, _ = load(exp, run, data, res)
                vals.append(None if m is None else m["overall"]["defect_miou"])
        out["defect_miou"][k] = vals
        L.append(f"| {name} | " + " | ".join(f(v) for v in vals) + " |")
    if done:
        d = [a - b for a, b in zip(out["defect_miou"]["soma"], out["defect_miou"]["J"])]
        out["defect_miou"]["soma_minus_J"] = d
        L.append("| **SoMA − J (정식 조건끼리)** | " + " | ".join(bold_if(x) for x in d) + " |")
        if "soma_1gpu" in have and "ctl42_1gpu" in have:
            d1 = [a - b for a, b in zip(out["defect_miou"]["soma_1gpu"], out["defect_miou"]["ctl42_1gpu"])]
            L.append("| (참고) 동시 방식의 SoMA − 대조군 seed 42 | " + " | ".join(f(x, sign=True) for x in d1) + " |")
    L += ["", "참고 줄 (동시 방식) 은 실행 하나가 GPU 한 대 × 4 장이라 덜 학습된 값이다 — 정식 조건의 두 줄과 바로 견주지 않는다.", ""]

    # ② 클래스마다
    out["per_class"] = {}
    for data, dname in DATA:
        L += [f"## ② 클래스마다의 IoU — {dname} (원본 해상도)", "", "| 실행 | " + " | ".join(AB[2:]) + " |", "|---|" + "---|" * 8]
        out["per_class"][data] = {}
        sup = None
        for k in keys:
            name, run, exp, formal = have[k]
            if not formal:
                continue
            m, c = load(exp, run, data)
            iou = m["overall"]["iou"]
            sup = c.sum(1)
            out["per_class"][data][k] = {AB[i]: iou[i] for i in DEF}
            L.append(f"| {name} | " + " | ".join(f(iou[i]) for i in DEF) + " |")
        if done:
            a, b = out["per_class"][data]["soma"], out["per_class"][data]["J"]
            L.append("| **SoMA − J** | " + " | ".join(
                "—" if (a[x] is None or b[x] is None) else bold_if(a[x] - b[x]) for x in AB[2:]) + " |")
        L.append("| 정답 화소 | " + " | ".join(f"{int(sup[i]):,}" for i in DEF) + " |")
        L.append("")

    # ③ IS ↔ PS
    out["is_ps"] = {}
    for data, dname in DATA:
        L += [f"## ③ IS ↔ PS — {dname}", "",
              "| 실행 | 결함 mIoU | IS IoU | PS IoU | PS 를 IS 라 함 | IS 를 PS 라 함 | IS ∪ PS 의 IoU | IS · PS 를 합쳐 센 결함 mIoU | IS · PS 를 둘 다 뺀 결함 mIoU |",
              "|---|---|---|---|---|---|---|---|---|"]
        out["is_ps"][data] = {}
        for k in keys:
            name, run, exp, formal = have[k]
            m, c = load(exp, run, data)
            o = m["overall"]
            row, rowi = c[3].astype(float), c[2].astype(float)
            mm, u = merged_miou(c)
            r = dict(defect_miou=o["defect_miou"], is_iou=o["iou"][2], ps_iou=o["iou"][3], ps_as_is=row[2] / max(row.sum(), 1),
                     is_as_ps=rowi[3] / max(rowi.sum(), 1), union_iou=u, merged_miou=mm, miou_no_isps=plain_miou(c, drop=("IS", "PS")))
            out["is_ps"][data][k] = r
            L.append(f"| {name} | {f(r['defect_miou'])} | {f(r['is_iou'])} | {f(r['ps_iou'])} | {r['ps_as_is']:.2f} | {r['is_as_ps']:.2f} | "
                     f"{f(r['union_iou'])} | {f(r['merged_miou'])} | {f(r['miou_no_isps'])} |")
        if done:
            a, b = out["is_ps"][data]["soma"], out["is_ps"][data]["J"]
            L.append(f"| **SoMA − J** | {bold_if(a['defect_miou'] - b['defect_miou'])} | {bold_if(a['is_iou'] - b['is_iou'])} | {bold_if(a['ps_iou'] - b['ps_iou'])} | "
                     f"{a['ps_as_is'] - b['ps_as_is']:+.2f} | {a['is_as_ps'] - b['is_as_ps']:+.2f} | {bold_if(a['union_iou'] - b['union_iou'])} | "
                     f"{bold_if(a['merged_miou'] - b['merged_miou'])} | {bold_if(a['miou_no_isps'] - b['miou_no_isps'])} |")
        L += ["", "합쳐 센 값 = IS 와 PS 를 한 클래스로 보고 (서로 바뀐 것을 틀린 것으로 세지 않는다) 나머지 여섯 결함과 평균한 것. "
              "정답이 1,000 화소에 못 미치는 클래스 (HBNU 의 DB 39 화소) 는 뺐다 — 그래서 '결함 mIoU' (여덟 클래스) 와 분모가 다르다.", ""]

    # ④ 소스 · 공정마다
    out["by_group"] = {}
    for data, dname in DATA:
        per, groups = {}, None
        for k in keys:
            name, run, exp, formal = have[k]
            m, _ = load(exp, run, data)
            per[k] = {g: (v["defect_miou"], int(sum(v["support_px"][2:]))) for g, v in m["by_group"].items()}
            groups = list(m["by_group"].keys())
        out["by_group"][data] = {k: {g: per[k][g][0] for g in groups} for k in keys}
        fk = [k for k in keys if have[k][3]]
        if data == "legacy":
            L += ["## ④ 기존 GT — 소스 (장비) 마다의 결함 mIoU", "", "| 소스 | 결함 화소 | 기준선 J | SoMA | SoMA − J |" if done else "| 소스 | 결함 화소 | 기준선 J |",
                  "|---|---|---|---|---|" if done else "|---|---|---|"]
            for g in groups:
                a = per["J"][g][0]
                if done:
                    b = per["soma"][g][0]
                    L.append(f"| {g} | {per['J'][g][1]:,} | {f(a)} | {f(b)} | {bold_if(None if (a is None or b is None) else b - a)} |")
                else:
                    L.append(f"| {g} | {per['J'][g][1]:,} | {f(a)} |")
            if done:
                up = sum(1 for g in groups if per["soma"][g][0] is not None and per["J"][g][0] is not None and per["soma"][g][0] > per["J"][g][0])
                L += ["", f"여덟 소스 가운데 SoMA 가 높은 소스 {up} 개. 소스마다의 값은 그 소스의 레이어에 정답이 있는 결함 클래스만의 평균이다 (v6 의 채점 그대로).", ""]
                out["legacy_sources_up"] = up
            else:
                L.append("")
        else:
            L += ["## ④ HBNU — 공정마다의 결함 mIoU", ""]
            if done:
                hi = lo = same = 0
                diffs = []
                for g in groups:
                    a, b = per["J"][g][0], per["soma"][g][0]
                    if a is None or b is None:
                        continue
                    diffs.append(b - a)
                    if b > a + 1e-9:
                        hi += 1
                    elif b < a - 1e-9:
                        lo += 1
                    else:
                        same += 1
                va = [per["J"][g][0] for g in groups if per["J"][g][0] is not None]
                vb = [per["soma"][g][0] for g in groups if per["soma"][g][0] is not None]
                out["hbnu_process"] = dict(n=len(groups), soma_higher=hi, soma_lower=lo, same=same, mean_J=float(np.mean(va)), mean_soma=float(np.mean(vb)),
                                           median_diff=float(np.median(diffs)))
                L += [f"검증 몫의 공정 {len(groups)} 개 가운데 SoMA 가 J 보다 높은 공정 {hi} 개 · 낮은 공정 {lo} 개 · 같은 공정 {same} 개. "
                      f"공정 평균 J {np.mean(va):.3f} · SoMA {np.mean(vb):.3f}, 공정마다의 차이의 중앙값 {np.median(diffs):+.3f}.", "",
                      "| 공정 | 결함 화소 | 기준선 J | SoMA | SoMA − J |", "|---|---|---|---|---|"]
                for g in sorted(groups, key=lambda g: -((per["soma"][g][0] or 0) - (per["J"][g][0] or 0))):
                    a, b = per["J"][g][0], per["soma"][g][0]
                    L.append(f"| {g} | {per['J'][g][1]:,} | {f(a)} | {f(b)} | {f(None if (a is None or b is None) else b - a, sign=True)} |")
                L.append("")
            else:
                L += [f"검증 몫의 공정 {len(groups)} 개.", ""]

    # ⑤ 재현율 쪽
    rr = {k: jload(RR / f"{have[k][1]}__f0" / "recall_report.json") for k in keys}
    out["recall"] = {}
    cols = [("precision", "정밀도"), ("recall", "재현율"), ("f2", "F2"), ("obj_recall", "객체 재현율"),
            ("false_alarm_obj20_per_layer", "헛짚은 객체 / 장"), ("layer_false_alarm", "없는 결함을 있다고 한 레이어의 몫")]
    for data, dname in DATA:
        L += [f"## ⑤ 재현율 쪽 — {dname} (τ = 0, 결함 여덟 클래스의 평균)", "", "| 실행 | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
        out["recall"][data] = {}
        for k in keys:
            if rr[k] is None:
                L.append(f"| {have[k][0]} | " + " | ".join("—" for _ in cols) + " |")
                continue
            mean = rr[k]["data"][data]["taus"]["0"]["mean"]
            out["recall"][data][k] = {c: mean[c] for c, _ in cols}
            L.append(f"| {have[k][0]} | " + " | ".join(f(mean[c], 1 if c.startswith("false_alarm") else 3) for c, _ in cols) + " |")
        if done and rr.get("soma") and rr.get("J"):
            a, b = out["recall"][data]["soma"], out["recall"][data]["J"]
            L.append("| **SoMA − J** | " + " | ".join(f(a[c] - b[c], 1 if c.startswith("false_alarm") else 3, sign=True) for c, _ in cols) + " |")
            # 같은 재현율 · 같은 헛짚음 수에서
            p_at = at(rr["soma"], data, "recall", "precision", b["recall"])
            o_at = at(rr["soma"], data, "false_alarm_obj20_per_layer", "obj_recall", b["false_alarm_obj20_per_layer"])
            f2s = {k: max(t["mean"]["f2"] for t in rr[k]["data"][data]["taus"].values()) for k in ("J", "soma")}
            out["recall"][data]["matched"] = dict(J_recall=b["recall"], J_precision=b["precision"], soma_precision_at_J_recall=p_at,
                                                  J_obj_recall=b["obj_recall"], soma_obj_recall_at_J_false_alarms=o_at, best_f2=f2s)
            L += ["", f"곡선으로 (τ 를 옮겨 같은 자리에서): J 의 재현율 {b['recall']:.3f} 에서 정밀도 — J {b['precision']:.3f} · SoMA {f(p_at)}. "
                  f"J 의 헛짚은 객체 수 {b['false_alarm_obj20_per_layer']:.1f} / 장 에서 객체 재현율 — J {b['obj_recall']:.3f} · SoMA {f(o_at)}. "
                  f"τ 를 옮겨 얻는 가장 좋은 F2 — J {f2s['J']:.3f} · SoMA {f2s['soma']:.3f}.", ""]
        else:
            L.append("")
    if done and rr.get("soma") is None:
        L += ["(정식 조건의 SoMA 의 재현율 보고서가 아직 없다 — `sj_V2_imbalance.inference.recall_report` 를 돌린 뒤 이 스크립트를 다시 돌린다.)", ""]

    # ⑥ 칠한 양
    L += ["## ⑥ 칠한 양 — 결함이라 한 화소 (원본 해상도, 라벨 있는 화소 안에서)", "", "| 실행 | HBNU 43 | 정답 대비 | 기존 GT 22 | 정답 대비 |", "|---|---|---|---|---|"]
    out["painted"] = {}
    for k in keys:
        name, run, exp, formal = have[k]
        vals = []
        for data, _ in DATA:
            _, c = load(exp, run, data)
            pred, gt = int(c[:, 2:].sum()), int(c[2:, :].sum())
            vals += [pred, pred / max(gt, 1)]
        out["painted"][k] = vals
        L.append(f"| {name} | {vals[0] / 1e6:.2f} M | {vals[1]:.2f} 배 | {vals[2] / 1e6:.2f} M | {vals[3]:.2f} 배 |")
    L.append("")

    # ⑦ 학습
    L += ["## ⑦ 학습", "", "| 실행 | 학습 시간 | step / s | 학습 중 검증 (1036² · 두 검증 몫을 합친 값 · EMA) 의 마지막 결함 mIoU | 백본이 움직인 정도 ‖ΔW‖/‖W‖ 평균 · 최대 |", "|---|---|---|---|---|"]
    out["train"] = {}
    for k in keys:
        name, run, exp, formal = have[k]
        res = jload(fold_dir(exp, run) / "result.json")
        if res is None:
            continue
        drift = "—"
        sc = fold_dir(exp, run) / "soma_curve.csv"
        if sc.exists():
            rows = list(csv.DictReader(sc.open()))
            if rows:
                last = rows[-1]
                drift = f"{float(last['drift_mean_ema']):.4f} · {float(last['drift_max_ema']):.4f} (EMA 사본)"
        fv = res.get("final_val_ema") or {}
        v = fv.get("defect_miou", res.get("best_defect_miou_ema"))
        out["train"][k] = dict(wall_minutes=res["wall_minutes"], it_per_s=res["train_it_per_s"], final_val_ema=v)
        L.append(f"| {name} | {res['wall_minutes'] / 60:.1f} 시간 | {res['train_it_per_s']:.2f} | {f(v)} | {drift} |")
    L += ["", "학습 중의 검증 값은 1036² 로 줄인 사진에서 두 데이터의 검증 레이어를 합쳐 센 것이라 위의 원본 해상도 · 데이터별 값과 다르다 "
          "(밤사이의 실행에서 이 값은 원본 해상도의 결과를 미리 알려 주지 못했다).", ""]

    (HERE / "formal_vs_J.md").write_text("\n".join(L), encoding="utf-8")
    (HERE / "formal_vs_J.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
