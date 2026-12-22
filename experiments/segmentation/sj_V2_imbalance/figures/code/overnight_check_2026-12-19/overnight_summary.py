"""밤사이 실행 (2026-12-19, GPU 한 대 × 4 장 × 10,000 step) 의 결과를 한 표로 모은다 — 학습도 추론도 하지 않는다 (채점 파일만 읽는다).

  cd /home/taehoon && DefSeg_AM/venv/bin/python -B DefSeg_AM/experiments/segmentation/sj_V2_imbalance/figures/code/overnight_check_2026-12-19/overnight_summary.py

읽는 것: sj_discussion_page/launch_plan.json (실행의 목록 · 역할), run 마다 val-f0-{hbnu,legacy}_native_last/metrics.json · result.json · curve.csv,
figures/recall_report/<run>__f0/recall_report.json.  쓰는 것: 이 폴더의 summary.md · summary.json.

내는 것: ① 결함 mIoU 와 클래스별 IoU (대조군과의 차이)  ② τ = 0 의 재현율 쪽  ③ 같은 재현율 · 같은 헛짚음 수에서 견준 값 (τ 곡선을 보간)
④ seed 의 흔들림 (대조군 seed 42 ↔ 43)  ⑤ 2 × 2 의 주효과 · 상호작용  ⑥ 실행 정보.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1]                              # sj_V2_imbalance/figures
SEG = FIG.parents[1]                               # experiments/segmentation
PLAN = SEG / "sj_discussion_page" / "launch_plan.json"
PREFIX = "vitb14_reg_dpt_dual_sz1036_10cls_sjV2-"
DEFECTS = ["IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
DATA = {"hbnu": "HBNU 43", "legacy": "기존 GT 22"}


def load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def run_name(r):
    return f"{PREFIX}{r['variant']}-s{r['seed']}"


def read_run(r):
    d = FIG / run_name(r) / "v6" / "cv" / "f0"
    out = {"plan": r, "result": load(d / "result.json"), "rr": load(FIG / "recall_report" / f"{run_name(r)}__f0" / "recall_report.json"), "m": {}}
    for k in DATA:
        m = load(d / f"val-f0-{k}_native_last" / "metrics.json")
        out["m"][k] = None if m is None else m["overall"]
    try:
        with open(d / "curve.csv", newline="", encoding="utf-8") as fh:
            out["curve"] = [(int(float(x["step"])), float(x["ema_defect_miou"]), float(x["raw_defect_miou"])) for x in csv.DictReader(fh) if (x.get("ema_defect_miou") or "").strip()]
    except Exception:
        out["curve"] = []
    out["done"] = bool(out["result"] and out["rr"] and all(out["m"].values()))
    return out


def tau_curve(rr, data, xk, yk):
    pts = sorted((t["mean"][xk], t["mean"][yk]) for t in rr["data"][data]["taus"].values())
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def at(rr, data, xk, yk, x):
    """τ 곡선을 보간해 xk = x 인 자리의 yk. 곡선의 범위 밖이면 None."""
    xs, ys = tau_curve(rr, data, xk, yk)
    if not (xs.min() <= x <= xs.max()):
        return None
    return float(np.interp(x, xs, ys))


def f(v, nd=3, sign=False):
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def main():
    plan = load(PLAN)
    if not plan:
        sys.exit(f"launch_plan.json 이 없다: {PLAN}")
    runs = [read_run(r) for r in plan["runs"]]
    done = [x for x in runs if x["done"]]
    by_role = {x["plan"]["role"]: x for x in runs}
    ctrl = by_role.get("control")
    L = [f"# 밤사이 실행의 요약 ({plan.get('started', '')} 에 띄운 것)", "",
         f"끝난 실행 {len(done)} / {len(runs)}. {plan.get('protocol', '')}", "",
         "**동시 방식의 값이라 기준선 J (0.218 · 0.471) 와 바로 견줄 수 없다 — 같은 조건의 대조군과 견준다.** 원본 해상도, 본 적 없는 레이어, fold 0.", ""]
    J = {"plan": plan, "runs": {}}
    if not (ctrl and ctrl["done"]):
        L.append("대조군이 아직 끝나지 않았다 — 차이는 낼 수 없다.")
    for data, dname in DATA.items():
        L += [f"## {dname}", "", "### ① 결함 mIoU 와 클래스별 IoU", "",
              "| 실행 | 결함 mIoU | Δ 대조군 | " + " | ".join(DEFECTS) + " |", "|---|---|---|" + "---|" * len(DEFECTS)]
        cm = ctrl["m"][data] if ctrl and ctrl["done"] else None
        for x in done:
            m = x["m"][data]
            cells = []
            for i, c in enumerate(DEFECTS):
                v = m["iou"][2 + i]
                ok = (2 + i) in m["defect_classes"] and v is not None and v == v
                if not ok:
                    cells.append("—")
                elif cm is None or x is ctrl:
                    cells.append(f"{v:.3f}")
                else:
                    cells.append(f"{v:.3f} ({v - cm['iou'][2 + i]:+.3f})")
            d = "" if (cm is None or x is ctrl) else f(m["defect_miou"] - cm["defect_miou"], sign=True)
            L.append(f"| {x['plan']['label']} | {m['defect_miou']:.3f} | {d} | " + " | ".join(cells) + " |")
            J["runs"].setdefault(run_name(x["plan"]), {"role": x["plan"]["role"]})[data] = {"defect_miou": m["defect_miou"], "iou": {c: m["iou"][2 + i] for i, c in enumerate(DEFECTS)}}
        L += ["", "### ② 재현율 쪽 (τ = 0)", "",
              "| 실행 | 정밀도 | 재현율 | F2 | 정밀도 ±3px | 재현율 ±3px | 객체 재현율 | 객체 (아무 결함) | 헛짚은 객체 / 장 | 틀린 화소: 경계 · 혼동 · 헛짚음 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for x in done:
            t = x["rr"]["data"][data]["taus"]["0"]["mean"]
            L.append(f"| {x['plan']['label']} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f2']:.3f} | {t['precision_tol']:.3f} | {t['recall_tol']:.3f} | {t['obj_recall']:.3f} | "
                     f"{t['obj_recall_any']:.3f} | {t['false_alarm_obj20_per_layer']:.1f} | {t['fp_share_boundary']:.2f} · {t['fp_share_confusion']:.2f} · {t['fp_share_alarm']:.2f} |")
            J["runs"][run_name(x["plan"])][data].update({k: t[k] for k in ("precision", "recall", "f2", "precision_tol", "recall_tol", "obj_recall", "obj_recall_any", "false_alarm_obj20_per_layer")})
        L += ["", "### ②′ 칠한 양 (τ = 0 — 예측한 결함 화소 ÷ 정답의 결함 화소. 1 보다 크면 정답보다 넓게 칠한 것, 정답이 1,000 화소 미만인 클래스는 —)", "",
              "| 실행 | 칠한 결함 화소 | ÷ 정답 | " + " | ".join(DEFECTS) + " |", "|---|---|---|" + "---|" * len(DEFECTS)]
        for x in done:
            pc = x["rr"]["data"][data]["taus"]["0"]["per_class"]
            tp, tg = sum(pc[c]["pred_px"] for c in DEFECTS), sum(pc[c]["gt_px"] for c in DEFECTS)
            L.append(f"| {x['plan']['label']} | {tp / 1e6:.2f} M | {tp / max(tg, 1):.2f} | "
                     + " | ".join("—" if pc[c]["gt_px"] < 1000 else f"{pc[c]['pred_px'] / pc[c]['gt_px']:.2f}" for c in DEFECTS) + " |")
            J["runs"][run_name(x["plan"])][data].update({"pred_defect_px": tp, "gt_defect_px": tg,
                                                         "pred_over_gt": {c: (pc[c]["pred_px"] / pc[c]["gt_px"] if pc[c]["gt_px"] else None) for c in DEFECTS}})
        if done:
            pc = done[0]["rr"]["data"][data]["taus"]["0"]["per_class"]
            L += ["", "정답의 결함 화소: " + " · ".join(f"{c} {pc[c]['gt_px']:,}" for c in DEFECTS) + "."]
        if ctrl and ctrl["done"]:
            c0 = ctrl["rr"]["data"][data]["taus"]["0"]["mean"]
            r0, fa0 = c0["recall"], c0["false_alarm_obj20_per_layer"]
            L += ["", f"### ③ 같은 자리에서 견준 값 (τ 곡선을 보간 — 대조군의 τ = 0: 재현율 {r0:.3f} · 헛짚은 객체 {fa0:.1f} / 장)", "",
                  "| 실행 | 같은 재현율에서의 정밀도 | 같은 재현율에서의 결함 mIoU | 같은 헛짚음 수에서의 객체 재현율 | 〃 객체 (아무 결함) | τ 를 훑은 것 가운데 가장 높은 결함 mIoU | 가장 높은 F2 |", "|---|---|---|---|---|---|---|"]
            for x in done:
                rr = x["rr"]
                taus = rr["data"][data]["taus"].values()
                row = [at(rr, data, "recall", "precision", r0), at(rr, data, "recall", "defect_miou", r0), at(rr, data, "false_alarm_obj20_per_layer", "obj_recall", fa0),
                       at(rr, data, "false_alarm_obj20_per_layer", "obj_recall_any", fa0), max(t["mean"]["defect_miou"] for t in taus), max(t["mean"]["f2"] for t in taus)]
                L.append(f"| {x['plan']['label']} | " + " | ".join(f(v) for v in row) + " |")
                J["runs"][run_name(x["plan"])][data].update(dict(zip(("p_at_ctrl_recall", "miou_at_ctrl_recall", "objrecall_at_ctrl_fa", "objany_at_ctrl_fa", "best_miou_over_tau", "best_f2_over_tau"), row)))
        s43 = by_role.get("control_s43")
        if ctrl and ctrl["done"] and s43 and s43["done"]:
            a, b = ctrl["m"][data], s43["m"][data]
            ta, tb = ctrl["rr"]["data"][data]["taus"]["0"]["mean"], s43["rr"]["data"][data]["taus"]["0"]["mean"]
            cls = ", ".join(f"{c} {b['iou'][2 + i] - a['iou'][2 + i]:+.3f}" for i, c in enumerate(DEFECTS) if (2 + i) in a["defect_classes"])
            L += ["", "### ④ seed 의 흔들림 (대조군 seed 43 − seed 42)", "",
                  f"결함 mIoU {b['defect_miou'] - a['defect_miou']:+.3f} · 정밀도 {tb['precision'] - ta['precision']:+.3f} · 재현율 {tb['recall'] - ta['recall']:+.3f} · F2 {tb['f2'] - ta['f2']:+.3f} · "
                  f"객체 재현율 {tb['obj_recall'] - ta['obj_recall']:+.3f} · 객체 (아무 결함) {tb['obj_recall_any'] - ta['obj_recall_any']:+.3f} · 헛짚은 객체 {tb['false_alarm_obj20_per_layer'] - ta['false_alarm_obj20_per_layer']:+.1f}.",
                  f"클래스별 IoU: {cls}."]
        l42, l43 = by_role.get("loss"), by_role.get("loss_s43")
        if all(x and x["done"] for x in (ctrl, s43, l42, l43)):
            keys = ("precision", "recall", "f2", "obj_recall", "obj_recall_any", "false_alarm_obj20_per_layer")
            tm = lambda x: x["rr"]["data"][data]["taus"]["0"]["mean"]
            d42, d43 = l42["m"][data]["defect_miou"] - ctrl["m"][data]["defect_miou"], l43["m"][data]["defect_miou"] - s43["m"][data]["defect_miou"]
            mc, ml = (ctrl["m"][data]["defect_miou"] + s43["m"][data]["defect_miou"]) / 2, (l42["m"][data]["defect_miou"] + l43["m"][data]["defect_miou"]) / 2
            L += ["", "### ④′ CE + Tversky 의 몫을 두 seed 에서 (얼린 백본: CE + Tversky − 가중 CE)", "",
                  "| | 대조군 (가중 CE) | CE + Tversky | 차이 |", "|---|---|---|---|",
                  f"| seed 42 — 결함 mIoU | {ctrl['m'][data]['defect_miou']:.3f} | {l42['m'][data]['defect_miou']:.3f} | {d42:+.3f} |",
                  f"| seed 43 — 결함 mIoU | {s43['m'][data]['defect_miou']:.3f} | {l43['m'][data]['defect_miou']:.3f} | {d43:+.3f} |",
                  f"| 두 seed 의 평균 | {mc:.3f} | {ml:.3f} | {ml - mc:+.3f} |"]
            for k in keys:
                a2, b2, c2, e2 = tm(ctrl)[k], tm(l42)[k], tm(s43)[k], tm(l43)[k]
                nd = 1 if k.startswith("false") else 3
                L.append(f"| {k} (seed 42 · 43 의 평균) | {(a2 + c2) / 2:.{nd}f} | {(b2 + e2) / 2:.{nd}f} | {(b2 + e2) / 2 - (a2 + c2) / 2:+.{nd}f}  (seed 42 {b2 - a2:+.{nd}f} · seed 43 {e2 - c2:+.{nd}f}) |")
            J.setdefault("loss_two_seeds", {})[data] = {"d42": d42, "d43": d43, "mean_control": mc, "mean_loss": ml}
        fz, lo, so, sl = (by_role.get(k) for k in ("control", "loss", "soma", "soma+loss"))
        if all(x and x["done"] for x in (fz, lo, so, sl)):
            v = lambda x: x["m"][data]["defect_miou"]
            loss_main = ((v(lo) - v(fz)) + (v(sl) - v(so))) / 2
            soma_main = ((v(so) - v(fz)) + (v(sl) - v(lo))) / 2
            inter = (v(sl) - v(so)) - (v(lo) - v(fz))
            L += ["", "### ⑤ 2 × 2 (결함 mIoU)", "", "| | 가중 CE | CE + Tversky | 손실의 몫 |", "|---|---|---|---|",
                  f"| 얼린 백본 | {v(fz):.3f} | {v(lo):.3f} | {v(lo) - v(fz):+.3f} |", f"| SoMA | {v(so):.3f} | {v(sl):.3f} | {v(sl) - v(so):+.3f} |",
                  f"| SoMA 의 몫 | {v(so) - v(fz):+.3f} | {v(sl) - v(lo):+.3f} | |", "",
                  f"주효과 — 손실 {loss_main:+.3f} · SoMA {soma_main:+.3f}. 상호작용 (SoMA 위에서의 손실의 몫 − 얼린 백본 위에서의 몫) {inter:+.3f}."]
            J.setdefault("factorial", {})[data] = {"loss_main": loss_main, "soma_main": soma_main, "interaction": inter}
        L.append("")
    L += ["## ⑥ 실행 정보", "", "| 실행 | run | step | 시간 (분) | 학습 중 검증 (EMA): 마지막 · 가장 높은 값 (step) | 백본이 움직인 정도 ‖ΔW‖/‖W‖ 평균 · 최대 |", "|---|---|---|---|---|---|"]
    for x in runs:
        res = x["result"] or {}
        cv = x["curve"]
        last = f"{cv[-1][1]:.3f}" if cv else "—"
        best = max(cv, key=lambda t: t[1]) if cv else None
        dr = res.get("soma_drift_final") or {}
        L.append(f"| {x['plan']['label']} | `{run_name(x['plan'])}` | {res.get('steps', '실행 중' if cv else '대기')} | {f(res.get('wall_minutes'), 0)} | {last} · "
                 + (f"{best[1]:.3f} ({best[0]})" if best else "—") + f" | {f(dr.get('mean'), 4)} · {f(dr.get('max'), 4)} |")
    (HERE / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "summary.json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
