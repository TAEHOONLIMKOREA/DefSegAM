"""sj_V3 — 기준선 J 의 점수가 **무엇에 막혀 있는가** 를 혼동 행렬에서 센다 (2026-12-20, CPU · 몇 초 — 학습도 추론도 없다).

`gap_check_2026-12-19/gap_check.json` 에 적어 둔 레이어마다의 혼동 행렬 (기준선 J · fold 0 · 원본 해상도) 만 읽는다.

1. **오류의 예산** — 한 가지 오류만 없앴을 때의 결함 mIoU (그 오류가 막고 있는 폭의 위쪽 한계):
       이름   결함을 결함이라 했는데 종류가 틀린 화소를 맞은 것으로 (결함 ↔ 결함)
       놓침   결함을 정상 (Powder · Printed) 이라 한 화소를 맞은 것으로
       경보   정상을 결함이라 한 화소를 정상으로
2. **잣대의 흔들림** — 레이어 한 장을 뺐을 때 결함 mIoU 가 움직이는 폭, 공정 단위로 다시 뽑은 (bootstrap) 구간, 클래스마다의 "레이어별 IoU" 의 중앙값.
3. **클래스 × 공정** — 학습 (fold 0) 에서 그 클래스가 몇 공정 · 몇 레이어에 있는가와, 학습한 레이어 · 본 적 없는 레이어의 IoU.

  cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/error_budget.py
내는 것 (이 폴더): error_budget.json · error_budget.md
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GAP = HERE.parent / "gap_check_2026-12-19" / "gap_check.json"
ABBR = ["Powder", "Printed", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
DEF = list(range(2, 10))
NORM = [0, 1]
MIN_PX = 200


def iou(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1) - tp
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan)


def miou8(cm, classes=None):
    """결함 mIoU — GT 화소가 있는 결함 클래스의 평균 (v6 의 채점과 같은 규칙)."""
    v = iou(cm)
    cls = [c for c in DEF if cm[c].sum() > 0] if classes is None else classes
    return float(np.nanmean([v[c] for c in cls])) if cls else float("nan")


def merged(cm):
    """IS + PS 를 한 클래스로 (GT 가 200 화소에 못 미치는 클래스는 뺀다)."""
    m = cm.copy()
    m[2] += m[3]; m[:, 2] += m[:, 3]
    keep = [c for c in range(10) if c != 3]
    m = m[np.ix_(keep, keep)]
    v = iou(m)
    cls = [i for i, c in enumerate(keep) if c >= 2 and m[i].sum() >= MIN_PX]
    return float(np.nanmean([v[i] for i in cls]))


def any_iou(cm):
    tp = cm[np.ix_(DEF, DEF)].sum(); fn = cm[np.ix_(DEF, NORM)].sum(); fp = cm[np.ix_(NORM, DEF)].sum()
    return float(tp / max(1, tp + fn + fp))


def fix(cm, naming=False, miss=False, alarm=False):
    m = cm.astype(np.int64).copy()
    if naming:                       # 결함 ↔ 결함: GT 의 종류로
        for g in DEF:
            for p in DEF:
                if p != g:
                    m[g, g] += m[g, p]; m[g, p] = 0
    if miss:                         # 결함 → 정상: 맞은 것으로
        for g in DEF:
            for p in NORM:
                m[g, g] += m[g, p]; m[g, p] = 0
    if alarm:                        # 정상 → 결함: 그 정상 클래스로
        for g in NORM:
            for p in DEF:
                m[g, g] += m[g, p]; m[g, p] = 0
    return m


def main():
    d = json.loads(GAP.read_text())
    out = {"source": str(GAP.name), "run": d["run"], "data": {}}
    md = ["# 기준선 J 의 점수는 무엇에 막혀 있는가 — 혼동 행렬에서 센 것 (2026-12-20)", "",
          "기준선 J (fold 0 · seed 42) 의 레이어별 혼동 행렬 (원본 해상도) 만 읽었다 — 학습도 추론도 없다. 스크립트 `error_budget.py`.", ""]
    for data, title in (("hbnu", "HBNU"), ("legacy", "기존 GT")):
        L = d["data"][data]["layers"]
        val = {k: np.array(v["cm"], dtype=np.int64) for k, v in L.items() if v["split"] == "val"}
        fit = {k: np.array(v["cm"], dtype=np.int64) for k, v in L.items() if v["split"] == "fit"}
        grp = {k: v["group"] for k, v in L.items()}
        cm = sum(val.values()); cmf = sum(fit.values())
        classes = [c for c in DEF if cm[c].sum() > 0]
        rec = {"n_val": len(val), "n_fit": len(fit), "miou8": miou8(cm), "merged": merged(cm), "any_iou": any_iou(cm), "fit_miou8": miou8(cmf)}

        # ── 1. 오류의 예산 ──
        defect_gt = cm[DEF].sum()
        rec["error_px_share"] = {
            "naming": float(sum(cm[g, p] for g in DEF for p in DEF if p != g) / defect_gt),
            "miss": float(cm[np.ix_(DEF, NORM)].sum() / defect_gt),
            "correct": float(sum(cm[g, g] for g in DEF) / defect_gt),
            "alarm_vs_defect_gt": float(cm[np.ix_(NORM, DEF)].sum() / defect_gt),
        }
        budget = {}
        for name, kw in (("지금", {}), ("이름", {"naming": True}), ("놓침", {"miss": True}), ("경보", {"alarm": True}),
                         ("이름 + 경보", {"naming": True, "alarm": True}), ("놓침 + 경보", {"miss": True, "alarm": True}),
                         ("이름 + 놓침", {"naming": True, "miss": True})):
            m = fix(cm, **kw)
            v = iou(m)
            budget[name] = {"miou8": miou8(m, classes), "per_class": {ABBR[c]: float(v[c]) for c in classes}}
        rec["budget"] = budget

        # ── 2. 잣대의 흔들림 ──
        keys = sorted(val)
        loo = {k: miou8(cm - val[k], classes) - rec["miou8"] for k in keys}
        worst = sorted(loo.items(), key=lambda kv: -abs(kv[1]))[:5]
        rec["leave_one_layer_out"] = {"max_abs": float(max(abs(v) for v in loo.values())), "top5": [[k, float(v)] for k, v in worst]}
        groups = defaultdict(list)
        for k in keys:
            groups[grp[k]].append(k)
        gl = sorted(groups)
        gcm = np.stack([sum(val[k] for k in groups[g]) for g in gl])
        rng = np.random.default_rng(0)
        boot = {"miou8": [], "merged": [], "any_iou": []}
        for _ in range(2000):
            idx = rng.integers(0, len(gl), len(gl))
            b = gcm[idx].sum(0)
            boot["miou8"].append(miou8(b)); boot["merged"].append(merged(b)); boot["any_iou"].append(any_iou(b))
        rec["bootstrap_over_groups"] = {k: {"p05": float(np.nanpercentile(v, 5)), "p50": float(np.nanpercentile(v, 50)), "p95": float(np.nanpercentile(v, 95)),
                                           "sd": float(np.nanstd(v))} for k, v in boot.items()}
        rec["n_groups"] = len(gl)
        per_layer = {}
        for c in classes:
            vals = [iou(val[k])[c] for k in keys if val[k][c].sum() >= MIN_PX]
            top = max((val[k][c].sum() for k in keys), default=0) / max(1, cm[c].sum())
            per_layer[ABBR[c]] = {"n_layers": len(vals), "median": float(np.median(vals)) if vals else None,
                                  "q25": float(np.percentile(vals, 25)) if vals else None, "q75": float(np.percentile(vals, 75)) if vals else None,
                                  "pooled": float(iou(cm)[c]), "top_layer_share": float(top), "gt_px": int(cm[c].sum())}
        rec["per_layer_iou"] = per_layer

        # ── 3. 클래스 × 공정 (학습 쪽) ──
        cov = {}
        for c in DEF:
            lay = [k for k in fit if fit[k][c].sum() >= MIN_PX]
            cov[ABBR[c]] = {"fit_layers": len(lay), "fit_groups": len({grp[k] for k in lay}), "fit_px": int(cmf[c].sum()),
                            "val_layers": sum(1 for k in val if val[k][c].sum() >= MIN_PX), "val_groups": len({grp[k] for k in val if val[k][c].sum() >= MIN_PX}),
                            "val_px": int(cm[c].sum()), "fit_iou": float(iou(cmf)[c]) if cmf[c].sum() else None,
                            "val_iou": float(iou(cm)[c]) if cm[c].sum() else None}
        rec["coverage"] = cov
        out["data"][data] = rec

        # ── md ──
        e = rec["error_px_share"]
        md += [f"## {title} — 본 적 없는 {len(val)} 레이어 ({len(gl)} {'공정' if data == 'hbnu' else '소스'})", "",
               f"결함 mIoU {rec['miou8']:.3f} · IS/PS 합침 {rec['merged']:.3f} · 아무 결함 IoU {rec['any_iou']:.3f} (학습한 레이어의 결함 mIoU {rec['fit_miou8']:.3f})", "",
               f"**정답이 결함인 화소** 가운데: 맞은 것 {e['correct']:.2f} · 종류가 틀린 것 (결함 ↔ 결함) {e['naming']:.2f} · 놓친 것 (정상이라 함) {e['miss']:.2f}. "
               f"정상을 결함이라 한 화소는 결함 화소 수의 {e['alarm_vs_defect_gt']:.2f} 배.", "",
               "### 한 가지 오류만 없앴을 때의 결함 mIoU", "",
               "| 없앤 오류 | 결함 mIoU | " + " | ".join(ABBR[c] for c in classes) + " |", "|---|---|" + "---|" * len(classes)]
        for name, b in budget.items():
            md.append(f"| {name} | **{b['miou8']:.3f}** | " + " | ".join(f"{b['per_class'][ABBR[c]]:.2f}" for c in classes) + " |")
        bo = rec["bootstrap_over_groups"]
        md += ["", "### 잣대의 흔들림", "",
               f"- {'공정' if data == 'hbnu' else '소스'} 단위로 다시 뽑은 구간 (2,000 번 · 5 – 95%): 결함 mIoU {bo['miou8']['p05']:.3f} – {bo['miou8']['p95']:.3f} (표준편차 {bo['miou8']['sd']:.3f}) · "
               f"IS/PS 합침 {bo['merged']['p05']:.3f} – {bo['merged']['p95']:.3f} ({bo['merged']['sd']:.3f}) · 아무 결함 IoU {bo['any_iou']['p05']:.3f} – {bo['any_iou']['p95']:.3f} ({bo['any_iou']['sd']:.3f})",
               f"- 레이어 한 장을 빼면 결함 mIoU 가 최대 {rec['leave_one_layer_out']['max_abs']:.3f} 움직인다: "
               + " · ".join(f"{k} {v:+.3f}" for k, v in rec["leave_one_layer_out"]["top5"]), "",
               "| 클래스 | GT 화소 | 가장 큰 한 장의 몫 | 합친 IoU | 레이어별 IoU 의 중앙값 (25 – 75%) | 레이어 수 |", "|---|---|---|---|---|---|"]
        for c in classes:
            p = per_layer[ABBR[c]]
            mid = f"{p['median']:.2f} ({p['q25']:.2f} – {p['q75']:.2f})" if p["n_layers"] else "–"
            md.append(f"| {ABBR[c]} | {p['gt_px']:,} | {p['top_layer_share']:.2f} | {p['pooled']:.2f} | {mid} | {p['n_layers']} |")
        md += ["", "### 클래스 × 공정 (학습 쪽 fold 0)", "",
               f"| 클래스 | 학습: {'공정' if data == 'hbnu' else '소스'} · 레이어 · 화소 | 검증: {'공정' if data == 'hbnu' else '소스'} · 레이어 · 화소 | 학습한 레이어의 IoU | 본 적 없는 레이어의 IoU |", "|---|---|---|---|---|"]
        for c in DEF:
            v = cov[ABBR[c]]
            f = lambda x: "–" if x is None else f"{x:.2f}"
            md.append(f"| {ABBR[c]} | {v['fit_groups']} · {v['fit_layers']} · {v['fit_px']:,} | {v['val_groups']} · {v['val_layers']} · {v['val_px']:,} | {f(v['fit_iou'])} | {f(v['val_iou'])} |")
        md.append("")
    (HERE / "error_budget.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (HERE / "error_budget.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
