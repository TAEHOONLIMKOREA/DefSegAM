"""v9 교차검증의 비교 표 — 구성 J · S · GS 를 fold 마다, 그리고 fold 를 합쳐서 견주고 판정을 낸다 (PLAN_v9 §7). GPU 를 쓰지 않는다.

읽는 것: `inference/evaluate_cv.py` 가 남긴 혼동 행렬 (`…/val-f<k>-<hbnu|legacy>_{native,resized}_last/confusion_counts.npy`).
    구성의 마지막 모델      J = J 의 `cv/f<k>`,  S = S 의 S3,  GS = GS 의 S3
    참고 (앞 단계의 모델)   S 의 S2,  GS 의 S2,  GS 의 S1 (`full` — 사람 GT 를 보지 않은 모델)

수치:
  - **합친 값** = 견줄 구성이 모두 끝난 fold 들의 혼동 행렬을 더해서 낸 값 (레이어마다 자기를 보지 않은 모델로 한 번씩 채점된 것을 한 표로 모은 것).
    다섯 fold 가 다 있으면 HBNU 199 레이어 · 기존 GT 125 레이어 전부다.
  - 결함 mIoU = 정답에 그 클래스가 있는 결함 클래스의 IoU 평균. **6 클래스** = RH · DB 를 뺀 평균 (이 둘은 HBNU 에 레이어가 4 · 11 장뿐이다).
  - 주 지표는 HBNU · 원본 해상도. 기존 GT 는 보조 (S3 뒤에 얼마나 잊었는가).

판정 (§7): 합친 값의 차가 0.02 이상이고 **다섯 fold 가운데 넷 이상에서 같은 쪽** 이면 효과. fold 가 다섯이 안 되면 0.02 만으로 **잠정** 판정한다.
결함 mIoU 와 6 클래스 평균의 판정이 엇갈리면 6 클래스 쪽을 따른다. 부작용 (합친 값): Powder · Printed 의 IoU 가 0.01 넘게 내림,
잘못 짚은 비율이 1.0%p 넘게 오름, 결함 클래스 하나가 0.03 넘게 내림.

사용 (CWD = DefSeg_AM 의 부모 폴더):
    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.compare_runs                 # 있는 fold 전부
    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.compare_runs --folds 0

결과: experiments/segmentation/v9_staged/figures/compare/sz<img>/cv_compare.{md,json}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .....common.models.model import round_to_patch
from ...v6_diva import config_v6 as v6cfg
from .. import config_v9 as cfg
from ..inference.evaluate_cv import EVAL_DATA, eval_dir

AB = v6cfg.CLASS_ABBRS_V6
NC = v6cfg.N_CLASSES_V6
RES = ("native", "resized")
CORE = (("J", "J", "J — 섞어 한 번에"), ("S", "S3", "S — 기존 GT → HBNU"), ("GS", "S3", "GS — 생성 → 기존 GT → HBNU"))
# 생성 데이터를 사람 GT 와 섞는 구성 (있을 때만 표에 나온다)
MIX = (("JGU", "J", "JGU — J + 생성 데이터 (넣은 자리만 라벨)"), ("JGD", "J", "JGD — J + 생성 데이터 (나머지는 DSCNN 라벨)"))
FINAL = CORE + MIX
REFERENCE = (("S", "S2", "S 의 S2 (기존 GT 만)"), ("GS", "S2", "GS 의 S2 (생성 → 기존 GT)"), ("GS", "S1", "GS 의 S1 (생성 세트 + DSCNN 라벨)"))
PAIRS = (("GS", "S", "생성 단계의 효과 (GS − S)"), ("S", "J", "나눠 학습의 효과 (S − J)"), ("GS", "J", "요청하신 구성 대 기준선 (GS − J)"),
         ("JGU", "J", "생성 데이터를 섞는 효과 — 넣은 자리만 라벨 (JGU − J)"), ("JGD", "J", "생성 데이터를 섞는 효과 — 나머지는 DSCNN 라벨 (JGD − J)"),
         ("JGD", "JGU", "섞을 때 DSCNN 라벨의 효과 (JGD − JGU)"))
OPTIONAL = {v for v, _, _ in MIX}
EXCLUDE_6 = tuple(AB.index(a) for a in ("RH", "DB"))
THRESH, MIN_SAME, DROP_NORMAL, RISE_FA, DROP_CLASS = 0.02, 4, 0.01, 0.010, 0.03


def stats(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.float64)[:NC, :NC]
    tp, gt, pr = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    iou = [float(tp[c] / (gt[c] + pr[c] - tp[c])) if gt[c] > 0 else None for c in range(NC)]
    d = [iou[c] for c in range(2, NC) if iou[c] is not None]
    six = [iou[c] for c in range(2, NC) if iou[c] is not None and c not in EXCLUDE_6]
    n_px, d_px = cm[:2].sum(), cm[2:].sum()
    return {"iou": iou, "defect_miou": float(np.mean(d)) if d else None, "six_miou": float(np.mean(six)) if six else None,
            "false_alarm": float(cm[:2, 2:].sum() / n_px) if n_px else None, "miss": float(cm[2:, :2].sum() / d_px) if d_px else None,
            "acc": float(tp.sum() / cm.sum()) if cm.sum() else None, "support_px": [int(v) for v in gt]}


def load_cm(variant: str, stage: str, fold: int, data: str, res: str, a) -> np.ndarray | None:
    run = cfg.default_run_name(a.backbone, a.img, variant, a.seed, stage)
    p = eval_dir(v6cfg.run_fig_dir(run, cfg.stage_fold(stage, fold)), fold, data, res) / "confusion_counts.npy"
    return np.load(p) if p.is_file() else None


def main():
    ap = argparse.ArgumentParser(description="v9 교차검증 — 구성 J · S · GS 의 비교 표와 판정")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="볼 fold (기본: 채점이 있는 fold 전부)")
    ap.add_argument("--seed", type=int, default=v6cfg.RANDOM_SEED)
    ap.add_argument("--backbone", type=str, default=v6cfg.DINO_BACKBONE)
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--out-dir", type=str, default=None)
    a = ap.parse_args()
    a.img = round_to_patch(a.img_size, 14)
    folds_all = list(range(cfg.CV_K)) if a.folds is None else sorted(set(a.folds))

    # cms[(variant, stage)][data][res][fold] = 혼동 행렬
    rows = FINAL + REFERENCE
    cms = {(v, s): {d: {r: {f: load_cm(v, s, f, d, r, a) for f in folds_all} for r in RES} for d in EVAL_DATA} for v, s, _ in rows}
    has = lambda v, s, f: all(cms[(v, s)][d][r][f] is not None for d in EVAL_DATA for r in RES)
    done = {v: [f for f in folds_all if has(v, s, f)] for v, s, _ in FINAL}
    if not any(done.values()):
        raise SystemExit("FATAL: 채점이 하나도 없다 — DEFSEG_V9_PHASE=cv 로 먼저 돈다 (inference/evaluate_cv.py 가 채점을 남긴다)")
    final_stage = {v: s for v, s, _ in FINAL}

    def pooled(v: str, s: str, data: str, res: str, folds: list[int]) -> dict | None:
        ms = [cms[(v, s)][data][res][f] for f in folds]
        return stats(np.sum(ms, axis=0)) if ms and all(m is not None for m in ms) else None

    def per_fold(v: str, s: str, data: str, res: str) -> dict:
        return {f: (stats(m) if (m := cms[(v, s)][data][res][f]) is not None else None) for f in folds_all}

    doc = {"folds_requested": folds_all, "folds_done": done, "seed": a.seed, "img_size": a.img,
           "criteria": {"threshold": THRESH, "min_folds_same_sign": MIN_SAME, "normal_iou_drop": DROP_NORMAL,
                        "false_alarm_rise": RISE_FA, "class_iou_drop": DROP_CLASS, "six_class_excludes": ["RH", "DB"]},
           "runs": {v: cfg.default_run_name(a.backbone, a.img, v, a.seed, s) for v, s, _ in FINAL}, "tables": {}, "pairs": {}}

    f3 = lambda x: "–" if x is None else f"{x:.3f}"
    sg = lambda x: "–" if x is None else f"{x:+.3f}"
    pc = lambda x: "–" if x is None else f"{100 * x:.2f}%"
    common = [f for f in folds_all if all(f in done[v] for v, _, _ in CORE)]
    L = ["# v9 교차검증 — 구성 J · S · GS 의 비교", "",
         f"seed {a.seed} · {a.img}² 학습 · `last.pt` · TTA · 후처리 없음. 채점이 끝난 fold: "
         + ", ".join(f"{v} {done[v] or '없음'}" for v, _, _ in FINAL if done[v] or v not in OPTIONAL) + f". **J · S · GS 가 다 끝난 fold: {common or '없음'}**", "",
         "- **J** = 기존 GT + HBNU 를 섞어 한 번에, **S** = 기존 GT → HBNU (생성 단계 없음), **GS** = 생성 세트 → 기존 GT → HBNU (요청하신 구성).",
         "- **JGU** · **JGD** = J 에 생성 데이터 (그려 넣기 세트) 를 더 섞은 것 — JGU 는 넣은 자리만 라벨, JGD 는 나머지 화소를 DSCNN 라벨로 채운 것 (돌린 것만 표에 나온다).",
         "- 레이어는 저마다 자기를 보지 않은 모델로 채점된다. **합친 값** 은 fold 들의 혼동 행렬을 더해서 낸 값이다 (구성마다 끝난 fold 만 — 구성끼리 견줄 때는 아래 \"판정\" 의 공통 fold 값을 본다).",
         "- 결함 mIoU = 정답에 있는 결함 클래스의 IoU 평균. 6 클래스 = RH · DB 를 뺀 평균 (HBNU 에 이 둘은 4 · 11 레이어뿐이라 fold 하나의 값은 믿기 어렵다).", ""]

    def table(title: str, data: str, res: str, which: tuple) -> None:
        L.extend([f"## {title}", "",
                  "| 모델 | " + " | ".join(f"fold {f}" for f in folds_all) + " | 합친 값 | 6 클래스 | " + " | ".join(AB) + " | 잘못 짚음 | 놓침 |",
                  "|---|" + "---:|" * (len(folds_all) + 2 + NC + 2)])
        tab = {}
        for v, s, name in which:
            pf = per_fold(v, s, data, res)
            fl = [f for f in folds_all if pf[f] is not None]
            if not fl and v in OPTIONAL:             # 돌리지 않은 선택 구성은 줄을 내지 않는다
                continue
            po = pooled(v, s, data, res, fl) if fl else None
            tab[f"{v}/{s}"] = {"per_fold": {f: (pf[f] and {k: pf[f][k] for k in ("defect_miou", "six_miou", "false_alarm", "acc")}) for f in folds_all},
                               "folds": fl, "pooled": po}
            if po is None:
                L.append(f"| {name} | " + " | ".join("–" for _ in folds_all) + " | – | – | " + " | ".join("–" for _ in AB) + " | – | – |")
                continue
            L.append(f"| {name} | " + " | ".join(f3(pf[f] and pf[f]["defect_miou"]) for f in folds_all)
                     + f" | **{f3(po['defect_miou'])}** | {f3(po['six_miou'])} | " + " | ".join(f3(v_) for v_ in po["iou"])
                     + f" | {pc(po['false_alarm'])} | {pc(po['miss'])} |")
        L.append("")
        doc["tables"][f"{data}_{res}_{'final' if which is FINAL else 'reference'}"] = tab

    table("HBNU — 원본 해상도 (주 지표, 결함 mIoU)", "hbnu", "native", FINAL)
    table(f"HBNU — {a.img}²", "hbnu", "resized", FINAL)
    table("기존 GT — 원본 해상도 (보조: 기존 소스를 얼마나 기억하는가)", "legacy", "native", FINAL)
    table(f"기존 GT — {a.img}²", "legacy", "resized", FINAL)
    L += ["fold 0 의 기존 GT 검증 몫은 v6 – v8 의 기준선이 쓴 22 레이어다 (v6 의 결함 mIoU 0.467 · 원본 해상도).", ""]
    table("앞 단계의 모델 (참고) — HBNU · 원본 해상도", "hbnu", "native", REFERENCE)
    table("앞 단계의 모델 (참고) — 기존 GT · 원본 해상도", "legacy", "native", REFERENCE)
    L += ["S2 의 모델은 HBNU 를 본 적이 없다 (HBNU 열은 \"장비가 다른 데이터\" 에서의 값). S1 의 모델은 사람 GT 를 하나도 보지 않았다.", ""]

    # ----- 판정 -----
    L += ["## 판정 (HBNU · 원본 해상도)", ""]
    for x, y, what in PAIRS:
        fl = [f for f in folds_all if f in done[x] and f in done[y]]
        rec = {"folds": fl}
        doc["pairs"][f"{x}-{y}"] = rec
        if not fl:
            if x not in OPTIONAL and y not in OPTIONAL:
                L += [f"### {what}", "", "두 구성이 함께 끝난 fold 가 없다.", ""]
            continue
        px, py = pooled(x, final_stage[x], "hbnu", "native", fl), pooled(y, final_stage[y], "hbnu", "native", fl)
        fx, fy = per_fold(x, final_stage[x], "hbnu", "native"), per_fold(y, final_stage[y], "hbnu", "native")

        def verdict(key: str) -> tuple[float, list[float], str]:
            d = px[key] - py[key]
            df = [fx[f][key] - fy[f][key] for f in fl if fx[f][key] is not None and fy[f][key] is not None]
            same = sum(1 for v in df if (v > 0) == (d > 0) and v != 0)
            if abs(d) < THRESH:
                return d, df, "차이 없음 (문턱 0.02 안)"
            side = f"{x} 가 높다" if d > 0 else f"{y} 가 높다"
            if len(fl) < cfg.CV_K:
                return d, df, f"**{side} — 잠정** (fold {len(fl)} 개. 같은 쪽 {same} / {len(df)})"
            return d, df, (f"**{side}** (같은 쪽 {same} / {len(df)} fold)" if same >= MIN_SAME else f"차이 없음 — 합친 값은 문턱을 넘지만 같은 쪽이 {same} / {len(df)} fold 뿐이다")

        d_all, df_all, v_all = verdict("defect_miou")
        d_six, df_six, v_six = verdict("six_miou")
        side_fx = []
        for c in (0, 1):
            if px["iou"][c] is not None and py["iou"][c] is not None and px["iou"][c] - py["iou"][c] < -DROP_NORMAL:
                side_fx.append(f"{AB[c]} 의 IoU {py['iou'][c]:.3f} → {px['iou'][c]:.3f}")
        if px["false_alarm"] - py["false_alarm"] > RISE_FA:
            side_fx.append(f"잘못 짚은 비율 {pc(py['false_alarm'])} → {pc(px['false_alarm'])}")
        for c in range(2, NC):
            if px["iou"][c] is not None and py["iou"][c] is not None and px["iou"][c] - py["iou"][c] < -DROP_CLASS:
                side_fx.append(f"{AB[c]} {py['iou'][c]:.3f} → {px['iou'][c]:.3f}")
        lx, ly = pooled(x, final_stage[x], "legacy", "native", fl), pooled(y, final_stage[y], "legacy", "native", fl)
        rec.update({"delta_defect_miou": d_all, "delta_by_fold": dict(zip(fl, df_all)), "verdict": v_all, "delta_six": d_six, "verdict_six": v_six,
                    "side_effects": side_fx, "delta_legacy_defect_miou": lx["defect_miou"] - ly["defect_miou"],
                    "pooled": {x: px, y: py}, "pooled_legacy": {x: lx, y: ly}})
        L += [f"### {what}", "", f"공통 fold {fl} 의 합친 값.", "",
              f"| | {x} | {y} | 차 | fold 별 차 | 판정 |", "|---|---:|---:|---:|---|---|",
              f"| 결함 mIoU | {f3(px['defect_miou'])} | {f3(py['defect_miou'])} | {sg(d_all)} | " + " · ".join(sg(v) for v in df_all) + f" | {v_all} |",
              f"| 6 클래스 | {f3(px['six_miou'])} | {f3(py['six_miou'])} | {sg(d_six)} | " + " · ".join(sg(v) for v in df_six) + f" | {v_six} |",
              f"| 기존 GT 의 결함 mIoU (보조) | {f3(lx['defect_miou'])} | {f3(ly['defect_miou'])} | {sg(lx['defect_miou'] - ly['defect_miou'])} | | |", "",
              "| 클래스별 IoU 의 차 | " + " | ".join(AB) + " |", "|---|" + "---:|" * NC,
              f"| {x} − {y} | " + " | ".join(sg(None if px['iou'][c] is None or py['iou'][c] is None else px['iou'][c] - py['iou'][c]) for c in range(NC)) + " |", "",
              ("부작용 (" + x + " 쪽): " + "; ".join(side_fx) + "." if side_fx else f"부작용 없음 ({x} 쪽 — Powder · Printed · 잘못 짚은 비율 · 클래스별 내림)."),
              ("결함 mIoU 와 6 클래스의 판정이 엇갈린다 — 6 클래스 쪽을 따른다." if v_all.split(" (")[0] != v_six.split(" (")[0] else ""), ""]

    # ----- 잊음: S2 → S3 에서 기존 GT 의 점수 -----
    L += ["## S3 을 거치며 기존 GT 를 얼마나 잊는가 (기존 GT · 원본 해상도 · 합친 값)", "",
          "| 구성 | fold | S2 뒤 | S3 뒤 | 차 |", "|---|---|---:|---:|---:|"]
    for v in ("S", "GS"):
        fl = [f for f in folds_all if has(v, "S2", f) and has(v, "S3", f)]
        if fl:
            b2, b3 = pooled(v, "S2", "legacy", "native", fl), pooled(v, "S3", "legacy", "native", fl)
            L.append(f"| {v} | {fl} | {f3(b2['defect_miou'])} | {f3(b3['defect_miou'])} | {sg(b3['defect_miou'] - b2['defect_miou'])} |")
            doc.setdefault("forgetting", {})[v] = {"folds": fl, "after_S2": b2["defect_miou"], "after_S3": b3["defect_miou"]}
    L += ["", "J 는 단계가 하나라 잊을 것이 없다 — 위 \"기존 GT\" 표의 J 가 \"섞어 배우면 기존 GT 를 얼마나 지키는가\" 다.", "",
          f"기준: 효과 = 합친 값의 차 {THRESH} 이상이고 다섯 fold 가운데 {MIN_SAME} 이상에서 같은 쪽 (fold 가 다섯이 안 되면 {THRESH} 만으로 잠정). "
          f"부작용 = Powder · Printed 의 IoU {DROP_NORMAL} 넘게 내림 · 잘못 짚은 비율 {100 * RISE_FA:.1f}%p 넘게 오름 · 결함 클래스 하나 {DROP_CLASS} 넘게 내림.",
          "떼어 둔 시험 몫이 없으므로, 세 구성 가운데 가장 높은 것을 고르면 그 점수는 조금 낙관적이다."]

    out = Path(a.out_dir) if a.out_dir else v6cfg.experiment_figure_dir("v9_staged") / "compare" / f"sz{a.img}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cv_compare.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "cv_compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[v9-compare] → {out}")


if __name__ == "__main__":
    main()
