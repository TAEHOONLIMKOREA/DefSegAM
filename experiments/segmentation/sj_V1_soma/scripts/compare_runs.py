"""sj 비교 표 — sj 의 실행들 (sj_V1 · sj_V2 … 의 `figures/` 를 다 훑는다) 을 기준선과 한 표에 놓는다 (GPU 불필요. 채점해 둔 `metrics.json` 만 읽는다).

견주는 레이어는 v9 의 fold 0 의 검증 몫 둘이다 — **어느 실행도 학습에서 보지 않은 레이어** (채점 스크립트가 확인한다):
    HBNU 43 레이어 (본 적 없는 공정)        기존 GT 22 레이어 (= v6 의 `inlayer` 검증 몫)

기준선 (이미 있는 실행의 채점 — 다시 돌리지 않는다):
    J     v9 의 구성 J (기존 GT + HBNU 를 섞어 학습, fold 0)  …  `--data joint` 로 배운 sj 실행의 기준
    L     v6 의 `inlayer` (기존 GT 만 학습)                    …  `--data legacy` 로 배운 sj 실행의 기준
    L-s43 · L-s44   v7 의 `N` (= 같은 학습의 seed 43 · 44)    …  seed 의 흔들림 (기존 GT 쪽만 있다)

Δ 는 같은 데이터로 배운 기준선과의 차이다. 문턱 0.02 는 v9 의 비교가 쓴 값이다 (seed 의 흔들림 σ ≈ 0.004 – 0.015 의 위).
fold 하나 · seed 하나의 비교는 잠정이다.

사용 (CWD = DefSeg_AM 의 부모 폴더):
    python -m DefSeg_AM.experiments.segmentation.sj_V1_soma.scripts.compare_runs [--img-size 1036] [--cv-fold 0]
결과: experiments/segmentation/sj_V1_soma/figures/compare/sz<img>/{compare.md, compare.json}
      (뒤의 sj 버전은 자기 폴더의 `scripts/compare_runs.py` 로 같은 표를 자기 `figures/compare/` 에 쓴다 — 표의 내용은 같다)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ...v6_diva import config_v6 as v6cfg
from ...v9_staged import config_v9 as v9cfg
from .. import config_sjv1 as cfg

THRESHOLD = 0.02
FORMAL_BATCH = 16      # 기준선의 effective batch (GPU 4대 × 4 장)
RESOLUTIONS = ("native", "resized")
DATA = ("hbnu", "legacy")
DATA_TITLE = {"hbnu": "HBNU 검증 (본 적 없는 공정)", "legacy": "기존 GT 검증 (v6 의 inlayer 와 같은 레이어)"}


def _metrics(path: Path) -> dict | None:
    if not path.is_file():
        return None
    m = json.loads(path.read_text(encoding="utf-8"))
    o = m["overall"]
    return {"defect_miou": o["defect_miou"], "miou": o["miou"], "iou": o["iou"], "precision": o["precision"], "recall": o["recall"],
            "defect_classes": o["defect_classes"], "n_layers": m.get("n_layers"), "path": str(path)}


def baseline_rows(img: int, cv_fold: int) -> list[dict]:
    """이미 있는 실행의 채점. fold 0 만 다 있다 (다른 fold 는 있는 것만 싣는다)."""
    f = v9cfg.cv_fold_name(cv_fold)
    lf = v9cfg.LEGACY_CV_FOLDS[cv_fold]
    seg = Path(cfg.FIGURE_DIR).parents[1]                     # experiments/segmentation
    rows = []
    j = seg / "v9_staged" / "figures" / f"vitb14_reg_dpt_dual_sz{img}_10cls_v9-J-s42-J" / "v6" / "cv" / f
    rows.append({"label": "J (기준선)", "group": "joint", "baseline": True, "train": "기존 GT + HBNU", "backbone": "얼림", "loss": loss_text({}), "seed": 42,
                 "scores": {(d, r): _metrics(j / f"val-{f}-{d}_{r}_last" / "metrics.json") for d in DATA for r in RESOLUTIONS}})
    for label, run, base in (("L (기준선)", f"vitb14_reg_dpt_dual_sz{img}_10cls_v6", "v6_diva"),
                             ("L seed 43", f"vitb14_reg_dpt_dual_sz{img}_10cls_v7-N-s43", "v7_aug"),
                             ("L seed 44", f"vitb14_reg_dpt_dual_sz{img}_10cls_v7-N-s44", "v7_aug")):
        d0 = seg / base / "figures" / run / "v6" / "cv" / lf
        sc = {}
        for r in RESOLUTIONS:
            sc[("legacy", r)] = _metrics(d0 / f"eval_{r}_last" / "metrics.json")
            sc[("hbnu", r)] = _metrics(d0 / f"val-{f}-hbnu_{r}_last" / "metrics.json")
        rows.append({"label": label, "group": "legacy", "baseline": label.endswith("(기준선)"), "train": "기존 GT", "backbone": "얼림", "loss": loss_text({}),
                     "seed": 42 if base == "v6_diva" else int(run[-2:]), "scores": sc})
    return rows


def sj_rows(img: int, cv_fold: int) -> list[dict]:
    f = v9cfg.cv_fold_name(cv_fold)
    rows = []
    run_dirs = sorted(p for fig in sorted(cfg.SEGMENTATION_DIR.glob("sj_V*_*/figures")) for p in fig.glob(f"*_sz{img}_10cls_sjV*-s*"))
    for run_dir in run_dirs:
        for fold_dir in sorted((run_dir / "v6" / "cv").glob("*")):
            rj_path = fold_dir / "run.json"
            if not rj_path.is_file():
                continue
            c = json.loads(rj_path.read_text(encoding="utf-8")).get("config", {})
            res_path = fold_dir / "result.json"
            res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
            soma = c.get("soma")
            if soma:
                bb = f"SoMA r{soma['rank']} · block {soma['first_block']}–{soma['n_blocks'] - 1} · {soma.get('precision', 'fp32')}"
                if soma.get("component", "minor") != "minor":
                    bb += f" · {soma['component']}"
            else:
                bb = "얼림"
            sc = {(d, r): _metrics(fold_dir / f"val-{f}-{d}_{r}_last" / "metrics.json") for d in DATA for r in RESOLUTIONS}
            if not any(sc.values()) and not res:
                continue
            seed = res.get("seed", c.get("seed"))
            rows.append({"label": f"{c.get('version', 'sj')} {c.get('variant', run_dir.name)} s{seed} [{fold_dir.name}]", "run": run_dir.name, "fold": fold_dir.name,
                         "eff_batch": c.get("effective_batch") or (c.get("batch_size", 4) * c.get("world_size", 4)),
                         "group": c.get("data", "legacy"), "baseline": False, "train": "기존 GT + HBNU" if c.get("data") == "joint" else "기존 GT",
                         "backbone": bb, "loss": loss_text(c), "seed": seed, "steps": res.get("steps"), "wall_minutes": res.get("wall_minutes"),
                         "drift": (res.get("soma_drift_final") or {}).get("mean"), "scores": sc})
    return rows


def loss_text(c: dict) -> str:
    """run.json 의 config → 손실의 한 줄 표기. 기록이 없으면 기준선의 가중 CE (상한 10)."""
    lo = c.get("loss") or {"name": "ce"}
    clip = c.get("class_weight_clip", 10.0)
    w = "가중치 없음" if lo.get("class_weight") is False else f"가중치 상한 {clip:g}"
    name = lo.get("name", "ce")
    base = "OHEM" if name.startswith("ohem") else "CE"
    extra = ""
    if name.endswith("+lovasz"):
        extra = " + Lovász"
    elif name.endswith("+tversky"):
        tv = lo.get("tversky") or {}
        extra = f" + Tversky (FP {tv.get('fp_weight', 0.3):g} · FN {tv.get('fn_weight', 0.7):g})"
    return f"{base} ({w})" + extra


def _fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def build(img: int, cv_fold: int) -> tuple[str, dict]:
    rows = baseline_rows(img, cv_fold) + sj_rows(img, cv_fold)
    base = {r["group"]: r for r in rows if r["baseline"]}
    # 정식 조건 (GPU 4대 × 4 장 = effective batch 16) 이 아닌 실행은 기준선과 견줄 수 없다 — 같은 조건 · 얼린 백본 · 기준선의 손실 · 가장 작은 seed 의 실행을 대조군으로 삼는다
    ctrl = {}
    for r in sorted((r for r in rows if not r["baseline"] and r.get("eff_batch", FORMAL_BATCH) != FORMAL_BATCH and r["backbone"] == "얼림" and r["loss"] == loss_text({})
                     and any(r["scores"].values())), key=lambda r: r.get("seed") or 0):
        ctrl.setdefault((r["group"], r["eff_batch"]), r)
    for r in ctrl.values():
        r["label"] += " — 대조군 (같은 조건)"

    def ref_of(r):
        if r["baseline"] or r in ctrl.values():
            return None
        if r.get("eff_batch", FORMAL_BATCH) != FORMAL_BATCH:
            return ctrl.get((r["group"], r["eff_batch"]))
        return base.get(r["group"])
    ab = list(v6cfg.CLASS_ABBRS_V6)
    defects = list(range(2, v6cfg.N_CLASSES_V6))
    out = [f"# sj 비교 — fold {cv_fold} 의 검증 레이어 (img {img})", "",
           "결함 mIoU = 결함 8 클래스의 IoU 평균 (그 검증 몫에 정답 화소가 있는 클래스만). 원본 해상도가 주 지표다. "
           f"Δ = 같은 데이터로 배운 기준선과의 차이, **굵은 Δ** 는 문턱 ±{THRESHOLD} 를 넘은 것. fold 하나 · seed 하나의 비교는 잠정이다.", "",
           f"**조건이 다른 실행은 기준선과 견주지 않는다**: 기준선 J · L 은 GPU 4대 × 4 장 (effective batch {FORMAL_BATCH}) 이다. 꼬리표에 `1gpu` 가 든 실행 (GPU 한 대 × 4 장 — 한 step 에 사진을 1/4 만 본다) 의 Δ 는 "
           "같은 조건으로 돌린 대조군 (\"대조군 (같은 조건)\" 이라 적힌 줄 — 얼린 백본 · 기준선의 손실) 과의 차이다. 같은 대조군을 seed 만 바꾼 줄이 흔들림의 크기다.", ""]
    dump = {"img_size": img, "cv_fold": cv_fold, "threshold": THRESHOLD, "rows": []}
    for r in rows:
        dump["rows"].append({k: v for k, v in r.items() if k != "scores"} | {"scores": {f"{d}_{res}": s for (d, res), s in r["scores"].items()}})
    for res in RESOLUTIONS:
        for d in DATA:
            n = next((r["scores"][(d, res)]["n_layers"] for r in rows if r["scores"].get((d, res))), None)
            out += [f"## {DATA_TITLE[d]} — {'원본 해상도' if res == 'native' else f'{img}²'}" + (f" · {n} 레이어" if n else ""), "",
                    "| 실행 | 학습 데이터 | 백본 | 손실 | 결함 mIoU | Δ | " + " | ".join(ab[c] for c in defects) + " |",
                    "|---|---|---|---|---|---|" + "---|" * len(defects)]
            for r in rows:
                s = r["scores"].get((d, res))
                if s is None:
                    continue
                b = (ref_of(r) or {}).get("scores", {}).get((d, res))
                if b is None:
                    delta = ""
                else:
                    dv = s["defect_miou"] - b["defect_miou"]
                    delta = f"**{dv:+.3f}**" if abs(dv) >= THRESHOLD else f"{dv:+.3f}"
                cells = []
                for c in defects:
                    v = s["iou"][c]
                    if v is None or v != v or c not in s["defect_classes"]:
                        cells.append("—")
                    elif b is None or b["iou"][c] is None or b["iou"][c] != b["iou"][c]:
                        cells.append(f"{v:.3f}")
                    else:
                        cells.append(f"{v:.3f} ({v - b['iou'][c]:+.3f})")
                out.append(f"| {r['label']} | {r['train']} | {r['backbone']} | {r['loss']} | {s['defect_miou']:.3f} | {delta} | " + " | ".join(cells) + " |")
            out.append("")
    extra = [r for r in rows if not r["baseline"] and r.get("run")]
    if extra:
        out += ["## 실행 정보", "", "| 실행 | run | seed | step | 시간 (분) | 백본이 움직인 정도 ‖ΔW‖/‖W‖ (평균) |", "|---|---|---|---|---|---|"]
        for r in extra:
            out.append(f"| {r['label']} | `{r['run']}` | {r.get('seed')} | {r.get('steps')} | {_fmt(r.get('wall_minutes'), 0)} | {_fmt(r.get('drift'), 4)} |")
        out.append("")
    return "\n".join(out), dump


def main(figure_dir: Path | None = None):
    ap = argparse.ArgumentParser(description="sj — 실행들을 기준선 (J · L) 과 한 표로")
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--cv-fold", type=int, default=0, choices=list(range(v9cfg.CV_K)))
    args = ap.parse_args()
    md, dump = build(args.img_size, args.cv_fold)
    out_dir = Path(figure_dir or cfg.FIGURE_DIR) / "compare" / f"sz{args.img_size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare.md").write_text(md + "\n", encoding="utf-8")
    (out_dir / "compare.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    print(md)
    print(f"\nsaved → {out_dir}/compare.md")


if __name__ == "__main__":
    main()
