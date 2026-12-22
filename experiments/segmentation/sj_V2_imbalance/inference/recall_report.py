"""sj_V2 — recall 쪽 채점 ("과하게 칠하는 것" 이 어디에 · 얼마나 해로운가 / 이로운가를 재는 보고서).

결함 mIoU 하나로는 "희소 결함을 넉넉히 칠하는 모델" 과 "딱 맞게 칠하는 모델" 의 차이가 한 숫자에 섞인다. 결함 검사 (이상 탐지) 에서는 놓친 결함이
거짓 경보보다 비싼 경우가 많고, 사람 GT 의 경계는 거칠다 — 그래서 한 실행의 `last.pt` 를 본 적 없는 사람 GT 레이어 (v9 의 fold 목록) 에서 다음을 함께 낸다.
모두 **원본 해상도 · 라벨이 있는 화소만 · 결함 8 클래스** 이고, 클래스마다 모든 레이어의 화소를 모아 구한 뒤 (mIoU 와 같은 방식) 정답이 있는 클래스를 평균한다.

1. 화소: IoU · 정밀도 (precision) · 재현율 (recall) · F1 · F2 (재현율에 4 배의 무게를 준 조화 평균).
2. 허용 오차 `--tol-px` (기본 3 화소) 를 둔 정밀도 · 재현율: 예측 화소가 같은 클래스 정답에서 d 화소 안이면 맞은 것, 정답 화소가 같은 클래스 예측에서 d 화소 안이면 찾은 것.
3. 틀린 예측 화소 (그 클래스로 칠했는데 정답이 아닌 화소) 를 셋으로 가른다:
       boundary  = 같은 클래스 정답에서 d 화소 안 (경계를 넉넉히 칠한 것)
       confusion = 다른 결함 클래스의 정답 위나 그 d 화소 안 (결함끼리 헷갈린 것)
       alarm     = 어느 결함 정답에서도 d 화소 밖 (정상 위의 거짓 경보)
4. 객체 (8-연결 성분): 정답 객체 가운데 같은 클래스 예측이 닿은 비율 (obj_recall) · 아무 결함 예측이나 닿은 비율 (obj_recall_any — 클래스는 틀려도 "결함" 으로는 찾았다) ·
   절반 이상 덮인 비율 (obj_cover50). 예측 객체 가운데 같은 클래스 정답에 닿지 않은 것 (거짓 경보 객체) 의 레이어당 개수 — 전부와 20 화소 이상인 것.
5. 레이어: 클래스가 있는 레이어에서 그 클래스를 20 화소 이상 예측한 비율 (layer_recall) · 없는 레이어에서 20 화소 이상 예측한 비율 (layer_false_alarm).

`--taus` 를 여럿 주면 logit 에서 τ·log(클래스 가중치) 를 뺀 예측으로 같은 표를 낸다 — τ > 0 은 가중 CE 가 준 치우침을 걷어내고 (덜 칠한다), τ < 0 은 더 칠한다.
학습 없이 "덜 칠하면 / 더 칠하면 어떻게 되는가" 의 곡선을 본다 (τ 를 검증에서 고르면 낙관적이다 — 경향만 읽는다).

결과: experiments/segmentation/sj_V2_imbalance/figures/recall_report/<run>__<fold>/{recall_report.json, recall_report.md}
사용 (CWD = DefSeg_AM 의 부모 폴더, GPU 한 대 — τ 하나에 2 – 3분):
    python -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.inference.recall_report --run-name <run> --fold f0
    python -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.inference.recall_report --run-name <run> --fold f0 --taus -1 -0.5 0 0.25 0.5 1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .....common.data.image_utils import normalize_image, resize_image_uint8
from ...sj_V1_soma import config_sjv1 as sj1cfg
from ...sj_V1_soma.inference.evaluate import load_model
from ...v6_diva import config_v6 as v6cfg
from ...v6_diva.inference.evaluate import load_sample_native
from ...v9_staged import config_v9 as v9cfg
from ...v9_staged.data.stage_data import data_samples
from .. import config_sjv2 as cfg

EVAL_DATA = ("hbnu", "legacy")
C = v6cfg.N_CLASSES_V6
ABBR = list(v6cfg.CLASS_ABBRS_V6)
DEFECTS = list(range(2, C))
EIGHT = np.ones((3, 3), dtype=bool)                 # 8-연결
MIN_ALARM_PX = 20                                   # "작은 점이 아닌" 예측 객체 · 레이어 단위의 "예측했다" 의 문턱 (원본 해상도의 화소)
PER_CLASS_KEYS = ("gt_px", "pred_px", "tp", "pred_near", "gt_near", "fp_boundary", "fp_confusion", "fp_alarm",
                  "gt_obj", "gt_obj_hit", "gt_obj_hit_any", "gt_obj_cover50", "pred_obj", "pred_obj_fa", "pred_obj_fa20",
                  "layers_with_gt", "layers_hit", "layers_without_gt", "layers_false_alarm")


def dilate(mask: torch.Tensor, d: int) -> torch.Tensor:
    """bool [H, W] → d 화소 넓힌 bool (정사각 — Chebyshev 거리)."""
    if d <= 0:
        return mask
    return F.max_pool2d(mask[None, None].float(), kernel_size=2 * d + 1, stride=1, padding=d)[0, 0] > 0.5


def new_acc() -> dict:
    return {"cm": np.zeros((C, C), dtype=np.int64), **{k: np.zeros(C, dtype=np.int64) for k in PER_CLASS_KEYS}}


@torch.no_grad()
def score_layer(acc: dict, pred: torch.Tensor, gt: torch.Tensor, gt_info: dict, tol: int) -> None:
    """예측 [H, W] long · 정답 [H, W] long (−1 = 미레이블) 을 acc 에 더한다. gt_info = `prepare_gt` 의 결과 (τ 와 무관한 것)."""
    ok = gt_info["ok"]
    acc["cm"] += torch.bincount(gt[ok] * C + pred[ok], minlength=C * C).reshape(C, C).cpu().numpy()
    pred_defect_near = dilate(ok & (pred >= 2), tol)
    for c in DEFECTS:
        g = gt_info["gt"][c]
        p = ok & (pred == c)
        n_g, n_p = gt_info["gt_px"][c], int(p.sum())
        acc["gt_px"][c] += n_g
        acc["pred_px"][c] += n_p
        if n_g > 0:
            acc["layers_with_gt"][c] += 1
            acc["layers_hit"][c] += int(n_p >= MIN_ALARM_PX)
        else:
            acc["layers_without_gt"][c] += 1
            acc["layers_false_alarm"][c] += int(n_p >= MIN_ALARM_PX)
        if n_g == 0 and n_p == 0:
            continue
        g_near = gt_info["gt_near"][c]
        fp = p & ~g
        acc["tp"][c] += int((p & g).sum())
        acc["pred_near"][c] += int((p & g_near).sum())
        b = fp & g_near
        conf = fp & ~g_near & gt_info["other_near"][c]
        acc["fp_boundary"][c] += int(b.sum())
        acc["fp_confusion"][c] += int(conf.sum())
        acc["fp_alarm"][c] += int(fp.sum()) - int(b.sum()) - int(conf.sum())
        p_near = dilate(p, tol) if n_p > 0 else p
        acc["gt_near"][c] += int((g & p_near).sum())
        if n_g > 0:                                         # 정답 객체
            lab, n = gt_info["gt_lab"][c], gt_info["gt_nobj"][c]
            acc["gt_obj"][c] += n
            size = gt_info["gt_size"][c]
            hit = np.bincount(lab[(g & p_near).cpu().numpy()], minlength=n + 1)[1:] > 0
            hit_any = np.bincount(lab[(g & pred_defect_near).cpu().numpy()], minlength=n + 1)[1:] > 0
            cover = np.bincount(lab[(g & p).cpu().numpy()], minlength=n + 1)[1:]
            acc["gt_obj_hit"][c] += int(hit.sum())
            acc["gt_obj_hit_any"][c] += int(hit_any.sum())
            acc["gt_obj_cover50"][c] += int((cover >= 0.5 * size).sum())
        if n_p > 0:                                         # 예측 객체
            p_np = p.cpu().numpy()
            lab, n = ndimage.label(p_np, structure=EIGHT)
            size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
            touched = np.bincount(lab[(p & g_near).cpu().numpy()], minlength=n + 1)[1:] > 0
            acc["pred_obj"][c] += n
            acc["pred_obj_fa"][c] += int((~touched).sum())
            acc["pred_obj_fa20"][c] += int((~touched & (size >= MIN_ALARM_PX)).sum())


@torch.no_grad()
def prepare_gt(gt: torch.Tensor, tol: int) -> dict:
    ok = gt >= 0
    info = {"ok": ok, "gt": {}, "gt_near": {}, "other_near": {}, "gt_px": {}, "gt_lab": {}, "gt_nobj": {}, "gt_size": {}}
    for c in DEFECTS:
        g = gt == c
        info["gt"][c] = g
        info["gt_px"][c] = int(g.sum())
        info["gt_near"][c] = dilate(g, tol) if info["gt_px"][c] else g
        if info["gt_px"][c]:
            lab, n = ndimage.label(g.cpu().numpy(), structure=EIGHT)
            info["gt_lab"][c], info["gt_nobj"][c] = lab, n
            info["gt_size"][c] = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    for c in DEFECTS:
        other = torch.zeros_like(ok)
        for k in DEFECTS:
            if k != c:
                other |= info["gt_near"][k]
        info["other_near"][c] = other
    return info


def _div(a, b):
    return float(a) / float(b) if b > 0 else None


def summarize(acc: dict, n_layers: int) -> dict:
    cm = acc["cm"].astype(np.float64)
    per = {}
    for c in DEFECTS:
        tp, gtp, prp = cm[c, c], cm[c].sum(), cm[:, c].sum()
        prec, rec = _div(tp, prp), _div(tp, gtp)
        f1 = f2 = None
        if gtp > 0:                                         # 정답이 있는 클래스: 하나도 못 맞혔으면 (예측이 없어도) F = 0 — 평균에서 빠지지 않게
            f1 = 2 * tp / (2 * tp + (prp - tp) + (gtp - tp))
            f2 = 5 * tp / (5 * tp + (prp - tp) + 4 * (gtp - tp))
        fp = acc["fp_boundary"][c] + acc["fp_confusion"][c] + acc["fp_alarm"][c]
        per[ABBR[c]] = {
            "present": bool(gtp > 0), "gt_px": int(gtp), "pred_px": int(prp), "pred_over_gt": _div(prp, gtp),
            "iou": _div(tp, gtp + prp - tp), "precision": prec, "recall": rec, "f1": f1, "f2": f2,
            "precision_tol": _div(acc["pred_near"][c], acc["pred_px"][c]), "recall_tol": _div(acc["gt_near"][c], acc["gt_px"][c]),
            "fp_px": int(fp), "fp_boundary": _div(acc["fp_boundary"][c], fp), "fp_confusion": _div(acc["fp_confusion"][c], fp),
            "fp_alarm": _div(acc["fp_alarm"][c], fp),
            "gt_obj": int(acc["gt_obj"][c]), "obj_recall": _div(acc["gt_obj_hit"][c], acc["gt_obj"][c]),
            "obj_recall_any": _div(acc["gt_obj_hit_any"][c], acc["gt_obj"][c]), "obj_cover50": _div(acc["gt_obj_cover50"][c], acc["gt_obj"][c]),
            "pred_obj": int(acc["pred_obj"][c]), "false_alarm_obj_per_layer": acc["pred_obj_fa"][c] / max(1, n_layers),
            "false_alarm_obj20_per_layer": acc["pred_obj_fa20"][c] / max(1, n_layers),
            "layers_with_gt": int(acc["layers_with_gt"][c]), "layer_recall": _div(acc["layers_hit"][c], acc["layers_with_gt"][c]),
            "layer_false_alarm": _div(acc["layers_false_alarm"][c], acc["layers_without_gt"][c]),
        }
    present = [k for k, v in per.items() if v["present"]]

    def mean(key):
        vals = [per[k][key] for k in present if per[k][key] is not None]
        return float(np.mean(vals)) if vals else None
    fp_all = sum(per[k]["fp_px"] for k in per)
    mean_block = {
        "defect_miou": mean("iou"), "precision": mean("precision"), "recall": mean("recall"), "f1": mean("f1"), "f2": mean("f2"),
        "precision_tol": mean("precision_tol"), "recall_tol": mean("recall_tol"),
        "obj_recall": mean("obj_recall"), "obj_recall_any": mean("obj_recall_any"), "obj_cover50": mean("obj_cover50"),
        "layer_recall": mean("layer_recall"), "layer_false_alarm": mean("layer_false_alarm"),
        "false_alarm_obj20_per_layer": float(sum(per[k]["false_alarm_obj20_per_layer"] for k in per)),
        "false_alarm_obj_per_layer": float(sum(per[k]["false_alarm_obj_per_layer"] for k in per)),
        # 틀린 예측 화소 전체 (결함 8 클래스를 합쳐) 의 몫
        "fp_share_boundary": _div(sum(int(acc["fp_boundary"][c]) for c in DEFECTS), fp_all),
        "fp_share_confusion": _div(sum(int(acc["fp_confusion"][c]) for c in DEFECTS), fp_all),
        "fp_share_alarm": _div(sum(int(acc["fp_alarm"][c]) for c in DEFECTS), fp_all),
        "present_classes": present, "n_layers": n_layers,
    }
    return {"mean": mean_block, "per_class": per}


def fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def write_md(out: Path, report: dict) -> None:
    L = [f"# recall 쪽 채점 — {report['run']} · {report['fold']}", "",
         f"원본 해상도 · 본 적 없는 레이어 · 결함 8 클래스의 평균 (정답이 있는 클래스). 허용 오차 {report['tol_px']} 화소. `last.pt`.", ""]
    for data, block in report["data"].items():
        L += [f"## {data} ({block['n_layers']} 레이어)", "",
              "| τ | 결함 mIoU | 정밀도 | 재현율 | F1 | F2 | 정밀도 (±d) | 재현율 (±d) | 객체 재현율 | 객체 (아무 결함) | 레이어 재현율 | 레이어 거짓 경보 | 거짓 경보 객체 / 레이어 (≥20px) | 틀린 화소: 경계 · 혼동 · 경보 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for tau, s in block["taus"].items():
            m = s["mean"]
            L.append(f"| {tau} | {fmt(m['defect_miou'])} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(m['f2'])} | {fmt(m['precision_tol'])} | "
                     f"{fmt(m['recall_tol'])} | {fmt(m['obj_recall'])} | {fmt(m['obj_recall_any'])} | {fmt(m['layer_recall'])} | {fmt(m['layer_false_alarm'])} | "
                     f"{fmt(m['false_alarm_obj20_per_layer'], 1)} | {fmt(m['fp_share_boundary'], 2)} · {fmt(m['fp_share_confusion'], 2)} · {fmt(m['fp_share_alarm'], 2)} |")
        base = block["taus"].get("0") or next(iter(block["taus"].values()))
        L += ["", "τ = 0 (보정 없음) 의 클래스별:", "",
              "| 클래스 | IoU | 정밀도 | 재현율 | F2 | 예측 ÷ 정답 | 정밀도 (±d) | 재현율 (±d) | 객체 재현율 | 객체 (아무 결함) | 정답 객체 수 | 틀린 화소: 경계 · 혼동 · 경보 | 거짓 경보 객체 / 레이어 (≥20px) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in base["per_class"].items():
            L.append(f"| {k} | {fmt(v['iou'])} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['f2'])} | {fmt(v['pred_over_gt'], 2)} | {fmt(v['precision_tol'])} | "
                     f"{fmt(v['recall_tol'])} | {fmt(v['obj_recall'])} | {fmt(v['obj_recall_any'])} | {v['gt_obj']} | "
                     f"{fmt(v['fp_boundary'], 2)} · {fmt(v['fp_confusion'], 2)} · {fmt(v['fp_alarm'], 2)} | {fmt(v['false_alarm_obj20_per_layer'], 1)} |")
        L.append("")
    out.write_text("\n".join(L) + "\n")


def main():
    sj1cfg.install()
    ap = argparse.ArgumentParser(description="sj_V2 — recall 쪽 채점 (화소 · 허용 오차 · 객체 · 레이어) 과 logit 보정 τ 의 곡선")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--fold", type=str, required=True)
    ap.add_argument("--cv-fold", type=int, default=0, choices=list(range(v9cfg.CV_K)))
    ap.add_argument("--data", type=str, nargs="+", default=list(EVAL_DATA), choices=list(EVAL_DATA))
    ap.add_argument("--taus", type=float, nargs="+", default=[0.0])
    ap.add_argument("--tol-px", type=int, default=3)
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = v6cfg.run_ckpt_dir(args.run_name, args.fold) / "last.pt"
    model, _ = load_model(ckpt_path, dev)
    rj = json.loads((v6cfg.run_fig_dir(args.run_name, args.fold) / "run.json").read_text())
    seen = set(rj.get("train_samples") or [])
    logw = torch.log(torch.tensor(rj["class_weights"], device=dev).clamp(min=1e-6))[:, None, None]
    taus = list(dict.fromkeys(float(t) for t in args.taus))
    out_dir = Path(args.out) if args.out else cfg.FIGURE_DIR / "recall_report" / f"{args.run_name}__{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"run": args.run_name, "fold": args.fold, "cv_fold": args.cv_fold, "ckpt": str(ckpt_path), "tol_px": args.tol_px,
              "min_alarm_px": MIN_ALARM_PX, "class_weights": dict(zip(ABBR, rj["class_weights"])), "data": {}}
    S = args.img_size
    for data in args.data:
        keys = json.loads(v9cfg.cv_list_file(data, args.cv_fold).read_text())["val"]
        leak = [k for k in keys if k in seen]
        if leak:
            raise SystemExit(f"FATAL: {args.run_name} 가 학습에서 본 레이어가 {data} 의 fold {args.cv_fold} 검증 몫에 {len(leak)} 장 있다 — 본 적 없는 레이어의 점수가 아니다")
        by = {s.key: s for s in data_samples(data)}
        if args.max_layers:
            keys = keys[: args.max_layers]
        accs = {t: new_acc() for t in taus}
        t0 = time.time()
        with torch.no_grad():
            for i, k in enumerate(keys):
                i0, i1, gt_np = load_sample_native(by[k])
                a = torch.from_numpy(normalize_image(resize_image_uint8(i0, S))).unsqueeze(0).to(dev)
                b = torch.from_numpy(normalize_image(resize_image_uint8(i1, S))).unsqueeze(0).to(dev)
                z = F.interpolate(model(a, b).float(), size=i0.shape, mode="bilinear", align_corners=False)[0]
                gt = torch.from_numpy(gt_np.astype(np.int64)).to(dev)
                info = prepare_gt(gt, args.tol_px)
                for t in taus:
                    score_layer(accs[t], (z - t * logw).argmax(0), gt, info, args.tol_px)
                if (i + 1) % 10 == 0 or i + 1 == len(keys):
                    print(f"  {data}: {i + 1}/{len(keys)} 레이어  ({time.time() - t0:.0f}s)", flush=True)
        report["data"][data] = {"n_layers": len(keys), "taus": {f"{t:g}": summarize(accs[t], len(keys)) for t in taus}}
        for t in taus:
            m = report["data"][data]["taus"][f"{t:g}"]["mean"]
            print(f"{data} τ={t:+.2f}  mIoU {fmt(m['defect_miou'])}  P {fmt(m['precision'])}  R {fmt(m['recall'])}  F2 {fmt(m['f2'])}  "
                  f"P±d {fmt(m['precision_tol'])}  R±d {fmt(m['recall_tol'])}  객체 R {fmt(m['obj_recall'])} (아무 결함 {fmt(m['obj_recall_any'])})  "
                  f"거짓 경보 객체/레이어 {fmt(m['false_alarm_obj20_per_layer'], 1)}  틀린 화소 경계·혼동·경보 "
                  f"{fmt(m['fp_share_boundary'], 2)}·{fmt(m['fp_share_confusion'], 2)}·{fmt(m['fp_share_alarm'], 2)}", flush=True)
    (out_dir / "recall_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    write_md(out_dir / "recall_report.md", report)
    print(f"→ {out_dir}/recall_report.{{json,md}}")


if __name__ == "__main__":
    main()
