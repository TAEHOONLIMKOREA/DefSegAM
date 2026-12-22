"""sj_V3 제안의 근거 — 기준선 J 가 "본 적 없는 공정" 에서 어디서 점수를 잃는가 (2026-12-19, 학습 없음 · 추론만).

기준선 J (얼린 `dinov2_vitb14_reg` + DPT decoder · 가중 CE · fold 0 · seed 42 — 사람 GT 259 장을 학습한 모델) 의 `last.pt` 하나로 두 가지를 잰다.

1. **학습한 레이어 (fit) 와 본 적 없는 레이어 (val) 의 차이** — 클래스마다. fit 이 높고 val 이 낮으면 "배우긴 했는데 다른 공정으로 옮겨 가지 않는" 것이고,
   fit 도 낮으면 모델이 그 클래스를 아예 그리지 못하는 것이다 (해상도 · 표현력).
2. **넣는 방법만 바꾼 예측** — 다시 학습하지 않고 검증 레이어에서:
       base     1036² 로 줄여 한 번 (채점과 같은 방식 — 기준선의 점수가 다시 나와야 한다)
       flip4    좌우 · 상하 뒤집은 네 장의 확률 평균 (리코팅 축은 바뀌지 않는다)
       big      1568² 로 넣는다 (토큰 74² → 112² — decoder 가 짝수 개의 토큰을 요구한다. 학습 때와 객체의 크기가 1.5 배 다르다)
       ms       base 와 big 의 확률 평균
       tile     원본을 2 × 2 로 겹쳐 자른 조각 (변의 0.6) 을 각각 1036² 로 넣어 이어 붙인다 (HBNU 는 거의 원본 화소 그대로 본다)
       tile+base  tile 과 base 의 확률 평균 (조각의 세밀함 + 전체의 문맥)
   오르면 "해상도 · 넣는 방법" 이 걸림돌이라는 뜻이고, 그대로면 그쪽이 아니다. **학습 때 보지 않은 크기로 넣는 것이라 내리는 쪽은 증거가 약하다.**

채점은 sj_V2 의 재현율 보고서와 같은 함수다 (원본 해상도 · 라벨이 있는 화소 · 결함 8 클래스). 레이어마다의 혼동 행렬 (base) 과 사진의 밝기도 적어 둔다.

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/gap_check_2026-12-19/gap_check.py

내는 것 (이 폴더): gap_check.json · gap_check.md
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from DefSeg_AM.common.data.image_utils import normalize_image, resize_image_uint8
from DefSeg_AM.experiments.segmentation.sj_V1_soma import config_sjv1 as sj1cfg
from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model
from DefSeg_AM.experiments.segmentation.sj_V2_imbalance.inference.recall_report import new_acc, prepare_gt, score_layer, summarize
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

HERE = Path(__file__).resolve().parent
RUN_J = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"
C = v6cfg.N_CLASSES_V6
ABBR = list(v6cfg.CLASS_ABBRS_V6)
VARIANTS = ("base", "flip4", "big", "ms", "tile", "tile+base")
TOL = 3


@torch.no_grad()
def logits_whole(model, i0, i1, S, dev):
    """원본 한 쌍 (uint8 [H, W]) → S² 로 줄여 넣고 logit 을 원본 크기로 올린 것 [C, H, W]."""
    a = torch.from_numpy(normalize_image(resize_image_uint8(np.ascontiguousarray(i0), S))).unsqueeze(0).to(dev)
    b = torch.from_numpy(normalize_image(resize_image_uint8(np.ascontiguousarray(i1), S))).unsqueeze(0).to(dev)
    return F.interpolate(model(a, b).float(), size=i0.shape, mode="bilinear", align_corners=False)[0]


@torch.no_grad()
def probs_flip4(model, i0, i1, S, dev):
    acc = 0
    for lr in (False, True):
        for ud in (False, True):
            x0, x1 = i0, i1
            if lr:
                x0, x1 = x0[:, ::-1], x1[:, ::-1]
            if ud:
                x0, x1 = x0[::-1], x1[::-1]
            p = logits_whole(model, x0, x1, S, dev).softmax(0)
            if ud:
                p = p.flip(1)
            if lr:
                p = p.flip(2)
            acc = acc + p
    return acc / 4


@torch.no_grad()
def probs_tiles(model, i0, i1, S, dev, frac=0.6, n=2):
    H, W = i0.shape
    th, tw = int(round(H * frac)), int(round(W * frac))
    ys = np.linspace(0, H - th, n).round().astype(int)
    xs = np.linspace(0, W - tw, n).round().astype(int)
    acc = torch.zeros(C, H, W, device=dev)
    cnt = torch.zeros(1, H, W, device=dev)
    for y in ys:
        for x in xs:
            z = logits_whole(model, i0[y:y + th, x:x + tw], i1[y:y + th, x:x + tw], S, dev)
            acc[:, y:y + th, x:x + tw] += z.softmax(0)
            cnt[:, y:y + th, x:x + tw] += 1
    return acc / cnt


def fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def main():
    sj1cfg.install()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default=RUN_J)
    ap.add_argument("--fold", default="f0")
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--big", type=int, default=1568)
    ap.add_argument("--max-layers", type=int, default=None, help="스모크용")
    ap.add_argument("--skip-fit", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    model, _ = load_model(v6cfg.run_ckpt_dir(args.run_name, args.fold) / "last.pt", dev)
    rj = json.loads((v6cfg.run_fig_dir(args.run_name, args.fold) / "run.json").read_text())
    seen = set(rj["train_samples"])
    S, SB = args.img_size, args.big
    out = {"run": args.run_name, "fold": args.fold, "img_size": S, "big": SB, "tol_px": TOL, "variants": list(VARIANTS), "data": {}}
    big_ok = True

    for data in ("hbnu", "legacy"):
        by = {s.key: s for s in data_samples(data)}
        val_keys = json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"]
        assert not (set(val_keys) & seen)
        fit_keys = sorted(k for k in by if k in seen)
        block = {"n_val": len(val_keys), "n_fit": len(fit_keys), "layers": {}}
        for split, keys, variants in (("val", val_keys, VARIANTS), ("fit", fit_keys, ("base",))):
            if split == "fit" and args.skip_fit:
                continue
            if args.max_layers:
                keys = keys[: args.max_layers]
            accs = {v: new_acc() for v in variants}
            t0 = time.time()
            for i, k in enumerate(keys):
                i0, i1, gt_np = load_sample_native(by[k])
                gt = torch.from_numpy(gt_np.astype(np.int64)).to(dev)
                info = prepare_gt(gt, TOL)
                z = logits_whole(model, i0, i1, S, dev)
                pred = z.argmax(0)
                score_layer(accs["base"], pred, gt, info, TOL)
                ok = gt >= 0
                cm = torch.bincount(gt[ok] * C + pred[ok], minlength=C * C).reshape(C, C).cpu().numpy()
                block["layers"][k] = {"split": split, "group": by[k].group, "hw": list(i0.shape),
                                      "median0": float(np.median(i0)), "median1": float(np.median(i1)),
                                      "p10_0": float(np.percentile(i0, 10)), "p90_0": float(np.percentile(i0, 90)),
                                      "cm": cm.tolist()}
                if len(variants) > 1:
                    p = z.softmax(0)
                    score_layer(accs["flip4"], probs_flip4(model, i0, i1, S, dev).argmax(0), gt, info, TOL)
                    if big_ok:
                        try:
                            pb = logits_whole(model, i0, i1, SB, dev).softmax(0)
                            score_layer(accs["big"], pb.argmax(0), gt, info, TOL)
                            score_layer(accs["ms"], (p + pb).argmax(0), gt, info, TOL)
                            del pb
                        except torch.OutOfMemoryError:
                            big_ok = False
                            torch.cuda.empty_cache()
                            print(f"  {SB}² 은 메모리가 모자라 건너뛴다", flush=True)
                    pt = probs_tiles(model, i0, i1, S, dev)
                    score_layer(accs["tile"], pt.argmax(0), gt, info, TOL)
                    score_layer(accs["tile+base"], (p + pt).argmax(0), gt, info, TOL)
                    del pt, p
                if (i + 1) % 10 == 0 or i + 1 == len(keys):
                    print(f"  {data} {split}: {i + 1}/{len(keys)}  ({time.time() - t0:.0f}s)", flush=True)
            block[split] = {v: summarize(accs[v], len(keys)) for v in variants if big_ok or v not in ("big", "ms")}
            for v, s in block[split].items():
                m = s["mean"]
                print(f"{data} {split} {v:10s} mIoU {fmt(m['defect_miou'])}  P {fmt(m['precision'], 2)}  R {fmt(m['recall'], 2)}  "
                      + "  ".join(f"{a} {fmt(c['iou'], 2)}" for a, c in s["per_class"].items()), flush=True)
        out["data"][data] = block
        (HERE / "gap_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    # ── 표 ──
    L = ["# 기준선 J 는 본 적 없는 공정에서 어디서 점수를 잃는가 — 학습 없는 점검 (2026-12-19)", "",
         f"모델: `{args.run_name}` 의 fold 0 `last.pt` (얼린 백본 · 가중 CE · 사람 GT 259 장 학습). 원본 해상도 · 결함 8 클래스. 스크립트 `gap_check.py`.", ""]
    for data, title in (("hbnu", "HBNU"), ("legacy", "기존 GT")):
        b = out["data"][data]
        if "fit" in b:
            L += [f"## {title} — 학습한 레이어 ({b['n_fit']} 장) 와 본 적 없는 레이어 ({b['n_val']} 장)", "",
                  "| 클래스 | 학습한 레이어 IoU | 본 적 없는 레이어 IoU | 차이 | 본 적 없는 쪽: 정답 화소 · 있는 장 | 정밀도 · 재현율 (본 적 없는 쪽) | 재현율 ±3 화소 |",
                  "|---|---|---|---|---|---|---|"]
            fit, val = b["fit"]["base"]["per_class"], b["val"]["base"]["per_class"]
            for a in fit:
                f, v = fit[a], val[a]
                gap = None if (f["iou"] is None or v["iou"] is None) else v["iou"] - f["iou"]
                L.append(f"| {a} | {fmt(f['iou'])} | {fmt(v['iou'])} | {'—' if gap is None else f'{gap:+.3f}'} | {v['gt_px']:,} · {v['layers_with_gt']} | "
                         f"{fmt(v['precision'], 2)} · {fmt(v['recall'], 2)} | {fmt(v['recall_tol'], 2)} |")
            L += [f"| **결함 mIoU** | **{fmt(b['fit']['base']['mean']['defect_miou'])}** | **{fmt(b['val']['base']['mean']['defect_miou'])}** | | | "
                  f"{fmt(b['val']['base']['mean']['precision'], 2)} · {fmt(b['val']['base']['mean']['recall'], 2)} | |", ""]
        L += [f"## {title} — 넣는 방법만 바꾼 예측 (본 적 없는 {b['n_val']} 장, 다시 학습하지 않음)", "",
              "| 방법 | 결함 mIoU | " + " | ".join(ABBR[2:]) + " | 정밀도 | 재현율 | 헛짚은 객체 / 장 |", "|---|---|" + "---|" * 8 + "---|---|---|"]
        for v, s in b["val"].items():
            m = s["mean"]
            L.append(f"| {v} | {fmt(m['defect_miou'])} | " + " | ".join(fmt(s["per_class"][a]["iou"]) for a in ABBR[2:])
                     + f" | {fmt(m['precision'], 2)} | {fmt(m['recall'], 2)} | {fmt(m['false_alarm_obj20_per_layer'], 0)} |")
        L.append("")
    (HERE / "gap_check.md").write_text("\n".join(L) + "\n")
    print(f"→ {HERE}/gap_check.{{json,md}}")


if __name__ == "__main__":
    main()
