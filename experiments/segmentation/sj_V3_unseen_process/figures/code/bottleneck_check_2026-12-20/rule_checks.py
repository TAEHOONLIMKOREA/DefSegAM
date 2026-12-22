"""sj_V3 — 기준선 J 의 예측에 **학습 없는 규칙 둘** 을 걸어 본다 (2026-12-20, 추론만 — J 를 다시 학습하지 않는다).

error_budget.md · class_appearance.md 에서 나온 두 물음을 잰다.

1. **OM — "그 레이어의 정상 부품보다 어두운 곳"** : OM 은 용융 직후 사진에서 같은 레이어의 Printed 보다 어둡다 (학습 51 장 가운데 48 · 검증 18 장 전부).
   그런데 J 는 본 적 없는 공정의 OM 을 76% Printed 라 한다. 사진만으로 만드는 규칙이 얼마나 가는가:
       부품 영역 R = J 가 Printed · OM 이라 한 화소 (oracle 판: 정답이 Printed · OM 인 화소)
       점수 = (용융 직후 사진을 9 화소 상자로 흐린 것) − (R 안의 중앙값)        OM = R 가운데 점수 < −t
   t 는 **학습 레이어 (HBNU 156 장) 에서** OM 의 IoU 가 가장 높은 값으로 고르고 검증 43 장에 건다 (검증으로 고르지 않는다).
2. **RS — 가로로 잇기** : J 는 RS 의 띠를 줄 단위로는 83% 찾는데 화소 재현율은 0.30 이다 (정답은 판을 가로지르는 띠, 예측은 토막).
   예측한 RS 를 가로로 k 화소까지 이어 붙인다 (닫기 연산 — Powder 라 한 화소만 RS 로 바꾼다). k 도 학습 레이어에서 고른다.

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/rule_checks.py
내는 것 (이 폴더): rule_checks.json · rule_checks.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gap_check_2026-12-19"))
from gap_check import RUN_J, logits_whole  # noqa: E402

from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples  # noqa: E402

POW, PRT, RS, SE, OM = 0, 1, 4, 6, 8
T_GRID = (4, 6, 8, 10, 12, 15, 18, 22, 26, 30, 36, 44)
K_GRID = (0, 15, 31, 61, 121, 241, 481)
BLUR = 9


def prf(tp, fp, fn):
    return {"iou": tp / max(1, tp + fp + fn), "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}


def close_h(mask: torch.Tensor, k: int) -> torch.Tensor:
    """가로 k 화소의 닫기 (팽창 → 침식). mask [H, W] bool."""
    if k <= 1:
        return mask
    x = mask[None, None].float()
    d = F.max_pool2d(x, (1, k), stride=1, padding=(0, k // 2))
    e = -F.max_pool2d(-d, (1, k), stride=1, padding=(0, k // 2))
    return e[0, 0] > 0.5


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.18)      # 정식 학습과 같은 GPU 를 쓴다 — 넘치면 이쪽이 멈추게 (약 5.9 GB)
    t0 = time.time()
    ckpt = v6cfg.run_ckpt_dir(RUN_J, "f0") / "last.pt"
    model, _ = load_model(ckpt, dev)
    S = v6cfg.IMG_SIZE
    acc = {}          # (data, split) → 집계

    def bucket(data, split):
        return acc.setdefault((data, split), {
            "n": 0, "om_base": np.zeros(3, np.int64), "rs_k": {k: np.zeros(3, np.int64) for k in K_GRID},
            "om_rule": {(r, t, m): np.zeros(3, np.int64) for r in ("pred", "oracle") for t in T_GRID for m in ("rule", "union")}})

    for data in ("hbnu", "legacy"):
        val = set(json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"])
        samples = data_samples(data)
        if data == "legacy":
            samples = [s for s in samples if s.key in val]          # 기존 GT 는 검증 몫만 (RS 의 규칙)
        for n, s in enumerate(samples):
            i0, i1, gt = load_sample_native(s)
            split = "val" if s.key in val else "fit"
            b = bucket(data, split)
            b["n"] += 1
            g = torch.from_numpy(gt.astype(np.int64)).to(dev)
            ok = g >= 0
            pred = logits_whole(model, i0, i1, S, dev).argmax(0)

            def cnt(p, c):
                return np.array([int((p & (g == c) & ok).sum()), int((p & (g != c) & ok).sum()), int((~p & (g == c) & ok).sum())])

            # ── RS: 가로로 잇기 ──
            rs = pred == RS
            for k in K_GRID:
                p = rs | (close_h(rs, k) & (pred == POW))
                b["rs_k"][k] += cnt(p, RS)
            # ── OM: 그 레이어의 부품보다 어두운 곳 ──
            b["om_base"] += cnt(pred == OM, OM)
            x = torch.from_numpy(i0.astype(np.float32)).to(dev)
            xb = F.avg_pool2d(x[None, None], BLUR, stride=1, padding=BLUR // 2, count_include_pad=False)[0, 0]
            for rname, R in (("pred", (pred == PRT) | (pred == OM)), ("oracle", ((g == PRT) | (g == OM)))):
                if int(R.sum()) < 200:
                    for t in T_GRID:
                        b["om_rule"][(rname, t, "rule")] += cnt(torch.zeros_like(R), OM)
                        b["om_rule"][(rname, t, "union")] += cnt(pred == OM, OM)
                    continue
                med = x[R].median()
                score = xb - med
                for t in T_GRID:
                    rule = R & (score < -t)
                    b["om_rule"][(rname, t, "rule")] += cnt(rule, OM)
                    b["om_rule"][(rname, t, "union")] += cnt(rule | (pred == OM), OM)
            if (n + 1) % 40 == 0:
                print(f"  {data}: {n + 1}/{len(samples)}  ({time.time() - t0:.0f}s)", flush=True)

    out = {"run": RUN_J, "blur": BLUR, "t_grid": list(T_GRID), "k_grid": list(K_GRID), "sets": {}}
    for (data, split), b in acc.items():
        out["sets"][f"{data}_{split}"] = {
            "n_layers": b["n"], "om_base": prf(*b["om_base"]), "rs": {str(k): prf(*v) for k, v in b["rs_k"].items()},
            "om_rule": {f"{r}|{t}|{m}": prf(*v) for (r, t, m), v in b["om_rule"].items()}}
    fit, val, leg = out["sets"]["hbnu_fit"], out["sets"]["hbnu_val"], out["sets"]["legacy_val"]
    pick = {}
    for r in ("pred", "oracle"):
        for m in ("rule", "union"):
            t = max(T_GRID, key=lambda t: fit["om_rule"][f"{r}|{t}|{m}"]["iou"])
            pick[f"{r}|{m}"] = t
    k_pick = max(K_GRID, key=lambda k: fit["rs"][str(k)]["iou"])
    out["picked_on_fit"] = {"om_t": pick, "rs_k": k_pick}
    (HERE / "rule_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    f3 = lambda d: f"{d['iou']:.3f} ({d['precision']:.2f} · {d['recall']:.2f})"
    md = ["# 기준선 J 의 예측에 학습 없는 규칙 둘을 걸어 본 것 (2026-12-20)", "",
          "기준선 J (fold 0) 의 예측 (원본 해상도) 에 규칙을 건다. 값은 IoU (정밀도 · 재현율), 화소를 합쳐 센다. **문턱은 학습 레이어에서 고르고 검증에 건다.** 스크립트 `rule_checks.py`.", "",
          "## 1. OM — 그 레이어의 부품 (중앙값) 보다 어두운 곳", "",
          f"점수 = 용융 직후 사진 ({BLUR} 화소 상자로 흐림) − 부품 영역의 중앙값, OM = 부품 영역 가운데 점수 < −t.", "",
          "| 부품 영역 | 쓰는 법 | 고른 t | HBNU 학습 156 장 | **HBNU 검증 43 장 (본 적 없는 공정)** |", "|---|---|---|---|---|",
          f"| — | J 의 OM 그대로 | — | {f3(fit['om_base'])} | **{f3(val['om_base'])}** |"]
    for r, rn in (("pred", "J 가 Printed · OM 이라 한 곳"), ("oracle", "정답의 Printed · OM (oracle)")):
        for m, mn in (("rule", "규칙만"), ("union", "규칙 ∪ J 의 OM")):
            t = pick[f"{r}|{m}"]
            md.append(f"| {rn} | {mn} | {t} | {f3(fit['om_rule'][f'{r}|{t}|{m}'])} | **{f3(val['om_rule'][f'{r}|{t}|{m}'])}** |")
    md += ["", "검증에서 t 를 훑은 것 (J 의 부품 영역 · 규칙만) — 고른 값이 한쪽 끝이 아닌지 본다:", "",
           "| t | " + " | ".join(str(t) for t in T_GRID) + " |", "|---|" + "---|" * len(T_GRID),
           "| 학습 IoU | " + " | ".join(f"{fit['om_rule'][f'pred|{t}|rule']['iou']:.2f}" for t in T_GRID) + " |",
           "| 검증 IoU | " + " | ".join(f"{val['om_rule'][f'pred|{t}|rule']['iou']:.2f}" for t in T_GRID) + " |", "",
           "## 2. RS — 예측한 RS 를 가로로 k 화소까지 잇기", "",
           "| k | " + " | ".join(str(k) for k in K_GRID) + " |", "|---|" + "---|" * len(K_GRID),
           "| HBNU 학습 156 장 | " + " | ".join(f3(fit["rs"][str(k)]) for k in K_GRID) + " |",
           "| **HBNU 검증 43 장** | " + " | ".join(f3(val["rs"][str(k)]) for k in K_GRID) + " |",
           "| 기존 GT 검증 22 장 | " + " | ".join(f3(leg["rs"][str(k)]) for k in K_GRID) + " |", "",
           f"학습 레이어에서 고른 k = {k_pick}.", ""]
    (HERE / "rule_checks.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
