"""sj_V3 — 다시 학습하지 않는 공정 보정: 기준선 J 의 logit 에 공정마다 작은 보정 (bias · affine) 만 맞춘다 (2026-12-20).

D (그 공정의 앞 레이어 14 장을 넣고 처음부터 다시 학습) · F (J 에서 이어 짧게 추가 학습) 의 가장 싼 쪽 끝이다:
모델은 기준선 J 그대로 두고, 그 공정의 라벨 있는 앞 레이어 (보정 레이어) 에서 `z' = W z + b` 의 W · b 만 맞춘 뒤 같은 공정의 남은 레이어에 건다.

    none            J 그대로
    bias            z + b (10 개). 보정 레이어에 200 화소 넘게 있는 클래스의 b 만 맞춘다 (없는 클래스는 0 — 없다고 배우지 않게)
    affine          (I + Δ) z + b. 같은 제약 (없는 클래스의 행 · 열은 0)
    pooled bias     공정을 가리지 않고 보정 레이어 14 장 전부로 b 하나 — 대조 (그 공정의 것이어야 하는가)
    oracle …        보정 레이어가 아니라 채점할 레이어 자신에서 맞춘 것 — 이 방식이 낼 수 있는 위쪽 끝 (성능이 아니다)
손실 = J 의 학습과 같은 클래스 가중 CE + λ·(‖b‖² + ‖Δ‖²). λ 는 고르지 않고 셋을 다 적는다.

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/round_results_2026-12-20/logit_calib.py
내는 것 (이 폴더): logit_calib.{json,md}.  추론만 (GPU 한 대 · 몇 분) — 맞추는 것은 공정마다 숫자 10 – 110 개다.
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
from gap_check import C, logits_whole  # noqa: E402
from robust_metrics import scores  # noqa: E402

from DefSeg_AM.experiments.segmentation.sj_V1_soma import config_sjv1 as sj1cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model  # noqa: E402
from DefSeg_AM.experiments.segmentation.sj_V3_unseen_process import config_sjv3 as cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples  # noqa: E402

J_RUN = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"
ABBR = ["Powder", "Printed", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
LAMBDAS = (1e-3, 1e-2, 1e-1)
MIN_PX = 200          # 보정 레이어에 이만큼은 있어야 그 클래스의 보정을 맞춘다
MAX_PX = 1_000_000    # 맞출 때 쓰는 화소 (공정마다 — 무작위)


def sample_px(z_list, g_list, rng):
    """보정 화소를 무작위로 MAX_PX 개 뽑는다 (클래스의 몫은 그 레이어의 것 그대로 — 학습의 손실과 같은 저울). → (N, C) logit · (N,) 라벨 · 클래스별 화소 수.
    (처음에는 클래스마다 같은 수를 뽑았다 — 드문 결함 쪽으로 크게 밀려 넘치게 칠했다: `logit_calib_balanced_sampling.{md,json}`.)"""
    z = torch.cat([a.permute(1, 2, 0).reshape(-1, C) for a in z_list]).float()
    g = torch.cat([a.reshape(-1) for a in g_list])
    ok = g >= 0
    z, g = z[ok], g[ok]
    counts = torch.bincount(g, minlength=C)
    if len(g) > MAX_PX:
        i = torch.from_numpy(rng.choice(len(g), MAX_PX, replace=False)).to(g.device)
        z, g = z[i], g[i]
    return z, g, counts


def fit(z, g, counts, w, lam, affine):
    """z' = (I + Δ) z + b 를 가중 CE + λ·(‖b‖² + ‖Δ‖²) 로 맞춘다. 없는 클래스의 b · Δ 의 행 · 열은 0 으로 묶는다."""
    m = (counts >= MIN_PX).float()
    b = torch.zeros(C, device=z.device, requires_grad=True)
    d = torch.zeros(C, C, device=z.device, requires_grad=True)
    params = [b, d] if affine else [b]
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
    mm = m[:, None] * m[None, :]

    def closure():
        opt.zero_grad()
        zz = z + b * m
        if affine:
            zz = zz + z @ (d * mm).T
        loss = F.cross_entropy(zz, g, weight=w) + lam * ((b * m).pow(2).sum() + ((d * mm).pow(2).sum() if affine else 0.0))
        loss.backward()
        return loss
    opt.step(closure)
    return (b * m).detach(), ((d * mm).detach() if affine else None)


def apply(z, b, d):
    """z: (C, H, W) → 보정한 예측 (H, W)."""
    zz = z.float() + b[:, None, None]
    if d is not None:
        zz = zz + torch.einsum("ck,khw->chw", d, z.float())
    return zz.argmax(0)


def cm_of(pred, gt):
    ok = gt >= 0
    return torch.bincount(gt[ok] * C + pred[ok], minlength=C * C).reshape(C, C).cpu().numpy().astype(np.int64)


@torch.no_grad()
def collect(model, keys, by, dev):
    out = {}
    for k in keys:
        i0, i1, gt = load_sample_native(by[k])
        z = logits_whole(model, i0, i1, v6cfg.IMG_SIZE, dev)
        out[k] = (z.half().cpu(), torch.from_numpy(gt.astype(np.int64)))
    return out


def main():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.22)
    cfg.register_calib_fold()
    sj1cfg.install()
    model, _ = load_model(v6cfg.run_ckpt_dir(J_RUN, "f0") / "last.pt", dev)
    rj = json.loads((v6cfg.run_fig_dir(J_RUN, "f0") / "run.json").read_text())
    w = torch.tensor(rj["class_weights"], device=dev, dtype=torch.float32)
    sp = json.loads(cfg.CALIB_SPLIT.read_text())
    by = {s.key: s for s in data_samples("hbnu")}
    calib_keys, seen_keys, ctrl_keys = sp["moved_to_train"], sp["subsets"]["hbnu-seenproc"], sp["subsets"]["hbnu-unseenproc"]
    t0 = time.time()
    data = collect(model, calib_keys + seen_keys + ctrl_keys, by, dev)
    del model
    torch.cuda.empty_cache()
    print(f"[logit-calib] {len(data)} 장의 logit ({time.time() - t0:.0f}s)", flush=True)
    procs = sorted({by[k].group for k in seen_keys})
    rng = np.random.default_rng(0)

    def px(keys):
        return sample_px([data[k][0].to(dev) for k in keys], [data[k][1].to(dev) for k in keys], rng)

    def score_keys(keys, tf_of):
        """tf_of(공정) → (b, Δ) 또는 None. 레이어별 혼동 행렬의 합과 공정별 합."""
        tot, per = np.zeros((C, C), np.int64), {}
        for k in keys:
            z, gt = data[k][0].to(dev), data[k][1].to(dev)
            tf = tf_of(by[k].group)
            pred = z.float().argmax(0) if tf is None else apply(z, *tf)
            cm = cm_of(pred, gt)
            tot += cm
            per[by[k].group] = per.get(by[k].group, 0) + cm
        return tot, per

    variants = {"none": lambda g: None}
    fitted = {}
    with torch.enable_grad():
        pooled = px(calib_keys)
        for lam in LAMBDAS:
            for affine in (False, True):
                kind = "affine" if affine else "bias"
                tfs = {}
                for p in procs:
                    ck = [k for k in calib_keys if by[k].group == p]
                    z, g, counts = px(ck)
                    tfs[p] = fit(z, g, counts, w, lam, affine)
                fitted[f"{kind} λ={lam:g}"] = tfs
                variants[f"{kind} λ={lam:g}"] = (lambda g, t=tfs: t.get(g))
                orc = {}
                for p in procs:
                    tk = [k for k in seen_keys if by[k].group == p]
                    z, g, counts = px(tk)
                    orc[p] = fit(z, g, counts, w, lam, affine)
                variants[f"oracle {kind} λ={lam:g}"] = (lambda g, t=orc: t.get(g))
            pb = fit(*pooled, w, lam, False)
            variants[f"pooled bias λ={lam:g}"] = (lambda g, t=pb: t)
    print(f"[logit-calib] 보정 {len(variants) - 1} 가지를 맞췄다 ({time.time() - t0:.0f}s)", flush=True)

    out = {"run": J_RUN, "lambdas": list(LAMBDAS), "min_px": MIN_PX, "n": {"calib": len(calib_keys), "seenproc": len(seen_keys), "control": len(ctrl_keys)}, "variants": {}}
    base_per = None
    with torch.no_grad():
        for name, tf_of in variants.items():
            tot, per = score_keys(seen_keys, tf_of)
            s = scores(tot)
            rec = {"seenproc": {**s, "per_class": {ABBR[c]: (float(tot[c, c] / (tot[c].sum() + tot[:, c].sum() - tot[c, c])) if tot[c].sum() > 0 else None) for c in range(2, C)}},
                   "per_process": {p: scores(per[p])["defect_miou"] for p in procs}}
            if name == "none":
                base_per = rec["per_process"]
            rec["processes_better"] = sum(1 for p in procs if rec["per_process"][p] > base_per[p] + 1e-9)
            if name == "none" or name.startswith("pooled"):
                ct, _ = score_keys(ctrl_keys, tf_of)
                rec["control"] = scores(ct)
            out["variants"][name] = rec
            print(f"  {name:26s} 결함 mIoU {s['defect_miou']:.3f}  합침 {s['merged_miou']:.3f}  아무 결함 {s['any_iou']:.3f}  오른 공정 {rec['processes_better']} / {len(procs)}", flush=True)
    out["bias_values"] = {name: {p: [round(float(v), 3) for v in tf[0].cpu()] for p, tf in tfs.items()} for name, tfs in fitted.items() if name.startswith("bias")}
    (HERE / "logit_calib.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    L = ["# 다시 학습하지 않는 공정 보정 — 기준선 J 의 logit 에 공정마다 bias · affine 만 맞춘 것 (2026-12-20)", "",
         f"모델은 기준선 J 그대로다. 그 공정의 앞 레이어 ({len(calib_keys)} 장 — D 가 학습으로 옮긴 것과 같은 레이어) 에서 `z' = (I + Δ) z + b` 만 맞추고 같은 공정의 남은 {len(seen_keys)} 장에서 채점했다 (원본 해상도).",
         "`oracle` 은 채점할 레이어 자신에서 맞춘 것 — 이 방식의 위쪽 끝이지 성능이 아니다. `pooled` 는 공정을 가리지 않고 14 장 전부로 b 하나. 스크립트 `logit_calib.py`.", "",
         "| 보정 | 결함 mIoU | IS · PS 합침 | 아무 결함 IoU | 오른 공정 | " + " | ".join(ABBR[2:]) + " | 대조 6 장 |", "|---|---|---|---|---|" + "---|" * 9]
    for name, r in out["variants"].items():
        s = r["seenproc"]
        L.append(f"| {name} | {s['defect_miou']:.3f} | {s['merged_miou']:.3f} | {s['any_iou']:.3f} | {r['processes_better']} / {len(procs)} | "
                 + " | ".join("—" if s["per_class"][a] is None else f"{s['per_class'][a]:.2f}" for a in ABBR[2:]) + f" | {'—' if 'control' not in r else format(r['control']['defect_miou'], '.3f')} |")
    L += ["", "## 공정마다의 결함 mIoU", "", "| 보정 | " + " | ".join(procs) + " |", "|---|" + "---|" * len(procs)]
    for name, r in out["variants"].items():
        L.append(f"| {name} | " + " | ".join(f"{r['per_process'][p]:.3f}" for p in procs) + " |")
    (HERE / "logit_calib.md").write_text("\n".join(L) + "\n")
    print(f"[logit-calib] 끝 ({time.time() - t0:.0f}s) → {HERE / 'logit_calib.md'}")


if __name__ == "__main__":
    main()
