"""sj_V3 제안의 미리 거르기 — 얼린 백본의 특징만으로 "본 적 없는 공정" 의 결함을 얼마나 가르는가 (선형 탐침, 2026-12-19).

정식 실행 (2 – 6시간) 을 쓰기 전에 "더 큰 백본" · "입력의 대비를 늘리는 것" 이 특징 단계에서 차이를 내는지 몇 분짜리로 본다.
**decoder 를 학습하는 것이 아니다** — 얼린 백본의 마지막 층 토큰 (1036² → 74 × 74 토큰) 을 꺼내 저장하고, 그 위에 토큰마다의 분류기 하나만 학습한다:

    특징 = [f0, f1, f1 − f0]  (용융 직후 · 도포 직후 사진의 토큰과 그 차이 — 분할 모델의 융합과 같은 꼴)
    linear = BatchNorm → Linear(3D, 10)            mlp = BatchNorm → Linear(3D, 512) → GELU → Linear(512, 10)

학습 자료 = 기준선 J 의 fold 0 학습 레이어 259 장 (사람 GT 만 — 기존 GT 103 + HBNU 156), 평가 = 그 fold 의 본 적 없는 레이어 (HBNU 43 · 기존 GT 22).
목표 = 토큰 (14 × 14 화소) 안의 클래스 비율 (soft target), 손실 = 기준선의 클래스 가중치를 준 CE. 평가는 토큰 logit 을 1036² 로 올려 argmax 한 것을
1036² 로 줄인 라벨과 견준다 (기준선의 "1036²" 채점과 같은 틀 — 기준선 J 의 값은 그 채점의 혼동 행렬에서 같은 식으로 다시 센다).

읽는 법: 탐침끼리의 **차이** 를 본다 (탐침의 절댓값은 decoder 를 학습한 모델보다 낮다). 큰 백본의 탐침이 뚜렷이 높으면 정식 실행을 해 볼 근거이고, 같으면 접는다.
한계: fold 하나 · 탐침의 점수가 decoder 를 학습한 뒤의 점수로 그대로 옮겨 간다는 보장은 없다 (거르는 용도다).

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/backbone_probe_check_2026-12-19/backbone_probe.py
내는 것 (이 폴더): backbone_probe.json · backbone_probe.md
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from DefSeg_AM.common.data.image_utils import normalize_image, resize_image_uint8
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
RUN_J = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"
J_DIR = REPO / "experiments/segmentation/v9_staged/figures" / RUN_J / "v6/cv/f0"
S, P = 1036, 14
G = S // P
C = v6cfg.N_CLASSES_V6
ABBR = list(v6cfg.CLASS_ABBRS_V6)
CONFIGS = {                                   # 이름: (torch.hub 의 백본, 사진마다 1 – 99 백분위로 대비를 늘릴까)
    "B-reg (지금의 백본)": ("dinov2_vitb14_reg", False),
    "B (register 없음)": ("dinov2_vitb14", False),
    "L (register 없음)": ("dinov2_vitl14", False),
    "B-reg + 대비 늘림": ("dinov2_vitb14_reg", True),
    "L + 대비 늘림": ("dinov2_vitl14", True),
}


def stretch_u8(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a.astype(np.float32) - lo) / max(1.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)


def load_all():
    """→ 표본 목록 (data, key, split) · 사진 [N, 2, S, S] uint8 · 1036² 라벨 [N, S, S] int8 · 토큰의 클래스 비율 [N, C, G, G] float16 · 토큰에 라벨이 있나 [N, G, G]."""
    rj = json.loads((J_DIR / "run.json").read_text())
    seen = set(rj["train_samples"])
    meta, imgs, labs = [], [], []
    for data in ("hbnu", "legacy"):
        val = set(json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"])
        for s in data_samples(data):
            split = "val" if s.key in val else ("fit" if s.key in seen else None)
            if split is None:
                raise SystemExit(f"{s.key}: 학습에도 검증에도 없다")
            i0, i1, gt = load_sample_native(s)
            imgs.append(np.stack([resize_image_uint8(i0, S), resize_image_uint8(i1, S)]))
            lab = F.interpolate(torch.from_numpy(gt.astype(np.float32))[None, None], size=(S, S), mode="nearest")[0, 0].to(torch.int8)
            labs.append(lab)
            meta.append({"data": data, "key": s.key, "split": split, "group": s.group})
    labs = torch.stack(labs)
    frac = torch.empty(len(meta), C, G, G, dtype=torch.float16)
    has = torch.empty(len(meta), G, G, dtype=torch.bool)
    for i in range(len(meta)):
        onehot = torch.stack([(labs[i] == c).float() for c in range(C)])                # [C, S, S]
        cnt = F.avg_pool2d(onehot[None], P)[0] * (P * P)                                # [C, G, G]
        tot = cnt.sum(0)
        has[i] = tot > 0
        frac[i] = (cnt / tot.clamp(min=1)).half()
    return meta, np.stack(imgs), labs, frac, has, rj["class_weights"]


@torch.no_grad()
def extract(name: str, imgs: np.ndarray, stretch: bool, dev) -> torch.Tensor:
    bb = torch.hub.load("facebookresearch/dinov2:main", name, trust_repo=True, verbose=False).to(dev).eval()
    D, last = bb.embed_dim, len(bb.blocks) - 1
    out = torch.empty(imgs.shape[0], 2, D, G, G, dtype=torch.float16)
    for i in range(imgs.shape[0]):
        for j in range(2):
            a = stretch_u8(imgs[i, j]) if stretch else imgs[i, j]
            x = torch.from_numpy(normalize_image(a))[None].to(dev)
            f = bb.get_intermediate_layers(x, n=[last], reshape=True, return_class_token=False, norm=True)[0]
            out[i, j] = f[0].half().cpu()
    del bb
    torch.cuda.empty_cache()
    return out


def token_x(f: torch.Tensor) -> torch.Tensor:
    """[n, 2, D] (half) → [n, 3D] float."""
    f = f.float()
    return torch.cat([f[:, 0], f[:, 1], f[:, 1] - f[:, 0]], dim=1)


def make_probe(kind: str, d_in: int) -> nn.Module:
    if kind == "linear":
        return nn.Sequential(nn.BatchNorm1d(d_in), nn.Linear(d_in, C))
    return nn.Sequential(nn.BatchNorm1d(d_in), nn.Linear(d_in, 512), nn.GELU(), nn.Linear(512, C))


def train_probe(kind, feats, frac, has, train_idx, w, dev, seed, epochs=20, bs=16384, lr=1e-3):
    torch.manual_seed(seed)
    D = feats.shape[2]
    X = feats[train_idx].permute(0, 3, 4, 1, 2).reshape(-1, 2, D)                       # [n·G·G, 2, D] half (CPU)
    T = frac[train_idx].permute(0, 2, 3, 1).reshape(-1, C)
    keep = has[train_idx].reshape(-1)
    X, T = X[keep].to(dev), T[keep].to(dev)
    probe = make_probe(kind, 3 * D).to(dev)
    steps = epochs * (X.shape[0] // bs)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=dev).manual_seed(seed)
    probe.train()
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (bs,), device=dev, generator=g)
        t = T[idx].float()
        logp = F.log_softmax(probe(token_x(X[idx])), dim=1)
        wt = t * w[None]
        loss = -(wt * logp).sum() / wt.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    del X, T
    torch.cuda.empty_cache()
    return probe.eval()


@torch.no_grad()
def confusion(probe, feats, labs, idx, dev) -> np.ndarray:
    cm = torch.zeros(C * C, dtype=torch.int64, device=dev)
    D = feats.shape[2]
    for i in idx:
        x = feats[i].to(dev).permute(2, 3, 0, 1).reshape(-1, 2, D)
        z = probe(token_x(x)).reshape(G, G, C).permute(2, 0, 1)[None]
        pred = F.interpolate(z, size=(S, S), mode="bilinear", align_corners=False)[0].argmax(0)
        lab = labs[i].to(dev).long()
        ok = lab >= 0
        cm += torch.bincount(lab[ok] * C + pred[ok], minlength=C * C)
    return cm.reshape(C, C).cpu().numpy()


def scores(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)

    def iou(m, c):
        g, p, tp = m[c].sum(), m[:, c].sum(), m[c, c]
        return None if g == 0 else float(tp / (g + p - tp))
    per = {ABBR[c]: iou(cm, c) for c in range(2, C)}
    present = [v for v in per.values() if v is not None]
    m = cm.copy()                                               # IS · PS 를 한 클래스로
    m[2] += m[3]; m[:, 2] += m[:, 3]
    m = np.delete(np.delete(m, 3, 0), 3, 1)
    merged = [iou(m, c) for c in range(2, C - 1) if m[c].sum() >= 200]
    gd, pd_, both = cm[2:].sum(), cm[:, 2:].sum(), cm[2:, 2:].sum()
    return {"defect_miou": float(np.mean(present)), "per_class": per, "merged_miou": float(np.mean(merged)),
            "any_iou": float(both / (gd + pd_ - both)), "any_precision": float(both / pd_), "any_recall": float(both / gd)}


def fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    meta, imgs, labs, frac, has, cw = load_all()
    w = torch.tensor(cw, device=dev)
    print(f"레이어 {len(meta)} 장 읽음 ({time.time() - t0:.0f}s)", flush=True)
    sel = {(d, sp): [i for i, m in enumerate(meta) if m["data"] == d and m["split"] == sp] for d in ("hbnu", "legacy") for sp in ("fit", "val")}
    train_idx = sel[("hbnu", "fit")] + sel[("legacy", "fit")]
    out = {"img_size": S, "tokens": G, "n_train_layers": len(train_idx), "seeds": args.seeds, "configs": {}, "baseline_J_resized": {}}
    for data in ("hbnu", "legacy"):
        out["baseline_J_resized"][data] = scores(np.load(J_DIR / f"val-f0-{data}_resized_last/confusion_counts.npy"))
    for cname, (bb, stretch) in CONFIGS.items():
        if args.only and not any(o in cname for o in args.only):
            continue
        t1 = time.time()
        feats = extract(bb, imgs, stretch, dev)
        print(f"[{cname}] 특징 {tuple(feats.shape)} ({time.time() - t1:.0f}s)", flush=True)
        res = {"backbone": bb, "stretch": stretch, "probes": {}}
        for kind in ("linear", "mlp"):
            runs = []
            for seed in args.seeds:
                probe = train_probe(kind, feats, frac, has, train_idx, w, dev, seed)
                r = {f"{d}_{sp}": scores(confusion(probe, feats, labs, sel[(d, sp)], dev)) for d in ("hbnu", "legacy") for sp in ("val", "fit")}
                runs.append(r)
                print(f"   {kind} seed {seed}: " + "  ".join(f"{k} {r[k]['defect_miou']:.3f} (합침 {r[k]['merged_miou']:.3f} · 아무 결함 {r[k]['any_iou']:.3f})"
                                                            for k in ("hbnu_val", "legacy_val", "hbnu_fit", "legacy_fit")), flush=True)
            res["probes"][kind] = runs
        out["configs"][cname] = res
        del feats
        (HERE / "backbone_probe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    L = ["# 얼린 백본의 특징만으로 본 적 없는 공정을 얼마나 가르는가 — 선형 탐침 (2026-12-19)", "",
         "얼린 백본의 마지막 층 토큰 위에 분류기 하나만 학습했다 (decoder 없음). 학습 = fold 0 의 학습 레이어 259 장 (사람 GT), 평가 = 본 적 없는 레이어, 1036² 의 틀.",
         f"값은 seed {args.seeds} 의 평균 (괄호 = 두 seed 가 평균에서 벗어난 폭). **탐침끼리의 차이를 본다** — 맨 윗줄은 decoder 를 학습한 기준선 J 의 같은 틀 값이다.", ""]
    for data, title in (("hbnu", "HBNU 의 본 적 없는 43 장"), ("legacy", "기존 GT 의 본 적 없는 22 장")):
        L += [f"## {title}", "", "| 특징 | 탐침 | 결함 mIoU | IS · PS 합침 | 아무 결함 IoU | " + " | ".join(ABBR[2:]) + " | 학습한 레이어의 결함 mIoU |",
              "|---|---|---|---|---|" + "---|" * 8 + "---|"]
        b = out["baseline_J_resized"][data]
        L.append(f"| 기준선 J (decoder 학습) | — | {fmt(b['defect_miou'])} | {fmt(b['merged_miou'])} | {fmt(b['any_iou'])} | "
                 + " | ".join(fmt(b["per_class"][a]) for a in ABBR[2:]) + " | |")
        for cname, res in out["configs"].items():
            for kind, runs in res["probes"].items():
                v = [r[f"{data}_val"] for r in runs]
                f = [r[f"{data}_fit"]["defect_miou"] for r in runs]

                def avg(key):
                    xs = [x[key] for x in v]
                    return f"{np.mean(xs):.3f} (±{(max(xs) - min(xs)) / 2:.3f})"
                pc = []
                for a in ABBR[2:]:
                    xs = [x["per_class"][a] for x in v if x["per_class"][a] is not None]
                    pc.append(fmt(float(np.mean(xs))) if xs else "—")
                L.append(f"| {cname} | {kind} | {avg('defect_miou')} | {avg('merged_miou')} | {avg('any_iou')} | " + " | ".join(pc) + f" | {np.mean(f):.3f} |")
        L.append("")
    (HERE / "backbone_probe.md").write_text("\n".join(L) + "\n")
    print(f"→ {HERE}/backbone_probe.{{json,md}}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
