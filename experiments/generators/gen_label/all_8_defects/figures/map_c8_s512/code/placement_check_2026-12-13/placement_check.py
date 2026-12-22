"""진짜 맵과 만든 맵의 "놓이는 방식" 을 잰다 — 양이 아니라 배치의 규칙성 (짧은 점검 — 저장소 코드가 아니다).

잰 것:
  A. 진짜 맵에서 한 결함의 양이 레이어마다 얼마나 다른가 (스위치 on/off 가 감추는 폭)
  B. 조각의 구조 — 조각 수 · 가장 큰 조각이 차지하는 몫
  C. SE · OM 이 부품들에 고르게 놓이는가 — 결함이 있는 부품의 비율 · 부품 안에서의 쪽 (방향) 이 부품끼리 같은가
  D. 긴 RS 줄의 개수
  E. 같은 배치에서 만든 양과 진짜 양의 상관

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from DefSeg_AM.experiments.generators.gen_labelmap_c8 import config_labelmap_c8 as cfg
from DefSeg_AM.experiments.generators.gen_labelmap_c8.data.label_pool import LabelPool
from DefSeg_AM.experiments.generators.gen_labelmap_c8.data.maps import make_coords, to_targets
from DefSeg_AM.experiments.generators.gen_labelmap_c8.models.diffusion import Diffusion, decode, sample_maps
from DefSeg_AM.experiments.generators.gen_labelmap_c8.models.unet import build_unet

RUN = "map_c8_s512"
OUT = Path(__file__).resolve().parent
device = torch.device("cuda")
ck = torch.load(cfg.ckpt_dir(RUN) / "last.pt", map_location="cpu", weights_only=False)
conf = ck["config"]
pool = LabelPool(holdout="f0", sources=conf.get("sources", list(cfg.DATA_NAMES)), dscnn_classes=conf.get("dscnn_classes"))
coords = make_coords(cfg.MAP_SIZE, device)
diff = Diffusion(cfg.T_STEPS, device)
AB = list(cfg.GEN_ABBRS)
K = cfg.MIN_SWITCH_CELLS
S8 = np.ones((3, 3), bool)
MIN_PART = 40          # 이보다 작은 부품은 세지 않는다 (512² 의 칸)
MIN_DEF = 3            # 부품 안에 이만큼의 칸이 있어야 "그 부품에 결함이 있다"


def targets(frac: np.ndarray):
    cls, part, valid = [], [], []
    for i in range(0, len(frac), 16):
        t = to_targets(torch.from_numpy(frac[i:i + 16]).to(device).float() / 255.0, coords)
        cls.append(t["cls"].cpu().numpy()); part.append(t["part"].cpu().numpy()); valid.append(t["valid_b"].cpu().numpy())
    return np.concatenate(cls), np.concatenate(part), np.concatenate(valid)


def long_lines(rs: np.ndarray) -> int:
    """판 너비의 절반 (256 칸) 넘게 이어진 가로 줄의 개수. 위 · 아래 2 칸의 기울기를 봐준다."""
    d = ndi.maximum_filter(rs.astype(np.uint8), size=(5, 1))
    rows = d.sum(1) >= 256
    return int(ndi.label(rows)[1])


def layer_stats(cls: np.ndarray, part: np.ndarray) -> dict:
    """한 장 → 클래스별 양 · 조각, SE · OM 의 부품별 놓임, RS 줄 수."""
    r = {"cells": {}, "pieces": {}, "largest": {}}
    for k, a in enumerate(AB):
        m = cls == k + 1
        n = int(m.sum()); r["cells"][a] = n
        if n >= K:
            lab, nl = ndi.label(m, S8)
            sz = np.bincount(lab.ravel())[1:]
            r["pieces"][a] = int(nl); r["largest"][a] = float(sz.max() / n)
    r["rs_lines"] = long_lines(cls == AB.index("RS") + 1)
    plab, npart = ndi.label(part, S8)
    idx = np.arange(1, npart + 1)
    psz = ndi.sum(np.ones_like(plab), plab, idx) if npart else np.zeros(0)
    keep = idx[psz >= MIN_PART]
    r["parts"] = int(len(keep))
    for a in ("SE", "OM"):
        m = cls == AB.index(a) + 1
        if m.sum() < K or len(keep) == 0:
            continue
        dn = ndi.sum(m, plab, keep)
        has = dn >= MIN_DEF
        rec = {"parts_with": float(has.mean()), "n_with": int(has.sum())}
        frac = dn[has] / psz[keep - 1][has]
        rec["frac_in_part_median"] = float(np.median(frac)) if has.any() else None
        if has.sum() >= 3:                                        # 부품 안에서의 쪽: 결함의 무게중심 − 부품의 무게중심
            pc = np.array(ndi.center_of_mass(part, plab, keep[has]))
            dc = np.array(ndi.center_of_mass(m, plab, keep[has]))
            sl = ndi.find_objects(plab)
            half = np.array([[(sl[i - 1][0].stop - sl[i - 1][0].start) / 2, (sl[i - 1][1].stop - sl[i - 1][1].start) / 2] for i in keep[has]])
            off = (dc - pc) / np.maximum(half, 1.0)                # −1 … 1 (부품의 테두리 상자 기준)
            mag = np.linalg.norm(off, axis=1)
            u = off / np.maximum(mag, 1e-6)[:, None]
            rec["offset_mag_median"] = float(np.median(mag))       # 0 = 부품 한가운데 (또는 전체), 1 = 가장자리
            rec["dir_agree"] = float(np.linalg.norm(u[mag > 0.15].mean(0))) if (mag > 0.15).sum() >= 3 else None   # 1 = 모든 부품이 같은 쪽
            rec["frac_cv"] = float(np.std(frac) / max(np.mean(frac), 1e-9))
        r[a] = rec
    return r


def summarize(stats: list, on: np.ndarray) -> dict:
    """레이어별 기록 → 클래스마다 (스위치가 켜진 레이어에서) 중앙값."""
    out = {}
    for k, a in enumerate(AB):
        sel = [s for s, o in zip(stats, on[:, k]) if o and a in s["pieces"]]
        if not sel:
            continue
        out[a] = {"layers": len(sel), "pieces_median": float(np.median([s["pieces"][a] for s in sel])),
                  "largest_share_median": float(np.median([s["largest"][a] for s in sel])),
                  "cells_median": float(np.median([s["cells"][a] for s in sel]))}
    for a in ("SE", "OM"):
        sel = [s[a] for s, o in zip(stats, on[:, AB.index(a)]) if o and a in s]
        multi = [s[a] for s, o in zip(stats, on[:, AB.index(a)]) if o and a in s and s["parts"] >= 4]
        d = [x["dir_agree"] for x in multi if x.get("dir_agree") is not None]
        out[a + "_parts"] = {
            "layers": len(sel), "layers_4parts": len(multi),
            "parts_with_median": float(np.median([x["parts_with"] for x in multi])) if multi else None,
            "parts_with_mean": float(np.mean([x["parts_with"] for x in multi])) if multi else None,
            "dir_agree_layers": len(d), "dir_agree_median": float(np.median(d)) if d else None,
            "dir_agree_share_over_0.8": float(np.mean(np.array(d) > 0.8)) if d else None,
            "offset_mag_median": float(np.median([x["offset_mag_median"] for x in multi if "offset_mag_median" in x])) if multi else None,
        }
    rs = [s["rs_lines"] for s, o in zip(stats, on[:, AB.index("RS")]) if o]
    out["RS_lines"] = {"layers": len(rs), "mean": float(np.mean(rs)), "median": float(np.median(rs)), "p90": float(np.percentile(rs, 90)),
                       "share_0": float(np.mean(np.array(rs) == 0)), "share_ge6": float(np.mean(np.array(rs) >= 6))}
    return out


res = {"run": RUN, "classes": AB, "min_part": MIN_PART}

# ── A. 진짜 맵 (사람 GT 전부: 학습 몫 + 뺀 몫) 의 양의 폭 ──
is_gt = np.array([l["data"] != "dscnn" for l in pool.layers])
tr_cls, tr_part, _ = targets(pool.frac)
hd_cls, hd_part, hd_valid = targets(pool.held_frac)
res["n_train"], res["n_train_gt"], res["n_held"] = int(len(tr_cls)), int(is_gt.sum()), int(len(hd_cls))
gt_cls = np.concatenate([tr_cls[is_gt], hd_cls]); gt_part = np.concatenate([tr_part[is_gt], hd_part])
A = {}
for k, a in enumerate(AB):
    n = (gt_cls == k + 1).reshape(len(gt_cls), -1).sum(1)
    n = np.sort(n[n >= K])
    top = n[int(np.floor(len(n) * 0.9)):]
    A[a] = {"layers": int(len(n)), "p10": float(np.percentile(n, 10)), "p50": float(np.percentile(n, 50)), "p90": float(np.percentile(n, 90)),
            "p90_over_p10": float(np.percentile(n, 90) / max(np.percentile(n, 10), 1)), "top10pct_layers_share_of_cells": float(top.sum() / n.sum())}
res["A_real_amount_spread"] = A

# ── 진짜 맵의 구조: 사람 GT 전부 · 뺀 65 장 ──
t0 = time.time()
gt_stats = [layer_stats(c, p) for c, p in zip(gt_cls, gt_part)]
gt_on = np.stack([[s["cells"][a] >= K for a in AB] for s in gt_stats])
res["real_all_gt"] = summarize(gt_stats, gt_on)
hd_stats = gt_stats[int(is_gt.sum()):]
hd_on = gt_on[int(is_gt.sum()):]
res["real_held"] = summarize(hd_stats, hd_on)
print(f"real stats {time.time() - t0:.0f}s", flush=True)

# ── 만든 맵: 뺀 65 장의 배치 · 스위치 ──
model = build_unet(ck["model_cfg"])
model.load_state_dict({k.removeprefix("module."): v for k, v in ck["ema"].items()})
model = model.to(device).eval()
N = len(pool.held_frac)
maps = {}
for tag, g, seeds in (("g2", 2.0, (1234,)), ("g4", 4.0, (1234, 2345, 3456))):
    allst, allon, made_cells = [], [], []
    for sd in seeds:
        t0 = time.time()
        gen = torch.Generator(device=device); gen.manual_seed(sd)
        out = []
        for i in range(0, N, 8):
            t = to_targets(torch.from_numpy(pool.held_frac[i:i + 8]).to(device).float() / 255.0, coords)
            m = decode(sample_maps(model, diff, t["cond"], t["sw"], steps=cfg.SAMPLE_STEPS, guidance=g, generator=gen, amp=True))
            out.append(torch.where(t["valid_b"], m, torch.zeros_like(m)).cpu().numpy().astype(np.uint8))
        out = np.concatenate(out)
        maps[f"{tag}_s{sd}"] = out
        st = [layer_stats(c, p) for c, p in zip(out, hd_part)]
        allst += st; allon.append(hd_on)
        made_cells.append(np.array([[s["cells"][a] for a in AB] for s in st]))
        print(f"{tag} seed {sd}: {time.time() - t0:.0f}s", flush=True)
    rec = summarize(allst, np.concatenate(allon))
    # E. 같은 배치에서 만든 양 ↔ 진짜 양 (스위치가 켜진 레이어)
    real_cells = np.array([[s["cells"][a] for a in AB] for s in hd_stats])
    E = {}
    for k, a in enumerate(AB):
        on = hd_on[:, k]
        if on.sum() < 5:
            continue
        mc = np.mean([m[on, k] for m in made_cells], 0)
        lr = np.log2((made_cells[0][on, k] + 1) / (real_cells[on, k] + 1))
        E[a] = {"layers": int(on.sum()), "spearman": float(spearmanr(real_cells[on, k], mc).statistic),
                "abs_log2_ratio_median": float(np.median(np.abs(lr))), "share_within_2x": float(np.mean(np.abs(lr) <= 1))}
        if len(made_cells) > 1:                                    # 같은 배치 · 다른 잡음끼리는 얼마나 다른가
            ls = np.log2((made_cells[0][on, k] + 1) / (made_cells[1][on, k] + 1))
            E[a]["seed_abs_log2_ratio_median"] = float(np.median(np.abs(ls)))
    rec["E_amount_vs_real"] = E
    res[f"made_{tag}"] = rec

np.savez_compressed(OUT / "maps_held65.npz", real=hd_cls, part=hd_part, **maps)
(OUT / "placement_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
