"""표본 시트와 암기 점검 (PLAN_LABELMAP §6 의 M1 · M2 를 학습 중에 미리 보는 것).

시트의 한 줄 = 부품 배치 하나:
    학습에서 뺀 사람 GT 의 배치    [부품 배치 | 진짜 맵 | 만든 맵 1 | 만든 맵 2]   — 스위치는 그 레이어의 것
    ORNL 의 CAD 배치 (배경 캐시)   [부품 배치 | 만든 맵 1 | 만든 맵 2 | 만든 맵 3]  — 스위치는 학습 자료의 빈도대로 뽑는다
색: 분말 = 어두운 회색, 부품 = 밝은 회색, RS = 빨강, SE = 하늘색, 라벨 없음 = 보라.

암기 점검: 만든 맵마다 학습 맵 전부와 견주어 "가장 닮은 학습 맵과의 결함 겹침 (IoU)" 을 낸다. 맵을 128² 로 묶고 (한두 칸 어긋남을 흡수),
뒤집은 것 넷과 평행 이동한 것 전부 가운데 가장 큰 값을 쓴다 (학습의 증강이 뒤집고 옮기기 때문이다 — 크기를 바꾼 베낌은 잡지 못한다).

학습 뒤에 다시 그리기 (GPU 1대):
    python -m DefSeg_AM.experiments.generators.gen_label.only_se_rs.sampling.sheet [--run-name map_s512] [--ckpt …/ema_step_010000.pt] [--seed 7] [--guidance 2]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .. import config_labelmap as cfg
from ..data.label_pool import LabelPool
from ..data.maps import MapBatcher, reduce_frac, to_targets
from ..models.diffusion import Diffusion, decode, sample_maps
from .draw import cond_from_part, load_model, part_to_grid, sample_switches, switch_table

COLORS = {"powder": (38, 38, 38), "part": (175, 175, 175), "RS": (255, 80, 50), "SE": (50, 205, 255), "invalid": (84, 52, 112)}
CAP = 44                                    # 타일 위의 글 자리 (px)


def _font(size: int):
    try:
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default()


def render(cls: np.ndarray, part: np.ndarray, valid: np.ndarray | None = None, defects: bool = True) -> np.ndarray:
    """칸별 클래스 + 부품 배치 → RGB."""
    img = np.empty(cls.shape + (3,), np.uint8)
    img[:] = COLORS["powder"]
    img[part] = COLORS["part"]
    if defects:
        img[cls == 1] = COLORS["RS"]
        img[cls == 2] = COLORS["SE"]
    if valid is not None:
        img[~valid] = COLORS["invalid"]
    return img


def build_preview(pool: LabelPool, device, size: int = cfg.MAP_SIZE, seed: int = cfg.SEED) -> list[dict]:
    """시트의 줄 — 뺀 사람 GT 의 배치 몇 장 (없으면 학습 레이어) + ORNL 의 CAD 배치."""
    rows = []
    from ..data.maps import make_coords
    coords = make_coords(size, device)
    held = len(pool.held_layers) > 0
    layers, frac = (pool.held_layers, pool.held_frac) if held else (pool.layers, pool.frac)
    for data in cfg.GT_ROOTS:
        cand = [i for i, m in enumerate(layers) if m["data"] == data and (m["rs_px"] >= 200 or m["se_px"] >= 200)]
        cand = sorted(cand, key=lambda i: layers[i]["key"])
        n = cfg.PREVIEW_HELD // len(cfg.GT_ROOTS)
        for i in ([cand[j] for j in np.linspace(0, len(cand) - 1, min(n, len(cand))).round().astype(int)] if cand else []):
            f = reduce_frac(torch.from_numpy(frac[i:i + 1]).to(device), size).float() / 255.0
            t = to_targets(f, coords)
            rows.append({"title": f"{layers[i]['key']} ({'held-out GT' if held else 'TRAINING layer'})", "cond": t["cond"][0], "sw": t["sw"][0].cpu().numpy(),
                         "part": t["part"][0].cpu().numpy(), "valid": t["valid_b"][0].cpu().numpy(), "real": t["cls"][0].cpu().numpy(), "sw_from": "layer"})
    for build, k in cfg.PREVIEW_CAD:
        path = cfg.CANVAS_ROOT / build / "part_mask.npy"
        if not path.is_file():
            continue
        pm = np.load(path, mmap_mode="r")
        part = part_to_grid(np.asarray(pm[min(k, pm.shape[0] - 1)]) > 0, size)
        rows.append({"title": f"ORNL {build} CAD (cache layer #{k})", "cond": cond_from_part(part, device)[0], "sw": None,
                     "part": part, "valid": np.ones_like(part), "real": None, "sw_from": "table"})
    return rows


def train_defects(cls: torch.Tensor) -> torch.Tensor:
    """학습 레이어의 칸별 클래스 (N, S, S) → 암기 점검용 결함 그림 (N, n, n) float 0/1 (칸을 묶어 n = NEAR_SIZE)."""
    d = (cls > 0).float()[:, None]
    k = max(d.shape[-1] // cfg.NEAR_SIZE, 1)
    return F.max_pool2d(d, k)[:, 0]


@torch.no_grad()
def nearest_overlap(gen_cls: torch.Tensor, train_def: torch.Tensor, min_cells: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """만든 맵 (B, S, S) 마다 가장 닮은 학습 맵과의 결함 겹침 (IoU) 과 그 학습 맵의 번호. 결함이 거의 없는 맵은 nan."""
    g = train_defects(gen_cls)                                                    # (B, n, n)
    B, n = g.shape[0], g.shape[-1]
    area_t = train_def.flatten(1).sum(1)                                          # (N,)
    ft = torch.fft.rfft2(train_def)                                               # (N, n, n/2+1)
    best = torch.full((B,), float("nan"), device=g.device)
    arg = torch.full((B,), -1, dtype=torch.long, device=g.device)
    for b in range(B):
        a = float(g[b].sum())
        if a < min_cells:
            continue
        flips = torch.stack([g[b], g[b].flip(-1), g[b].flip(-2), g[b].flip(-1, -2)])       # (4, n, n)
        fg = torch.fft.rfft2(flips)
        inter = torch.fft.irfft2(fg[:, None] * torch.conj(ft)[None], s=(n, n)).amax(dim=(-1, -2))   # (4, N) — 이동 전부 가운데 가장 큰 겹침
        iou = (inter / (a + area_t[None] - inter).clamp(min=1.0)).amax(0)          # (N,)
        iou = torch.where(area_t >= min_cells, iou, torch.zeros_like(iou))
        best[b], arg[b] = iou.max(0)
    return best.cpu().numpy(), arg.cpu().numpy()


@torch.no_grad()
def write_preview(model, diff: Diffusion, rows: list[dict], pool: LabelPool, train_cls: torch.Tensor, path: Path, header: str,
                  steps: int = cfg.SAMPLE_STEPS, guidance: float = cfg.SAMPLE_CFG, seed: int = cfg.SEED, amp: bool = False) -> dict:
    device = rows[0]["cond"].device
    size = rows[0]["cond"].shape[-1]
    # 스위치의 빈도표는 사람 GT 의 레이어로만 낸다 — DSCNN 예측의 층은 SE 가 나온 것만 골라 넣은 것이라, 넣으면 SE 의 빈도가 부풀려진다
    human = np.array([m["data"] in cfg.GT_ROOTS for m in pool.layers])
    table = switch_table(train_cls)
    table = table[human] if human.any() else table
    tdef = train_defects(train_cls)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    conds, sws, owner = [], [], []
    for r, row in enumerate(rows):
        n = 2 if row["real"] is not None else 3
        sw = np.repeat(row["sw"][None], n, axis=0) if row["sw"] is not None else sample_switches(table, n, rng)
        for j in range(n):
            conds.append(row["cond"]); sws.append(sw[j]); owner.append(r)
    cond = torch.stack(conds)
    sw = torch.from_numpy(np.stack(sws)).long().to(device)
    out = []
    was_training = model.training
    model.eval()
    for i in range(0, cond.shape[0], 8):
        out.append(decode(sample_maps(model, diff, cond[i:i + 8], sw[i:i + 8], steps=steps, guidance=guidance, generator=gen, amp=amp)))
    model.train(was_training)
    gcls = torch.cat(out)                                                          # (M, S, S)
    near, arg = nearest_overlap(gcls, tdef)
    g_np, sw_np = gcls.cpu().numpy(), sw.cpu().numpy()

    f_big, f_small = _font(20), _font(16)
    disp = max(size, 512)                                                          # 타일의 표시 크기 (작은 격자는 키워 그린다 — 글이 겹치지 않게)
    W, Hrow = 4 * disp + 5 * 6, disp + CAP + 6
    sheet = Image.new("RGB", (W, 64 + len(rows) * Hrow), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), header, fill=(0, 0, 0), font=f_big)
    d.text((8, 34), "dark = powder   light gray = part   red = RS (recoater streaking)   cyan = SE (super-elevation)   purple = unlabeled", fill=(70, 70, 70), font=f_small)

    def paste(img: np.ndarray, r: int, c: int, cap1: str, cap2: str = ""):
        x, y = 6 + c * (disp + 6), 64 + r * Hrow
        d.text((x + 2, y + 2), cap1, fill=(0, 0, 0), font=f_small)
        if cap2:
            d.text((x + 2, y + 22), cap2, fill=(90, 90, 90), font=f_small)
        tile = Image.fromarray(img)
        sheet.paste(tile if disp == size else tile.resize((disp, disp), Image.NEAREST), (x, y + CAP))

    def sw_text(s) -> str:
        return " ".join(f"{a}={'on' if v else 'off'}" for a, v in zip(cfg.GEN_ABBRS, s))

    j = 0
    for r, row in enumerate(rows):
        paste(render(np.zeros_like(g_np[0]), row["part"], row["valid"], defects=False), r, 0, "part layout", row["title"])
        c = 1
        if row["real"] is not None:
            paste(render(row["real"], row["part"], row["valid"]), r, 1, "REAL label map", sw_text(row["sw"]))
            c = 2
        while j < len(owner) and owner[j] == r:
            who = pool.layers[arg[j]]["key"] if arg[j] >= 0 else "-"
            cap2 = f"nearest train map: IoU {near[j]:.2f} ({who})" if np.isfinite(near[j]) else "nearest train map: - (almost no defect)"
            paste(render(g_np[j], row["part"], row["valid"]), r, c, f"generated  [{sw_text(sw_np[j])}]", cap2)
            j += 1
            c += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)

    ok = np.isfinite(near)
    on = sw_np.astype(bool)
    has = np.stack([(g_np == k + 1).reshape(len(g_np), -1).sum(1) >= cfg.MIN_SWITCH_CELLS for k in range(cfg.N_GEN)], axis=1)
    return {
        "maps": int(len(near)), "near_mean": float(near[ok].mean()) if ok.any() else float("nan"), "near_max": float(near[ok].max()) if ok.any() else float("nan"),
        "copy_share": float((near[ok] >= cfg.NEAR_COPY_IOU).mean()) if ok.any() else float("nan"),
        "on_hit": float(has[on].mean()) if on.any() else float("nan"),             # 켠 종류가 나온 비율
        "off_hit": float(has[~on].mean()) if (~on).any() else float("nan"),        # 끈 종류가 나온 비율
        "cells": {a: float((g_np == k + 1).mean()) for k, a in enumerate(cfg.GEN_ABBRS)},
    }


def main():
    ap = argparse.ArgumentParser(description="결함 맵 모델 — 표본 시트 (학습 뒤)")
    ap.add_argument("--run-name", default=cfg.RUN_NAME)
    ap.add_argument("--ckpt", default=None, help="기본 = checkpoints/gen_labelmap/<run>/last.pt 의 EMA 사본")
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--steps", type=int, default=cfg.SAMPLE_STEPS)
    ap.add_argument("--guidance", type=float, default=cfg.SAMPLE_CFG)
    ap.add_argument("--weights", choices=("ema", "train"), default="ema",
                    help="그릴 때 쓸 가중치 — ema = EMA 사본 (기본), train = 학습용 가중치 (last.pt 에만 있다. 견주어 보는 용도)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt) if args.ckpt else cfg.ckpt_dir(args.run_name) / "last.pt"
    if not ckpt.is_file():
        raise SystemExit(f"FATAL: {ckpt} 없음")
    model, info = load_model(ckpt, device, weights=args.weights)
    wname = "EMA" if args.weights == "ema" else "TRAIN weights"
    size = info["model_cfg"]["size"]
    # sources 가 적히지 않은 ckpt 는 DSCNN 층을 더하기 전의 것이다 (사람 GT 둘만)
    pool = LabelPool(holdout=info["config"].get("holdout", cfg.DEFAULT_HOLDOUT), sources=info["config"].get("sources", list(cfg.GT_ROOTS)))
    train_cls = MapBatcher(pool.frac, device, seed=0, size=size).all_classes()
    rows = build_preview(pool, device, size=size, seed=args.seed)
    tag = args.tag or f"step{info['step']:06d}_seed{args.seed}_g{args.guidance:g}" + ("" if args.weights == "ema" else "_trainw")
    path = cfg.fig_dir(args.run_name) / "samples" / f"sheet_{tag}.png"
    t = time.time()
    st = write_preview(model, Diffusion(cfg.T_STEPS, device), rows, pool, train_cls, path,
                       header=f"{args.run_name}  step {info['step']}  {wname}  steps {args.steps}  guidance {args.guidance}  seed {args.seed}",
                       steps=args.steps, guidance=args.guidance, seed=args.seed, amp=device.type == "cuda")
    print(f"[labelmap] 표본 시트 {path} ({time.time() - t:.0f}초)  가장 닮은 학습 맵과의 겹침: 평균 {st['near_mean']:.2f} · 최대 {st['near_max']:.2f} · "
          f"베낀 비율 {st['copy_share']:.2f}  켠 종류가 나온 비율 {st['on_hit']:.2f} · 끈 종류가 나온 비율 {st['off_hit']:.2f}")


if __name__ == "__main__":
    main()
