"""표본 시트와 암기 점검 (학습 중에 미리 보는 것). `experiments/generators/gen_label/all_8_defects/sampling/sheet.py` 를 복사해 두 단계에 맞게 고쳤다.

시트의 한 줄 = 부품 배치 하나. **앞의 아홉 줄은 `all_8_defects` 의 시트와 같은 배치 · 같은 스위치 (사람 GT 의 줄) · 같은 처음 잡음이다** — 세 모델 (그쪽의 모델 · 이 폴더의 1 단계 · 2 단계) 의 시트를 줄끼리 견줄 수 있다:
    학습에서 뺀 사람 GT 의 배치 (6 줄)   [부품 배치 | 진짜 맵 | 만든 맵 1 | 만든 맵 2]   — 스위치는 그 레이어의 것
    ORNL 의 CAD 배치 (3 줄, 배경 캐시)   [부품 배치 | 만든 맵 1 | 만든 맵 2 | 만든 맵 3]  — 스위치는 그 단계의 학습 자료의 빈도대로 뽑는다
1 단계 (pretrain) 의 시트에는 그 뒤에 줄이 더 있다:
    DSCNN 예측의 층 (빌드마다 1 줄)      [부품 배치 (CAD) | DSCNN 의 라벨 맵 | 만든 맵 1 | 만든 맵 2] — 학습에 쓴 층이다. 만든 Spatter · RS 가 DSCNN 의 것과 닮았는지 본다
1 단계의 모델은 사람 GT 를 본 적이 없다 — 사람 GT 의 줄에서 IS · PS 를 켜도 그리지 못하는 것이 정상이다 (DSCNN 예측에 그 결함이 없다).
색: 분말 = 어두운 회색, 부품 = 밝은 회색, 라벨 없음 = 보라, 결함 여덟은 레이블 체계 (classes.json) 의 색 — 시트 머리의 범례.

암기 점검: 만든 맵마다 학습 맵 전부와 견주어 "가장 닮은 학습 맵과의 결함 겹침 (IoU)" 을 낸다 (결함의 종류는 가리지 않는다 — 결함인 칸끼리). 맵을 128² 로 묶고 (한두 칸 어긋남을 흡수),
뒤집은 것 넷과 평행 이동한 것 전부 가운데 가장 큰 값을 쓴다 (학습의 증강이 뒤집고 옮기기 때문이다 — 크기를 바꾼 베낌은 잡지 못한다). 학습 맵은 토막마다 견준다 (1 단계는 만 장을 넘는다).

학습 뒤에 다시 그리기 (GPU 1대):
    python -m DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.sampling.sheet [--run-name finetune_gt_s512] [--ckpt …/ema_step_010000.pt] [--seed 7] [--guidance 4]
    … --rules [--side auto|none|<도>]     결함 생성 규칙 (`gen_label/rules`) 을 참고해 그린다 (기본은 끔 — 학습 중의 시트는 늘 규칙 없이 그린다)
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

from .. import config_pretrain_finetune as cfg
from ..data.maps import MapBatcher, as_frac, make_coords, to_targets
from ..data.stage_data import StageData, load_stage
from ..models.diffusion import Diffusion, decode, sample_maps
from .draw import apply_rules, cond_from_part, load_model, part_to_grid, pick_sides, rule_masks, sample_switches, switch_table

CAP = 44                                    # 타일 위의 글 자리 (px)
# 칸별 클래스 (0 결함 없음 · k + 1 = GEN_CLASSES[k]) → 색. 0 번은 쓰지 않는다 (바탕은 부품 배치에서 온다)
_DEFECT_RGB = np.array([(0, 0, 0)] + [cfg.COLORS[a] for a in cfg.GEN_ABBRS], np.uint8)


def _font(size: int):
    try:
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default()


def render(cls: np.ndarray, part: np.ndarray, valid: np.ndarray | None = None, defects: bool = True) -> np.ndarray:
    """칸별 클래스 + 부품 배치 → RGB."""
    img = np.empty(cls.shape + (3,), np.uint8)
    img[:] = cfg.COLORS["powder"]
    img[part] = cfg.COLORS["part"]
    if defects:
        d = cls > 0
        img[d] = _DEFECT_RGB[cls[d]]
    if valid is not None:
        img[~valid] = cfg.COLORS["invalid"]
    return img


def _pick_rows(layers: list[dict], data: str, n: int, covered: set) -> list[int]:
    """그 출처의 레이어 가운데 n 장 — 아직 시트에 없는 결함 종류를 가장 많이 가진 것부터 (같으면 key 순)."""
    def kinds(i):
        return {a for a in cfg.GEN_ABBRS if layers[i]["px"][a] >= cfg.PREVIEW_MIN_PX}
    cand = sorted((i for i, m in enumerate(layers) if m["data"] == data and kinds(i)), key=lambda i: layers[i]["key"])
    picked = []
    while cand and len(picked) < n:
        best = max(cand, key=lambda i: (len(kinds(i) - covered), len(kinds(i)), -cand.index(i)))
        picked.append(best)
        covered |= kinds(best)
        cand.remove(best)
    return picked


def _targets_of(arr: np.ndarray, device, size: int, coords: torch.Tensor) -> dict:
    """풀의 레이어 한 장 (어느 형식이든, (1, …)) → 그 격자의 정답 · 조건."""
    f = as_frac(torch.from_numpy(np.ascontiguousarray(arr)).to(device))
    if f.shape[-1] != size:                                         # 스모크의 작은 격자 — 넓이 비율이라 평균을 내면 된다
        f = (F.avg_pool2d(f, f.shape[-1] // size) * 255.0).round() / 255.0
    return to_targets(f, coords)


def build_preview(data: StageData, device, size: int = cfg.MAP_SIZE, seed: int = cfg.SEED) -> list[dict]:
    """시트의 줄 — 뺀 사람 GT 의 배치 몇 장 (없으면 학습 레이어) + ORNL 의 CAD 배치 (+ 1 단계: DSCNN 예측의 층 몇 장)."""
    rows = []
    coords = make_coords(size, device)
    pretrain = data.stage == cfg.STAGE_PRETRAIN
    held = len(data.held_layers) > 0
    layers, frac = (data.held_layers, data.held_frac) if held else (data.layers, data.train)
    note = "held-out GT, not trained here" if pretrain else ("held-out GT" if held else "TRAINING layer")
    covered: set = set()
    for name in cfg.GT_ROOTS:
        for i in _pick_rows(layers, name, cfg.PREVIEW_HELD // len(cfg.GT_ROOTS), covered):
            t = _targets_of(frac[i:i + 1], device, size, coords)
            rows.append({"title": f"{layers[i]['key']} ({note})", "cond": t["cond"][0], "sw": t["sw"][0].cpu().numpy(),
                         "part": t["part"][0].cpu().numpy(), "valid": t["valid_b"][0].cpu().numpy(), "real": t["cls"][0].cpu().numpy(),
                         "real_title": "REAL label map (human GT)", "extra": False})
    for build, k in cfg.PREVIEW_CAD:
        path = cfg.CANVAS_ROOT / build / "part_mask.npy"
        if not path.is_file():
            continue
        pm = np.load(path, mmap_mode="r")
        part = part_to_grid(np.asarray(pm[min(k, pm.shape[0] - 1)]) > 0, size)
        rows.append({"title": f"ORNL {build} CAD (cache layer #{k})", "cond": cond_from_part(part, device)[0], "sw": None,
                     "part": part, "valid": np.ones_like(part), "real": None, "real_title": "", "extra": False})
    if pretrain:                                                    # 1 단계: 빌드마다 학습에 쓴 층 하나 — DSCNN 의 라벨 맵과 나란히
        for b in sorted({m["source"] for m in data.layers}):
            idx = [i for i, m in enumerate(data.layers) if m["source"] == b]
            i = idx[min(int(len(idx) * cfg.PREVIEW_DSCNN_AT), len(idx) - 1)]
            t = _targets_of(data.train[i:i + 1], device, size, coords)
            rows.append({"title": f"{data.layers[i]['key']} (DSCNN label, TRAINING layer)", "cond": t["cond"][0], "sw": t["sw"][0].cpu().numpy(),
                         "part": t["part"][0].cpu().numpy(), "valid": t["valid_b"][0].cpu().numpy(), "real": t["cls"][0].cpu().numpy(),
                         "real_title": "DSCNN pseudo label (model output)", "extra": True})
    return rows


def thumbs(cls: torch.Tensor) -> torch.Tensor:
    """칸별 클래스 (N, S, S) → 암기 점검용 결함 그림 (N, n, n) uint8 0/1 (칸을 묶어 n = NEAR_SIZE)."""
    k = max(cls.shape[-1] // cfg.NEAR_SIZE, 1)
    return F.max_pool2d((cls > 0).float()[:, None], k)[:, 0].to(torch.uint8)


def build_refs(batcher: MapBatcher, data: StageData) -> dict:
    """시트가 견줄 것 — 학습 레이어의 스위치 (빈도표) 와 암기 점검용 결함 그림. 풀을 토막마다 한 번 훑는다 (학습 중에 바뀌지 않으므로 한 번만 만든다).

    table  (N', 8)       스위치의 빈도표 — 학습 레이어 가운데 사람 GT 의 것만 (사람 GT 가 없는 1 단계는 학습 레이어 전부 — DSCNN 예측의 층)
    tdef   (N, n, n)     학습 레이어의 결함 그림 (128²) uint8
    keys   학습 레이어의 key
    """
    tables, td = [], []
    for c in batcher.iter_classes():
        tables.append(switch_table([c]))
        td.append(thumbs(c))
    table = np.concatenate(tables)
    human = data.human
    return {"table": table[human] if human.any() else table, "tdef": torch.cat(td), "keys": [m["key"] for m in data.layers]}


@torch.no_grad()
def nearest_overlap(gen_cls: torch.Tensor, train_def: torch.Tensor, min_cells: int = 8, chunk: int = cfg.NEAR_CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """만든 맵 (B, S, S) 마다 가장 닮은 학습 맵과의 결함 겹침 (IoU) 과 그 학습 맵의 번호. 결함이 거의 없는 맵은 nan. 학습 맵 (N, n, n) uint8 은 chunk 장씩 견준다."""
    g = thumbs(gen_cls).float()                                                   # (B, n, n)
    B, n = g.shape[0], g.shape[-1]
    area_g = g.flatten(1).sum(1)
    flips = torch.stack([g, g.flip(-1), g.flip(-2), g.flip(-1, -2)], dim=1)       # (B, 4, n, n)
    fg = torch.fft.rfft2(flips)
    best = torch.full((B,), -1.0, device=g.device)
    arg = torch.full((B,), -1, dtype=torch.long, device=g.device)
    for s in range(0, train_def.shape[0], chunk):
        t = train_def[s:s + chunk].float()
        area_t = t.flatten(1).sum(1)                                              # (c,)
        ft = torch.conj(torch.fft.rfft2(t))                                       # (c, n, n/2+1)
        for b in range(B):
            a = float(area_g[b])
            if a < min_cells:
                continue
            inter = torch.fft.irfft2(fg[b][:, None] * ft[None], s=(n, n)).amax(dim=(-1, -2))    # (4, c) — 이동 전부 가운데 가장 큰 겹침
            iou = (inter / (a + area_t[None] - inter).clamp(min=1.0)).amax(0)     # (c,)
            iou = torch.where(area_t >= min_cells, iou, torch.zeros_like(iou))
            v, j = iou.max(0)
            if float(v) > float(best[b]):
                best[b], arg[b] = v, s + int(j)
    best = torch.where(arg >= 0, best, torch.full_like(best, float("nan")))
    return best.cpu().numpy(), arg.cpu().numpy()


def sw_text(s) -> str:
    on = [a for a, v in zip(cfg.GEN_ABBRS, s) if v]
    return "on: " + (" ".join(on) if on else "-")


@torch.no_grad()
def write_preview(model, diff: Diffusion, rows: list[dict], refs: dict, path: Path, header: str,
                  steps: int = cfg.SAMPLE_STEPS, guidance: float = cfg.SAMPLE_CFG, seed: int = cfg.SEED, amp: bool = False,
                  use_rules: bool = False, side: str | float | None = "auto") -> dict:
    """use_rules = True 면 결함 생성 규칙을 참고해 그린다 (그릴 때 자리 + 그린 뒤 같은 쪽 · RS 줄 · IS / PS 의 영역 수 · 규모 · 모양 — 규칙의 내용은 `gen_label/rules/RULES.md`). side 는 배치 (줄) 마다의 쪽을 정하는 법 — `draw.pick_sides`."""
    device = rows[0]["cond"].device
    size = rows[0]["cond"].shape[-1]
    table, tdef = refs["table"], refs["tdef"]
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # 규칙을 쓸 때의 쪽 — 줄 (배치) 마다 하나. 스위치를 뽑는 난수와 따로 둔다 (규칙을 켜도 스위치가 같게)
    row_side = pick_sides(len(rows), np.random.default_rng(seed + 1), side) if use_rules else [None] * len(rows)
    conds, sws, owner = [], [], []
    for r, row in enumerate(rows):
        n = 2 if row["real"] is not None else 3
        sw = np.repeat(row["sw"][None], n, axis=0) if row["sw"] is not None else sample_switches(table, n, rng)
        for j in range(n):
            conds.append(row["cond"]); sws.append(sw[j]); owner.append(r)
    cond = torch.stack(conds)
    sw = torch.from_numpy(np.stack(sws)).long().to(device)
    # 앞의 줄 (all_8_defects 의 시트와 같은 것) 을 먼저 여덟 장씩 그리고, 더한 줄 (1 단계의 DSCNN 층) 은 그 뒤에 따로 그린다 — 앞의 줄의 처음 잡음이 그쪽과 같게
    n_std = sum(1 for r in owner if not rows[r]["extra"])
    spans = [(i, min(i + 8, n_std)) for i in range(0, n_std, 8)] + [(i, min(i + 8, len(owner))) for i in range(n_std, len(owner), 8)]
    out = []
    was_training = model.training
    model.eval()
    for lo, hi in spans:
        own = owner[lo:hi]
        allowed = rule_masks([np.asarray(rows[r]["part"]) for r in own], device) if use_rules else None
        dec = decode(sample_maps(model, diff, cond[lo:hi], sw[lo:hi], steps=steps, guidance=guidance, generator=gen, amp=amp, allowed=allowed))
        if use_rules:
            dec = torch.from_numpy(np.stack([apply_rules(m, np.asarray(rows[r]["part"]), row_side[r], w)
                                             for m, r, w in zip(dec.cpu().numpy(), own, sw[lo:hi].cpu().numpy())])).to(device)
        out.append(dec)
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
    x = 8                                                                          # 범례
    for key, text in [("powder", "powder"), ("part", "part")] + [(a, a) for a in cfg.GEN_ABBRS] + [("invalid", "unlabeled")]:
        d.rectangle([x, 36, x + 16, 52], fill=cfg.COLORS[key], outline=(0, 0, 0))
        d.text((x + 22, 34), text, fill=(70, 70, 70), font=f_small)
        x += 22 + int(d.textlength(text, font=f_small)) + 18

    def paste(img: np.ndarray, r: int, c: int, cap1: str, cap2: str = ""):
        x, y = 6 + c * (disp + 6), 64 + r * Hrow
        d.text((x + 2, y + 2), cap1, fill=(0, 0, 0), font=f_small)
        if cap2:
            d.text((x + 2, y + 22), cap2, fill=(90, 90, 90), font=f_small)
        tile = Image.fromarray(img)
        sheet.paste(tile if disp == size else tile.resize((disp, disp), Image.NEAREST), (x, y + CAP))

    j = 0
    for r, row in enumerate(rows):
        side_txt = "" if not use_rules else ("   side: -" if row_side[r] is None else f"   side: {row_side[r]:+.0f} deg")
        paste(render(np.zeros_like(g_np[0]), row["part"], row["valid"], defects=False), r, 0, "part layout" + side_txt, row["title"])
        c = 1
        if row["real"] is not None:
            paste(render(row["real"], row["part"], row["valid"]), r, 1, row["real_title"], sw_text(row["sw"]))
            c = 2
        while j < len(owner) and owner[j] == r:
            who = refs["keys"][arg[j]] if arg[j] >= 0 else "-"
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
        "rules": bool(use_rules), "sides": row_side,
        "maps": int(len(near)), "near_mean": float(near[ok].mean()) if ok.any() else float("nan"), "near_max": float(near[ok].max()) if ok.any() else float("nan"),
        "copy_share": float((near[ok] >= cfg.NEAR_COPY_IOU).mean()) if ok.any() else float("nan"),
        "on_hit": float(has[on].mean()) if on.any() else float("nan"),             # 켠 종류가 나온 비율 (맵 × 종류)
        "off_hit": float(has[~on].mean()) if (~on).any() else float("nan"),        # 끈 종류가 나온 비율
        "cells": {a: float((g_np == k + 1).mean()) for k, a in enumerate(cfg.GEN_ABBRS)},
        # 종류마다: 켠 맵의 수 · 그 가운데 나온 맵의 수 (맵이 스무 장 남짓이라 거친 값이다)
        "by_class": {a: [int(on[:, k].sum()), int((has[:, k] & on[:, k]).sum())] for k, a in enumerate(cfg.GEN_ABBRS)},
    }


def main():
    ap = argparse.ArgumentParser(description="결함 맵 모델 (DSCNN 예측 → 사람 GT) — 표본 시트 (학습 뒤)")
    ap.add_argument("--run-name", default=cfg.STAGE_DEFAULTS[cfg.STAGE_FINETUNE]["run_name"],
                    help=f"기본은 2 단계의 실행. 1 단계의 모델: --run-name {cfg.STAGE_DEFAULTS[cfg.STAGE_PRETRAIN]['run_name']}")
    ap.add_argument("--ckpt", default=None, help=f"기본 = checkpoints/{cfg.NAME}/<run>/last.pt 의 EMA 사본")
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--steps", type=int, default=cfg.SAMPLE_STEPS)
    ap.add_argument("--guidance", type=float, default=cfg.SAMPLE_CFG)
    ap.add_argument("--weights", choices=("ema", "train"), default="ema",
                    help="그릴 때 쓸 가중치 — ema = EMA 사본 (기본), train = 학습용 가중치 (last.pt 에만 있다. 견주어 보는 용도)")
    ap.add_argument("--rules", action="store_true",
                    help="결함 생성 규칙 (gen_label/rules) 을 참고해 그린다 — 그릴 때 결함마다 놓일 수 있는 자리 밖에서 그 결함을 끄고, 그린 뒤 SE · OM 을 같은 쪽으로 맞추고 RS 줄을 잇고 IS · PS 를 넓은 영역 한두 군데로 모은다 (규모 · 모양의 규칙 포함 — gen_label/rules/RULES.md)")
    ap.add_argument("--side", default="auto",
                    help="--rules 일 때 SE · OM 을 부품의 어느 쪽에 놓을까: auto = 배치마다 사람 GT 의 빈도대로 (기본), none = 쪽의 규칙 없음, 숫자 = 그 방향 (도. 0 오른쪽 · 90 위 · 180 왼쪽 · -90 아래)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    if args.side not in ("auto", "none"):
        try:
            args.side = float(args.side)
        except ValueError:
            raise SystemExit(f"FATAL: --side {args.side!r} — auto | none | 숫자 (도)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt) if args.ckpt else cfg.ckpt_dir(args.run_name) / "last.pt"
    if not ckpt.is_file():
        raise SystemExit(f"FATAL: {ckpt} 없음")
    model, info = load_model(ckpt, device, weights=args.weights)
    wname = "EMA" if args.weights == "ema" else "TRAIN weights"
    size = info["model_cfg"]["size"]
    conf = info["config"]
    stage = conf.get("stage")
    if stage not in cfg.STAGES:
        raise SystemExit(f"FATAL: {ckpt} 는 이 폴더의 학습이 만든 ckpt 가 아니다 (단계의 기록이 없다) — 그 모델의 폴더에서 그릴 것")
    data = load_stage(stage, holdout=conf.get("holdout", cfg.DEFAULT_HOLDOUT), quick=bool(conf.get("quick")),
                      dscnn_classes=conf.get("dscnn_classes"), builds=conf.get("builds"))
    refs = build_refs(MapBatcher(data.train, device, seed=0, size=size), data)
    rows = build_preview(data, device, size=size, seed=args.seed)
    tag = args.tag or (f"step{info['step']:06d}_seed{args.seed}_g{args.guidance:g}" + ("" if args.weights == "ema" else "_trainw")
                       + ("" if not args.rules else "_rules" + ("" if args.side == "auto" else f"_side{args.side:g}" if isinstance(args.side, float) else "_noside")))
    path = cfg.fig_dir(args.run_name) / "samples" / f"sheet_{tag}.png"
    t = time.time()
    st = write_preview(model, Diffusion(cfg.T_STEPS, device), rows, refs, path,
                       header=f"{args.run_name}  [{stage}]  step {info['step']}  {wname}  steps {args.steps}  guidance {args.guidance}  seed {args.seed}"
                              + (f"  RULES (side {args.side})" if args.rules else ""),
                       steps=args.steps, guidance=args.guidance, seed=args.seed, amp=device.type == "cuda", use_rules=args.rules, side=args.side)
    print(f"[label-pretrain] 표본 시트 {path} ({time.time() - t:.0f}초)  가장 닮은 학습 맵과의 겹침: 평균 {st['near_mean']:.2f} · 최대 {st['near_max']:.2f} · "
          f"베낀 비율 {st['copy_share']:.2f}  켠 종류가 나온 비율 {st['on_hit']:.2f} · 끈 종류가 나온 비율 {st['off_hit']:.2f}")
    print("[label-pretrain] 종류마다 (켠 맵 → 그 가운데 나온 맵): " + " · ".join(f"{a} {v[0]} → {v[1]}" for a, v in st["by_class"].items()))


if __name__ == "__main__":
    main()
