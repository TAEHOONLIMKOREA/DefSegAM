"""HBNU 사람 GT 에서 **클래스마다 한 레이어** 를 골라 v9 모델의 예측을 한 장에 모아 본다 (10 클래스 → 10 줄).

    줄 (클래스 하나):  visible/0 | visible/1 | 사람 GT | 예측   ‖   확대: visible/0 | visible/1 | 사람 GT | 예측

`overview.png` 는 `--no-gt` (사람 GT 의 칸) · `--no-zoom` (확대 칸과 상자) 로 칸을 뺄 수 있고, `--blocks 2` 로 줄을 다섯씩 두 묶음으로 나란히 놓는다.
클래스별 쪽 (`pages/`) 은 언제나 여덟 칸을 다 그린다.

고르는 규칙 (클래스 c):
  1. 그 클래스의 정답 화소가 `--min-px` 이상인 레이어만 본다.
  2. 그 가운데 레이어별 IoU 가 "가장 높은 값 − `--iou-slack`" 이상인 레이어를 남긴다 (잘 맞힌 레이어들).
  3. 남은 레이어 가운데 그 클래스의 정답 화소가 가장 많은 것을 고른다 (크게 보이는 레이어).
  레이어가 적은 클래스부터 고르고, 이미 고른 레이어 · 공정은 건너뛴다 (10 장이 서로 다른 공정이 되게 — 후보가 모자라면 같은 공정도 쓴다).
  `--pick RS=PR-2-1363/0000159` 처럼 주면 그 클래스는 손으로 정한 레이어를 쓴다.

확대 칸은 그 클래스를 맞힌 화소의 **경계** 가 가장 많이 들어오는 정사각형 창이다 (원본 화소 그대로 — 큰 영역은 가장자리가, 작은 것은 가장 몰린 곳이 잡힌다).

**주의 — S3 은 HBNU 199 레이어를 전부 학습했다.** 이 그림은 떼어 둔 레이어의 성능이 아니라 "배운 라벨을 어떻게 내는가" 다.

출력 (experiments/segmentation/v9_staged/figures/<run>/v6/full/hbnu_showcase_<which>/):
    overview.png                 10 줄 한 장
    pages/<번호>_<약칭>.png       클래스마다 한 장 (크게)
    selection.md · selection.json    고른 레이어 · 레이어별 IoU · 규칙
    per_layer.csv                레이어 × 클래스의 정답 · 예측 · 맞힌 화소 수와 IoU
    preds/<id>.npz               원본 해상도의 예측 (다시 그릴 때 `--from-preds`)

사용 (CWD = DefSeg_AM 의 부모 폴더, GPU 한 대 — 추론 199 레이어 약 2분, 그리기 1분):
    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.showcase_hbnu
    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.showcase_hbnu --from-preds --pick SE=PR-2-1081/0000159 SP=PR-2-1415/0000284

    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.showcase_hbnu --from-preds --pick SE=PR-2-1081/0000159 SP=PR-2-1415/0000284 \\
        --no-gt --no-zoom --blocks 2 --tile 560

2026-11-30 의 `overview.png` 는 셋째 명령으로 만들었다 (사용자 요청 — 사진 두 장과 예측만). SE · SP 는 규칙이 고른 레이어 (SE 는 화소가 적은 PR-2-994 의 82 층, SP 는 사진 아래 끝에 띠로 놓인
PR-2-1352 의 1510 층) 가 그 클래스를 잘 보여 주지 못해 후보를 눈으로 보고 바꿨다.
"""
from __future__ import annotations

import argparse
import csv
import json
import textwrap
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .....common.models.model import round_to_patch
from ...v6_diva import config_v6 as v6cfg
from ...v6_diva.data.data_gt_v6 import enumerate_samples_v6, load_sample_native
from ...v6_diva.inference import compare_ornl as co
from ...v6_diva.inference.evaluate import load_model, predict_pair
from .. import config_v9 as cfg

AB = v6cfg.CLASS_ABBRS_V6
NAMES = v6cfg.CLASS_NAMES_V6
NC = v6cfg.N_CLASSES_V6
NONE_ID = NC                                   # 미레이블 (정답의 −1) 을 그릴 때의 번호
PALETTE = np.array(list(v6cfg.DIVA_COLORS) + [v6cfg.UNLABELED_COLOR], dtype=np.uint8)
INK, INK2, RULE = (11, 11, 11), (82, 81, 78), (200, 200, 200)
SEEN_STAGES = ("S3", "J")                      # HBNU 를 학습한 단계

# 확대 창의 한 변 = ZOOM_K × sqrt(그 클래스의 정답 화소 수), 사진의 짧은 변의 ZOOM_MIN – ZOOM_MAX 배 안에서
ZOOM_K, ZOOM_MIN, ZOOM_MAX = 3.0, 0.22, 0.60


# ---------------------------------------------------------------------------
# 추론 — 레이어마다 원본 해상도의 예측과 10 × 10 혼동 행렬
# ---------------------------------------------------------------------------

def run_inference(samples, ckpt: Path, img_size: int, device, pred_dir: Path) -> np.ndarray:
    """199 레이어를 추론해 예측을 저장하고 (n, NC, NC) 혼동 행렬 (행 = 정답, 열 = 예측, 미레이블 제외) 을 돌려준다."""
    model, _ = load_model(ckpt, device)
    size = round_to_patch(img_size, model.patch_size)
    pred_dir.mkdir(parents=True, exist_ok=True)
    cms = np.zeros((len(samples), NC, NC), dtype=np.int64)
    t0 = time.time()
    for i, s in enumerate(samples):
        i0, i1, ann = load_sample_native(s)
        pred = predict_pair(model, i0, i1, size, device, ("native",))["native"]
        gt = torch.from_numpy(ann.astype(np.int64)).to(device)
        ok = gt >= 0
        cms[i] = torch.bincount(gt[ok] * NC + pred[ok], minlength=NC * NC).view(NC, NC).cpu().numpy()
        np.savez_compressed(pred_dir / f"{s.sample_id}.npz", pred=pred.to(torch.uint8).cpu().numpy())
        if (i + 1) % 20 == 0 or i + 1 == len(samples):
            print(f"[showcase] 추론 {i + 1}/{len(samples)}  ({time.time() - t0:.0f}s)")
    return cms


def layer_iou(cms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(n, NC, NC) → 레이어 × 클래스의 (정답 화소, 예측 화소, 맞힌 화소, IoU — 정답도 예측도 없으면 nan)."""
    gt, pred, tp = cms.sum(axis=2), cms.sum(axis=1), np.einsum("ncc->nc", cms)
    union = gt + pred - tp
    return gt, pred, tp, np.where(union > 0, tp / np.maximum(union, 1), np.nan)


# ---------------------------------------------------------------------------
# 레이어 고르기
# ---------------------------------------------------------------------------

def pick_layers(samples, gt: np.ndarray, iou: np.ndarray, min_px: int, slack: float, overrides: dict[int, int]) -> dict[int, dict]:
    """클래스 → {"i": 레이어 번호, "how": 고른 방법, "n_cand": 후보 수, "n_good": 잘 맞힌 후보 수}."""
    out: dict[int, dict] = {c: {"i": i, "how": "manual"} for c, i in overrides.items()}
    used_i = set(overrides.values())
    used_g = {samples[i].group for i in used_i}
    order = sorted((c for c in range(NC) if c not in overrides), key=lambda c: int((gt[:, c] >= min_px).sum()))
    for c in order:                                      # 레이어가 적은 클래스부터
        cand = [i for i in range(len(samples)) if gt[i, c] >= min_px]
        if not cand:
            continue
        best = max(iou[i, c] for i in cand)
        good = sorted((i for i in cand if iou[i, c] >= best - slack), key=lambda i: (-gt[i, c], i))
        free = [i for i in good if i not in used_i and samples[i].group not in used_g]
        how = "rule"
        if not free:                                     # 다른 공정이 남지 않았다 — 같은 공정의 다른 레이어, 그것도 없으면 후보 전체에서
            free = [i for i in good if i not in used_i]
            how = "rule (same process as another row)"
        if not free:
            free = sorted((i for i in cand if i not in used_i), key=lambda i: (-iou[i, c], i)) or good
            how = "rule (best remaining layer)"
        i = free[0]
        out[c] = {"i": i, "how": how, "n_cand": len(cand), "n_good": len(good)}
        used_i.add(i)
        used_g.add(samples[i].group)
    return out


# ---------------------------------------------------------------------------
# 그림 — 타일
# ---------------------------------------------------------------------------

def label_tile(lab: np.ndarray, t: int) -> np.ndarray:
    """(h, w) 0..NONE_ID → (t, t, 3). 줄일 때는 칸마다 "분말이 아닌 화소가 1/3 이상이면 그 가운데 가장 많은 클래스" 를 보인다.

    v6 의 `compare_ornl.tile_label` 과 같은 규칙이다 (정수 배가 아니어도 되게 한 것) — 폭 1 – 2 화소인 RS 선이 줄인 그림에서 사라지지 않는다.
    """
    h, w = lab.shape
    x = torch.from_numpy(lab.astype(np.int64))
    if h <= t and w <= t:                                # 늘릴 때는 화소 그대로 (최근접)
        ys = (torch.arange(t) * h // t).clamp(max=h - 1)
        xs = (torch.arange(t) * w // t).clamp(max=w - 1)
        return PALETTE[x[ys][:, xs].numpy()]
    frac = F.adaptive_avg_pool2d(F.one_hot(x, NONE_ID + 1).permute(2, 0, 1)[None].float(), (t, t))[0]
    fg = frac[1:].clone()
    fg[1:] += 0.5 / ((h / t) * (w / t))                  # Printed 와 같은 수면 결함 쪽
    top = fg.argmax(dim=0) + 1
    show = frac[1:].sum(dim=0) >= 1.0 / 3.0
    return PALETTE[torch.where(show, top, torch.zeros_like(top)).numpy()]


def photo_tile(u8: np.ndarray, t: int) -> np.ndarray:
    im = Image.fromarray(u8)
    return np.asarray(im.resize((t, t), Image.LANCZOS if max(u8.shape) > t else Image.BICUBIC).convert("RGB"))


def zoom_window(gt: np.ndarray, pred: np.ndarray, c: int) -> tuple[int, int, int]:
    """(y, x, s) — 클래스 c 를 맞힌 화소의 경계가 가장 많이 들어오는 s × s 창 (맞힌 화소가 없으면 정답의 경계)."""
    h, w = gt.shape
    m = (gt == c) & (pred == c)
    if not m.any():
        m = gt == c
    s = int(np.clip(ZOOM_K * np.sqrt(max(int((gt == c).sum()), 1)), ZOOM_MIN * min(h, w), ZOOM_MAX * min(h, w)))
    inner = m.copy()
    inner[1:] &= m[:-1]; inner[:-1] &= m[1:]; inner[:, 1:] &= m[:, :-1]; inner[:, :-1] &= m[:, 1:]
    edge = m & ~inner
    ii = np.zeros((h + 1, w + 1), dtype=np.int64)
    ii[1:, 1:] = edge.cumsum(0).cumsum(1)
    step = max(4, s // 24)
    ys, xs = np.arange(0, h - s + 1, step), np.arange(0, w - s + 1, step)
    tot = ii[ys[:, None] + s, xs[None] + s] - ii[ys[:, None], xs[None] + s] - ii[ys[:, None] + s, xs[None]] + ii[ys[:, None], xs[None]]
    k = int(tot.argmax())
    return int(ys[k // len(xs)]), int(xs[k % len(xs)]), s


def boxed(tile: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """확대한 자리를 칸 위에 그린다 (흰 선 + 검은 테두리)."""
    im = Image.fromarray(tile).convert("RGB")
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    lw = max(2, tile.shape[0] // 200)
    d.rectangle([x0 - lw, y0 - lw, x1 + lw, y1 + lw], outline=(0, 0, 0), width=lw * 3)
    d.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=lw)
    return np.asarray(im)


def build_row(s, pred: np.ndarray, c: int, t: int, box_on: bool = True) -> dict:
    """한 레이어 → 타일 8 장 (전체 4 + 확대 4) 과 확대 창. box_on=False 면 전체 칸에 확대한 자리를 그리지 않는다."""
    i0, i1, ann = load_sample_native(s)
    h, w = ann.shape
    gt_show = np.where(ann >= 0, ann, NONE_ID).astype(np.int64)
    d0, d1 = co.display_u8(i0), co.display_u8(i1)
    y, x, sz = zoom_window(ann, pred, c)
    box = (x * t / w, y * t / h, (x + sz) * t / w - 1, (y + sz) * t / h - 1)
    crop = lambda a: a[y:y + sz, x:x + sz]
    mark = (lambda a: boxed(a, box)) if box_on else (lambda a: a)
    full = [mark(photo_tile(d0, t)), mark(photo_tile(d1, t)), mark(label_tile(gt_show, t)), mark(label_tile(pred.astype(np.int64), t))]
    zoom = [photo_tile(crop(d0), t), photo_tile(crop(d1), t), label_tile(crop(gt_show), t), label_tile(crop(pred.astype(np.int64)), t)]
    return {"tiles": full + zoom, "window": [y, x, sz], "hw": [h, w]}


# ---------------------------------------------------------------------------
# 그림 — 쪽
# ---------------------------------------------------------------------------

COLS = [("After Scanning", "visible/0"), ("After Deposition", "visible/1"), ("Human GT", "pbf-2026.11 labels"), ("Prediction", ""),
        ("After Scanning", "zoom"), ("After Deposition", "zoom"), ("Human GT", "zoom"), ("Prediction", "zoom")]
LABEL_W = 470                                            # overview 의 줄 머리 폭 (클래스 이름을 풀어 쓴다)


def _legend(d: ImageDraw.ImageDraw, x0: int, y0: int, width: int, per_row: int, fs: int, unlabeled: bool = True) -> int:
    entries = [(tuple(PALETTE[c]), f"{AB[c]}  {NAMES[c]}") for c in range(NC)]
    if unlabeled:                                        # 미레이블은 정답에만 있다 — 정답 칸이 없는 그림에서는 뺀다
        entries.append((tuple(PALETTE[NONE_ID]), "unlabeled (GT only)"))
    cell, f = width // per_row, co._font(fs)
    for i, (color, name) in enumerate(entries):
        x, y = x0 + (i % per_row) * cell, y0 + (i // per_row) * int(fs * 1.75)
        d.rectangle([x, y, x + fs + 4, y + fs + 4], fill=color, outline=(120, 120, 120))
        d.text((x + fs + 14, y + (fs + 4) // 2), name, font=f, fill=INK, anchor="lm")
    return y0 + ((len(entries) - 1) // per_row + 1) * int(fs * 1.75)


def _row_label(d: ImageDraw.ImageDraw, x: int, y: int, r: dict, big: int, gt_shown: bool = True) -> None:
    """줄 머리 — 클래스 색 상자 · 풀어 쓴 클래스 이름 (상자 오른쪽, 넘치면 줄을 바꾼다) · 레이어 · 수치.

    정답 칸을 그리지 않는 그림 (gt_shown=False) 에서는 수치를 IoU 두 줄로 줄인다.
    """
    c = r["c"]
    box = int(big * 1.5)
    d.rectangle([x, y, x + box, y + box], fill=tuple(PALETTE[c]), outline=(90, 90, 90), width=2)
    fn = co._font(big, True)
    words, name_lines = NAMES[c].split(), [""]
    for wd in words:                                     # 상자 오른쪽의 폭에 맞춰 줄을 바꾼다
        trial = (name_lines[-1] + " " + wd).strip()
        if name_lines[-1] and d.textlength(trial, font=fn) > LABEL_W - box - 50:
            name_lines.append(wd)
        else:
            name_lines[-1] = trial
    nlh = int(big * 1.15)
    ny = y + box // 2 - (len(name_lines) * nlh) // 2
    for k, ln in enumerate(name_lines):
        d.text((x + box + 18, ny + k * nlh + nlh // 2), ln, font=fn, fill=INK, anchor="lm")
    f1, f2 = co._font(int(big * 0.60), True), co._font(int(big * 0.56))
    lh = int(big * 0.86)
    top = max(y + box, ny + len(name_lines) * nlh) + 18
    lines = ([("(normal class)", f2, INK2)] if c < 2 else []) + [(r["process"], f1, INK), (f"layer {r['layer']} · {r['machine']}", f2, INK2), ("", f2, INK2)]
    if gt_shown:
        lines += [(f"this layer: IoU {r['iou']:.2f}", f1, INK), (f"GT {r['gt_px']:,} px ({100 * r['gt_share']:.1f}%)", f2, INK2),
                  (f"all {r['n_layers']} layers: IoU {r['iou_all']:.2f}", f2, INK2), (f"class present in {r['n_cand']} layers", f2, INK2)]
    else:
        lines += [(f"IoU vs human GT {r['iou']:.2f}", f1, INK), (f"(all {r['n_layers']} layers {r['iou_all']:.2f})", f2, INK2)]
    if r.get("manual"):
        lines.append(("layer picked by hand", f2, INK2))
    for k, (text, f, ink) in enumerate(lines):
        d.text((x, top + k * lh), text, font=f, fill=ink)


def render_overview(rows: list[dict], title: str, pred_sub: str, notes: list[str], out_path: Path,
                    cols: tuple[int, ...] = tuple(range(8)), blocks: int = 1) -> None:
    """cols = 그릴 칸 (0 – 3 전체: v0 · v1 · GT · 예측, 4 – 7 확대). blocks = 줄을 몇 묶음으로 나란히 놓나 (위에서 아래로 채운다)."""
    t = rows[0]["tiles"][0].shape[0]
    zoom, gt_shown = any(k >= 4 for k in cols), 2 in cols
    gap, mid, left, right, top, bgap = 6, 26, LABEL_W, 20, 16, 44
    title_h, head_h = 60, (124 if zoom else 92)
    offs, x = [], left                                   # 묶음 안에서 칸의 x
    for j, k in enumerate(cols):
        if j and k >= 4 and cols[j - 1] < 4:
            x += mid - gap
        offs.append(x)
        x += t + gap
    block_w = x - gap
    per = -(-len(rows) // blocks)
    w = blocks * block_w + (blocks - 1) * bgap + right
    body = per * t + (per - 1) * gap
    notes = [ln for note in notes for ln in textwrap.wrap(note, width=max(60, (w - 40) // 10))]
    leg_cols = max(2, min(6, (w - 40) // 330))
    leg_h = int(22 * 1.75) * -(-(NC + int(gt_shown)) // leg_cols)
    h = top + title_h + head_h + body + 22 + leg_h + 14 + 26 * len(notes) + 20
    page = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(page)
    d.text((20, top), title, font=co._font(32, True), fill=INK)
    y_h = top + title_h
    y0 = y_h + head_h
    for b in range(blocks):
        bx = b * (block_w + bgap)
        y_c = y_h
        if zoom:
            for name, ks in (("Whole layer (white box = zoomed area)", [j for j, k in enumerate(cols) if k < 4]),
                             ("Zoom — native pixels inside the box", [j for j, k in enumerate(cols) if k >= 4])):
                if ks:
                    x0, x1 = bx + offs[ks[0]], bx + offs[ks[-1]] + t
                    d.text(((x0 + x1) // 2, y_h + 14), name, font=co._font(22, True), fill=INK2, anchor="mm")
                    d.line([x0, y_h + 32, x1, y_h + 32], fill=RULE, width=2)
            y_c = y_h + 32
        for j, k in enumerate(cols):
            main, sub = COLS[k]
            d.text((bx + offs[j] + t // 2, y_c + 28), main, font=co._font(42, True), fill=INK, anchor="mm")
            d.text((bx + offs[j] + t // 2, y_c + 66), pred_sub if k == 3 else sub, font=co._font(20), fill=INK2, anchor="mm")
        for r, row in enumerate(rows[b * per:(b + 1) * per]):
            y = y0 + r * (t + gap)
            for j, k in enumerate(cols):
                page.paste(Image.fromarray(row["tiles"][k]).convert("RGB"), (bx + offs[j], y))
            _row_label(d, bx + 20, y + 14, row, 46, gt_shown)
    y = _legend(d, 20, y0 + body + 22, w - 40, leg_cols, 22, unlabeled=gt_shown)
    for k, line in enumerate(notes):
        d.text((20, y + 14 + k * 26), line, font=co._font(18), fill=INK2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    page.save(out_path)


def render_class_page(row: dict, title: str, pred_sub: str, notes: list[str], out_path: Path) -> None:
    """클래스 하나 — 위 줄 전체 4 칸, 아래 줄 확대 4 칸."""
    t = row["tiles"][0].shape[0]
    gap, left, right, top = 8, 20, 20, 16
    title_h, head_h = 150, 66
    w = left + 4 * t + 3 * gap + right
    h = top + title_h + 2 * (head_h + t) + 84 + 26 * len(notes) + 26
    page = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(page)
    c = row["c"]
    d.rectangle([left, top, left + 46, top + 46], fill=tuple(PALETTE[c]), outline=(120, 120, 120))
    d.text((left + 62, top + 23), f"{NAMES[c]}" + (f" ({AB[c]})" if c >= 2 else "") + f" — {title}", font=co._font(34, True), fill=INK, anchor="lm")
    d.text((left, top + 66), f"{row['process']} · layer {row['layer']} · {row['machine']} · {row['hw'][1]} × {row['hw'][0]} px",
           font=co._font(24, True), fill=INK)
    d.text((left, top + 102), f"this layer: IoU {row['iou']:.3f}, GT {row['gt_px']:,} px ({100 * row['gt_share']:.1f}% of the layer), predicted {row['pred_px']:,} px"
           f"     ·     all {row['n_layers']} layers: IoU {row['iou_all']:.3f}     ·     class present in {row['n_cand']} layers",
           font=co._font(21), fill=INK2)
    for half in range(2):
        y_h = top + title_h + half * (head_h + t)
        for k in range(4):
            main, sub = COLS[half * 4 + k]
            x = left + k * (t + gap)
            sub = pred_sub if (main == "Prediction" and half == 0) else (sub if half == 0 else "zoom — native pixels inside the white box")
            d.text((x + t // 2, y_h + 20), main, font=co._font(26, True), fill=INK, anchor="mm")
            d.text((x + t // 2, y_h + 48), sub, font=co._font(18), fill=INK2, anchor="mm")
            page.paste(Image.fromarray(row["tiles"][half * 4 + k]).convert("RGB"), (x, y_h + head_h))
    y = _legend(d, left, top + title_h + 2 * (head_h + t) + 18, w - 40, 6, 20)
    for k, line in enumerate(notes):
        d.text((left, y + 10 + k * 26), line, font=co._font(18), fill=INK2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    page.save(out_path)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="HBNU 사람 GT — 클래스마다 한 레이어를 골라 v9 의 예측을 한 장에")
    ap.add_argument("--stage", type=str, default="S3", choices=list(cfg.STAGES), help="v9 의 어느 단계의 모델 (전부 학습한 것)")
    ap.add_argument("--variant", type=str, default=cfg.DEFAULT_VARIANT)
    ap.add_argument("--seed", type=int, default=v6cfg.RANDOM_SEED)
    ap.add_argument("--which", type=str, default="last", choices=["last", "last_raw"])
    ap.add_argument("--backbone", type=str, default=v6cfg.DINO_BACKBONE)
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    ap.add_argument("--from-preds", action="store_true", help="저장해 둔 예측 (preds/) 과 혼동 행렬로 다시 고르고 그린다 — 모델을 돌리지 않는다")
    ap.add_argument("--min-px", type=int, default=2000, help="그 클래스의 정답 화소가 이만큼은 있는 레이어만 후보다 (원본 해상도)")
    ap.add_argument("--iou-slack", type=float, default=0.05, help="가장 높은 레이어별 IoU 에서 이만큼 안의 레이어를 '잘 맞힌 레이어' 로 본다")
    ap.add_argument("--pick", type=str, nargs="*", default=[], help="손으로 정하기: <약칭>=<공정>/<레이어 7자리> (예: RS=PR-2-1363/0000159)")
    ap.add_argument("--tile", type=int, default=400, help="overview 의 칸 한 변")
    ap.add_argument("--no-gt", action="store_true", help="overview 에서 사람 GT 의 칸을 뺀다 (클래스별 쪽에는 그대로 있다)")
    ap.add_argument("--no-zoom", action="store_true", help="overview 에서 확대 칸과 확대한 자리의 상자를 뺀다")
    ap.add_argument("--blocks", type=int, default=1, help="overview 의 줄을 몇 묶음으로 나란히 놓나 (2 면 다섯 줄씩 두 묶음)")
    ap.add_argument("--page-tile", type=int, default=760, help="클래스별 쪽의 칸 한 변")
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    run = cfg.default_run_name(args.backbone, args.img_size, args.variant, args.seed, args.stage)
    ckpt = v6cfg.run_ckpt_dir(run, None) / f"{args.which}.pt"
    out_dir = Path(args.out_dir) if args.out_dir else v6cfg.run_fig_dir(run, None) / f"hbnu_showcase_{args.which}"
    pred_dir, cm_path = out_dir / "preds", out_dir / "per_layer_cm.npy"
    samples = enumerate_samples_v6(cfg.HBNU_PBF_ROOT)
    n = len(samples)
    with (cfg.HBNU_PBF_ROOT / "index.csv").open(encoding="utf-8-sig", newline="") as fh:
        machine = {r["id"]: f"mc{r['mc_id']}" for r in csv.DictReader(fh)}
    print(f"[showcase] {n} 레이어 | run={run} | out={out_dir}")

    if args.from_preds:
        if not cm_path.is_file():
            ap.error(f"저장해 둔 결과가 없다 ({cm_path}) — --from-preds 없이 먼저 돌린다")
        cms = np.load(cm_path)
    else:
        if not ckpt.is_file():
            ap.error(f"ckpt 없음: {ckpt}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cms = run_inference(samples, ckpt, args.img_size, device, pred_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(cm_path, cms)
    if len(cms) != n:
        raise SystemExit(f"FATAL: 저장해 둔 혼동 행렬이 {len(cms)} 레이어다 (데이터셋 {n}) — --from-preds 없이 다시 돌린다")

    gt, pred, tp, iou = layer_iou(cms)
    tot = cms.sum(axis=0)
    iou_all = np.diag(tot) / np.maximum(tot.sum(0) + tot.sum(1) - np.diag(tot), 1)
    with (out_dir / "per_layer.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["key", "id", "machine"] + [f"{q}_{a}" for a in AB for q in ("gt", "pred", "tp", "iou")])
        for i, s in enumerate(samples):
            wr.writerow([s.key, s.sample_id, machine[s.sample_id]]
                        + [v for c in range(NC) for v in (int(gt[i, c]), int(pred[i, c]), int(tp[i, c]), "" if np.isnan(iou[i, c]) else f"{iou[i, c]:.4f}")])

    by_key = {s.key: i for i, s in enumerate(samples)}
    overrides: dict[int, int] = {}
    for item in args.pick:
        a, _, key = item.partition("=")
        if a not in AB or key not in by_key:
            ap.error(f"--pick {item}: 약칭은 {AB} 가운데 하나, 레이어는 <공정>/<레이어 7자리>")
        overrides[AB.index(a)] = by_key[key]
    picks = pick_layers(samples, gt, iou, args.min_px, args.iou_slack, overrides)

    seen = args.stage in SEEN_STAGES
    model_name = f"DefSeg-AM v9-{args.variant} {args.stage}"
    pred_sub = f"v9 {args.stage} — trained on these layers" if seen else f"v9 {args.stage} — never saw HBNU"
    notes = [
        f"Model: {model_name} ({co._rel(ckpt)}). Prediction at native resolution (logits upsampled, argmax), no TTA, no post-processing.",
        ("All HBNU layers were in this model's training set (stage 3) — the figure shows how it reproduces labels it learned, NOT held-out performance."
         if seen else "This model never saw HBNU data — the layers are from machines it was not trained on."),
        f"One layer per class: among layers with ≥ {args.min_px:,} GT px of the class, those within {args.iou_slack:.2f} of the best per-layer IoU, then the one with most GT px; "
        "classes with few layers choose first, a process is used once."
        + (f"  Picked by hand instead (the rule's layer did not show the class well): {', '.join(AB[c] for c in sorted(overrides))}." if overrides else ""),
        "Photos are contrast-stretched for display only. Whole-layer label tiles show, per cell, the most common non-powder class when it covers ≥ 1/3 of the cell. "
        "IoU values are at native resolution (vs the human GT).",
    ]
    cols = tuple(k for k in range(8) if not (args.no_zoom and k >= 4) and not (args.no_gt and k in (2, 6)))
    over_notes = list(notes)
    if args.no_gt or args.no_zoom:
        left_out = " and ".join(x for x, on in (("the human GT", args.no_gt), ("zoomed views", args.no_zoom)) if on)
        over_notes.append(f"This sheet leaves out {left_out} — the per-class pages (pages/) show them.")

    rows, doc_rows = [], []
    t0 = time.time()
    for c in range(NC):
        if c not in picks:
            print(f"[showcase] {AB[c]}: 후보 레이어 없음 — 그 줄을 뺀다")
            continue
        i = picks[c]["i"]
        s = samples[i]
        p = np.load(pred_dir / f"{s.sample_id}.npz")["pred"]
        info = {"c": c, "process": s.group, "layer": s.layer, "machine": machine[s.sample_id], "iou": float(iou[i, c]), "gt_px": int(gt[i, c]),
                "pred_px": int(pred[i, c]), "gt_share": float(gt[i, c] / max(cms[i].sum(), 1)), "iou_all": float(iou_all[c]), "n_layers": n,
                "n_cand": int((gt[:, c] >= args.min_px).sum()), "manual": c in overrides}
        small = build_row(s, p, c, args.tile, box_on=not args.no_zoom)
        rows.append({**info, **small})
        big = build_row(s, p, c, args.page_tile)
        render_class_page({**info, **big}, model_name + " on HBNU", pred_sub, notes[:2] + notes[3:], out_dir / "pages" / f"{c:02d}_{AB[c]}.png")
        doc_rows.append({"class": AB[c], "name": NAMES[c], "key": s.key, "id": s.sample_id, "machine": info["machine"], "how": picks[c]["how"],
                         "iou_layer": info["iou"], "gt_px": info["gt_px"], "pred_px": info["pred_px"], "tp_px": int(tp[i, c]), "gt_share": info["gt_share"],
                         "iou_all_layers": info["iou_all"], "n_candidate_layers": info["n_cand"], "n_good_layers": picks[c].get("n_good"),
                         "zoom_window_yxs": small["window"], "hw": small["hw"]})
        print(f"[showcase] {AB[c]:>3}  {s.key}  IoU {info['iou']:.3f}  GT {info['gt_px']:,} px  ({picks[c]['how']})  ({time.time() - t0:.0f}s)")
    render_overview(rows, f"{model_name} on HBNU human-GT layers — one layer per class", pred_sub, over_notes, out_dir / "overview.png",
                    cols=cols, blocks=args.blocks)

    doc = {"run": run, "checkpoint": co._rel(ckpt), "stage": args.stage, "saw_these_layers": seen, "n_layers": n, "resolution": "native",
           "rule": {"min_px": args.min_px, "iou_slack": args.iou_slack, "manual": {AB[c]: samples[i].key for c, i in overrides.items()}},
           "iou_all_layers": {AB[c]: float(iou_all[c]) for c in range(NC)},
           "overview": {"columns": [("zoom " if k >= 4 else "") + COLS[k][0] for k in cols], "blocks": args.blocks, "tile": args.tile}, "rows": doc_rows}
    (out_dir / "selection.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    L = [f"# HBNU 사람 GT — 클래스마다 한 레이어: {model_name}", "",
         f"모델 `{co._rel(ckpt)}`, 원본 해상도, TTA · 후처리 없음.",
         ("**이 모델은 HBNU 199 레이어를 전부 학습했다 — 아래의 IoU 는 떼어 둔 레이어의 성능이 아니다** (배운 라벨을 얼마나 그대로 내는가)." if seen
          else "이 모델은 HBNU 를 배운 적이 없다."), "",
         f"고른 규칙: 그 클래스의 정답 화소가 {args.min_px:,} 이상인 레이어 가운데, 레이어별 IoU 가 가장 높은 값에서 {args.iou_slack:.2f} 안인 것들 → 그 가운데 정답 화소가 가장 많은 레이어. "
         "레이어가 적은 클래스부터 고르고 한 공정은 한 번만 쓴다."
         + (f" **손으로 정한 클래스: {', '.join(AB[c] for c in sorted(overrides))}** (`--pick` — 규칙이 고른 레이어가 그 클래스를 잘 보여 주지 못해 바꿨다. 아래 표의 `manual`)." if overrides else ""), "",
         "| 클래스 | 레이어 | 장비 | 이 레이어의 IoU | 정답 화소 (레이어의 비율) | 전체 199 레이어의 IoU | 그 클래스가 있는 레이어 | 고른 방법 |", "|---|---|---|---:|---:|---:|---:|---|"]
    for r in doc_rows:
        L.append(f"| {r['class']} {r['name']} | {r['key']} | {r['machine']} | {r['iou_layer']:.3f} | {r['gt_px']:,} ({100 * r['gt_share']:.1f}%) | "
                 f"{r['iou_all_layers']:.3f} | {r['n_candidate_layers']} | {r['how']} |")
    L += ["", "그림: `overview.png` (10 줄 한 장), `pages/<번호>_<약칭>.png` (클래스마다 크게). 레이어 × 클래스의 수치는 `per_layer.csv`."]
    (out_dir / "selection.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[showcase] 끝 → {out_dir}")


if __name__ == "__main__":
    main()
