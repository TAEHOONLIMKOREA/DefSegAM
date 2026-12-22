"""그려 넣기 세트의 표본 시트 (PLAN_v9 §3.8 의 관문 I1 — 사람이 본다): 라벨 맵과 그려 넣기 전 · 후의 사진을 나란히 놓는다.

    full_XX.png   레이어 전체 (한 쪽에 다섯 장):  라벨 맵 | 원본 (용융 직후) | 생성 (용융 직후) | 원본 (도포 직후) | 생성 (도포 직후)
    zoom.png      같은 레이어에서 넣은 객체 하나씩을 확대 — 같은 다섯 열. 라벨 칸의 검은 선이 다시 그린 자리의 테두리다
    samples.json  고른 레이어 · 확대한 객체

  - 라벨 맵: Powder · Printed 는 CAD 의 파트 자리에서 (생성 모델이 조건으로 받은 것), 넣은 결함 (RH · SE · DB) 은 세트의 라벨에서 그린다.
    세트의 라벨 (`annotations/`) 에는 넣은 자리만 적혀 있다 — 그 밖의 화소는 −1 이다.
  - 원본 = 배경 캐시 (`cache/ornl_canvas_sz1036/`) 의 같은 층. 생성 = 세트의 사진. 다시 그린 자리 (`touched/`) 밖은 두 사진의 값이 같다.
  - 보기 좋게 대비를 늘린다 — 원본에서 구한 값을 전 · 후에 똑같이 건다 (둘의 밝기 차가 그대로 보이게).
  - 레이어를 고르는 법: 빌드와 클래스를 번갈아 (B2-RH, B3-SE, B4-DB, B5-RH, …), 그 빌드에서 그 클래스가 든 장 가운데 넣은 화소 수가 중앙값인 장.
    좋은 장을 골라 보이는 것이 아니다 — 확대하는 객체는 그 장에서 그 클래스의 가장 큰 것이다.

사용 (CWD = DefSeg_AM 의 부모 폴더, CPU 몇 초):
    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.insert_sheet                 # ins_v1, 10 장
    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.insert_sheet --n 20 --rows-per-page 5

결과: experiments/segmentation/v9_staged/figures/checks/<세트>/samples/
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ...v6_diva import config_v6 as v6cfg
from ...v7_aug.scripts.compare_gt_v7 import render_page, stamp
from .. import config_v9 as cfg

AB = v6cfg.CLASS_ABBRS_V6
TILE = 518                    # 전체 그림의 타일 한 변 (1036 의 절반)
ZOOM_TILE = 384               # 확대 그림의 타일 한 변
PAD = 44                      # 확대할 때 객체 둘레에 두는 여백 (px, 1036² 기준)


def stretch_params(u8: np.ndarray) -> tuple[float, float]:
    """v6 의 `display_u8` 과 같은 규칙의 (아래, 위) — 원본에서 구해 전 · 후에 똑같이 건다."""
    a = u8.astype(np.float32)
    lo, p99 = np.percentile(a, [1, 99])
    med = float(np.median(a))
    sig = max(1.4826 * float(np.median(np.abs(a - med))), 1.0)
    return float(lo), max(min(float(p99), med + 9.0 * sig), float(lo) + 1.0)


def stretch(u8: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (np.clip((u8.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def label_rgb(part: np.ndarray, ann: np.ndarray) -> np.ndarray:
    """CAD 의 파트 자리 (Powder · Printed) 위에 넣은 결함을 얹은 라벨 맵 (H, W, 3)."""
    lab = np.where(part, 1, 0).astype(np.int64)
    ins = ann >= 2
    lab[ins] = ann[ins]
    return np.asarray(v6cfg.DIVA_COLORS, dtype=np.uint8)[lab]


def touched_mask(root: Path, sid: str) -> np.ndarray:
    z = np.load(root / "touched" / f"{sid}.npz")
    h, w = (int(v) for v in z["shape"])
    return np.unpackbits(z["touched"])[: h * w].reshape(h, w).astype(bool)


def boundary(mask: np.ndarray) -> np.ndarray:
    """마스크의 테두리 화소 (4-이웃 가운데 밖이 있는 안쪽 화소)."""
    m = np.pad(mask, 1)
    inner = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return mask & ~inner


def half(img: np.ndarray) -> np.ndarray:
    """2×2 평균으로 절반 크기 (사진) — (H, W) 또는 (H, W, 3)."""
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    a = img[:h, :w].astype(np.float32)
    a = a.reshape(h // 2, 2, w // 2, 2, *a.shape[2:]).mean(axis=(1, 3))
    return a.round().astype(np.uint8)


def pick_layers(man: dict, n: int) -> list[tuple[dict, str]]:
    """(레이어, 대상 클래스) n 쌍 — 빌드와 클래스를 번갈아, 그 빌드에서 그 클래스의 넣은 화소 수가 중앙값인 장."""
    builds, classes = list(man["builds"]), list(man["classes"])
    out, used = [], set()
    for i in range(n * 4):
        if len(out) == n:
            break
        b, c = builds[i % len(builds)], classes[i % len(classes)]
        ci = AB.index(c)
        cand = sorted((m for m in man["layers"] if m["build"] == b and m["class_px"][ci] > 0 and m["id"] not in used),
                      key=lambda m: (m["class_px"][ci], m["id"]))
        if cand:
            m = cand[len(cand) // 2]
            used.add(m["id"])
            out.append((m, c))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="그려 넣기 세트의 표본 시트 — 라벨 맵과 그려 넣기 전 · 후의 사진")
    ap.add_argument("--set", default=cfg.INSERT_SET)
    ap.add_argument("--n", type=int, default=10, help="보일 레이어 수")
    ap.add_argument("--rows-per-page", type=int, default=5)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    root = cfg.INSERT_SETS_DIR / args.set
    if not (root / "manifest.json").is_file():
        raise SystemExit(f"FATAL: 그려 넣기 세트 {root} 없음")
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    picks = pick_layers(man, args.n)
    out = Path(args.out_dir) if args.out_dir else v6cfg.experiment_figure_dir("v9_staged") / "checks" / args.set / "samples"
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(out.glob("full_*.png")):
        p.unlink()

    cols_full = [("label map", "CAD parts + inserted defects"), ("original v/0", "after melting — real photo"), ("generated v/0", "after melting — defects drawn in"),
                 ("original v/1", "after spreading — real photo"), ("generated v/1", "after spreading — defects drawn in")]
    cols_zoom = [("label map", "black line = redrawn area"), ("original v/0", "after melting"), ("generated v/0", "after melting"),
                 ("original v/1", "after spreading"), ("generated v/1", "after spreading")]
    notes = (
        f"Insert set '{man['name']}': real ORNL photos (builds {' · '.join(man['builds'])}); only the boxed regions — the inserted shape plus a {6}-px ring — were redrawn "
        "by the inpainting diffusion model. Every other pixel equals the original photo.",
        "Label map: Powder / Printed from the CAD part mask (what the generator was conditioned on); inserted defects in class colours. Black boxes = inserted defects, "
        "grey boxes = blank redraws (region redrawn with no defect). The set stores labels for inserted pixels only.",
        "Layers were picked by rule (median inserted area per build and class), not by looks. Before / after use the same contrast stretch, taken from the original photo.",
    )

    rows_full, rows_zoom, rec = [], [], []
    for m, target in picks:
        sid, b, r = m["id"], m["build"], int(m["row"])
        canvas = cfg.CANVAS_DIR / b
        o0 = np.array(np.load(canvas / "visible_0.npy", mmap_mode="r")[r])
        o1 = np.array(np.load(canvas / "visible_1.npy", mmap_mode="r")[r])
        part = np.array(np.load(canvas / "part_mask.npy", mmap_mode="r")[r]) > 0
        g0 = np.array(Image.open(root / "visible" / "0" / f"{sid}.png"))
        g1 = np.array(Image.open(root / "visible" / "1" / f"{sid}.png"))
        ann = np.load(root / "annotations" / f"{sid}.npy")
        tch = touched_mask(root, sid)
        if not (np.array_equal(o0[~tch], g0[~tch]) and np.array_equal(o1[~tch], g1[~tch])):
            raise SystemExit(f"FATAL: {sid} — 다시 그린 자리 밖에서 세트의 사진이 원본과 다르다 (배경 캐시가 바뀌었나)")
        p0, p1 = stretch_params(o0), stretch_params(o1)
        d = [stretch(o0, *p0), stretch(g0, *p0), stretch(o1, *p1), stretch(g1, *p1)]
        lab = label_rgb(part, ann)

        # ----- 전체 -----
        lim = Image.fromarray(half(lab))
        dr = ImageDraw.Draw(lim)
        for obj in m["defects"]:
            y, x, hh, ww = (int(obj[k]) // 2 for k in ("y", "x", "h", "w"))
            dr.rectangle([x - 2, y - 2, x + ww + 2, y + hh + 2], outline=(110, 110, 110) if obj["cls"] == "blank" else (0, 0, 0), width=2)
        n_by = {c: sum(1 for o in m["defects"] if o["cls"] == c) for c in list(man["classes"]) + ["blank"]}
        txt = " · ".join(f"{c} {k}" for c, k in n_by.items() if k)
        ph = [half(x) for x in d]
        ph[1] = stamp(ph[1], f"redrawn {100 * tch.mean():.1f}% of pixels")
        rows_full.append({"label": f"{sid} · {b} L{m['orig_layer']}", "tiles": [stamp(np.asarray(lim), txt)] + ph})

        # ----- 확대: 대상 클래스의 가장 큰 객체 -----
        obj = max((o for o in m["defects"] if o["cls"] == target), key=lambda o: o["px"])
        side = int(np.clip(max(obj["h"], obj["w"]) + 2 * PAD, 160, 420))
        cy, cx = obj["y"] + obj["h"] // 2, obj["x"] + obj["w"] // 2
        y0 = int(np.clip(cy - side // 2, 0, ann.shape[0] - side))
        x0 = int(np.clip(cx - side // 2, 0, ann.shape[1] - side))
        sl = (slice(y0, y0 + side), slice(x0, x0 + side))
        lz = lab[sl].copy()
        lz[boundary(tch[sl])] = (0, 0, 0)
        up = lambda a, nearest=False: np.asarray(Image.fromarray(a).resize((ZOOM_TILE, ZOOM_TILE), Image.NEAREST if nearest else Image.BICUBIC))
        rows_zoom.append({"label": f"{sid} · {b} · {target}",
                          "tiles": [stamp(up(lz, True), f"{target} · {obj['px']} px · {side}×{side} crop")] + [up(x[sl]) for x in d]})
        rec.append({"id": sid, "build": b, "orig_layer": int(m["orig_layer"]), "row": r, "target": target, "objects": n_by,
                    "touched_frac": float(tch.mean()), "zoom": {"cls": target, "px": int(obj["px"]), "y0": y0, "x0": x0, "side": side,
                                                               "shape_from": obj.get("shape_from")}})
        print(f"[insert_sheet] {sid}  {b} L{m['orig_layer']}  대상 {target}  객체 {n_by}  다시 그린 화소 {100 * tch.mean():.1f}%")

    n_pages = int(np.ceil(len(rows_full) / args.rows_per_page))
    for k in range(n_pages):
        chunk = rows_full[k * args.rows_per_page:(k + 1) * args.rows_per_page]
        render_page(chunk, cols_full, f"Insert set '{man['name']}' — label map and photos before / after inserting defects    page {k + 1} / {n_pages}",
                    notes, out / f"full_{k + 1:02d}.png")
    # 확대 그림은 폭이 좁다 — 설명을 줄 바꿈해서 넣는다 (글자 19 px, 한 글자 약 10 px)
    width_chars = (62 + len(cols_zoom) * (ZOOM_TILE + 8)) // 10
    notes_zoom = tuple(line for n in notes for line in textwrap.wrap(n, width_chars))
    render_page(rows_zoom, cols_zoom, f"Insert set '{man['name']}' — one inserted object per layer, enlarged",
                notes_zoom, out / "zoom.png")
    (out / "samples.json").write_text(json.dumps({"set": man["name"], "set_created": man["created"], "n": len(rec), "samples": rec},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[insert_sheet] → {out}  (full_01 – {n_pages:02d}.png, zoom.png)")


if __name__ == "__main__":
    main()
