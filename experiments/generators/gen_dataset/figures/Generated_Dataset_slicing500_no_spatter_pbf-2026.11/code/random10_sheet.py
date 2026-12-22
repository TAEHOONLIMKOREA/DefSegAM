"""만든 레이어 가운데 무작위 10 장을 네 칸으로 그린다 (2026-12-15, 사용자 요청) — [슬라이싱 맵 · 레이블 맵 · visible/0 · visible/1].

  슬라이싱 맵   슬라이싱 단면을 사진 틀에 놓은 부품 배치 — 생성 파이프라인의 입력 (`make_slicing_dataset.place_slice` 그대로: 시계 90° 돌려 리코팅 축을 가로로 맞춘 것. 흰색 = 재료)
  레이블 맵     `annotations/{id}.npy` (pbf-2026.11 의 색)
  visible/0 · 1 생성된 사진 두 장 (용융 직후 · 도포 직후). **표시만 밝게 한다** (줄마다의 배율을 줄 머리에 적는다 — 저장한 사진은 그대로다)

데이터를 읽기만 한다 (다시 그리지 않는다 — GPU 를 쓰지 않는다). 결과는 이 스크립트의 윗 폴더에 쓴다.

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
        "DefSeg_AM/experiments/generators/gen_dataset/figures/Generated_Dataset_slicing500_no_spatter_pbf-2026.11/code/random10_sheet.py"
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from DefSeg_AM.experiments.generators.gen_dataset import make_slicing_dataset as m

OUT = Path(__file__).resolve().parent.parent
ROOT = m.DATA_ROOT / m.NAME
SEED = 20261215          # 뽑는 seed (정함 — 그린 날짜)
N = 10
CELL = 460
DEFECT_WEIGHT = 3.0      # 줄여 그릴 때 결함의 가중 — 가는 줄 (RS) 이 사라지지 않게 (표시만)


def label_tile(lab: np.ndarray, cell: int) -> Image.Image:
    """레이블 맵을 cell² 로 줄인다 — 칸마다 넓이의 몫이 가장 큰 클래스 (결함에는 가중을 준다. 최근접으로 줄이면 2 화소짜리 줄이 빠진다)."""
    score = np.zeros((len(m.AB), cell, cell), np.float32)
    for c in range(len(m.AB)):
        mask = lab == c
        if mask.any():
            score[c] = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((cell, cell), Image.BOX), np.float32) * (DEFECT_WEIGHT if c >= 2 else 1.0)
    return Image.fromarray(m.PAL[score.argmax(0)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--out", default=str(OUT / "random10_4col.png"))
    args = ap.parse_args()

    with open(ROOT / "index.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    pick = sorted(np.random.default_rng(args.seed).choice(len(rows), size=args.n, replace=False).tolist())
    rows = [rows[i] for i in pick]
    print("고른 레이어:", " ".join(r["id"] for r in rows))

    gap, cap, top, left = 8, 34, 128, 12
    f_t, f_h, f_c, f_l = m.font(28, True), m.font(21, True), m.font(18), m.font(18)
    W = 2 * left + 4 * CELL + 3 * gap
    H = top + len(rows) * (CELL + cap + 10) + 6
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((left, 8), f"{m.NAME} — 무작위 {len(rows)} 장 (seed {args.seed})", fill=(0, 0, 0), font=f_t)
    x = left
    for c in range(len(m.NAMES)):
        if m.AB[c] == m.DROP:
            continue
        d.rectangle([x, 54, x + 18, 72], fill=tuple(int(v) for v in m.PAL[c]), outline=(90, 90, 90))
        d.text((x + 24, 50), m.NAMES[c], fill=(0, 0, 0), font=f_l)
        x += 34 + int(d.textlength(m.NAMES[c], font=f_l))
    heads = ["슬라이싱 맵 (입력 — 사진 틀에 놓은 단면)", "레이블 맵 (annotations)", "visible/0 — 용융 직후 (생성)", "visible/1 — 도포 직후 (생성)"]
    for k, h in enumerate(heads):
        d.text((left + k * (CELL + gap), 92), h, fill=(0, 0, 0), font=f_h)

    record = []
    for i, r in enumerate(rows):
        meta = json.loads((ROOT / "meta" / f"{r['id']}.json").read_text(encoding="utf-8"))
        part = m.place_slice(r["slicing_set"], int(r["layer"]))
        lab = np.load(ROOT / "annotations" / f"{r['id']}.npy")
        ph = [np.asarray(Image.open(ROOT / "visible" / str(v) / f"{r['id']}.png")) for v in (0, 1)]
        gain = float(min(4.0, 235.0 / max(np.percentile(np.concatenate([p.ravel()[::5] for p in ph]), 99.7), 1.0)))
        gain = max(gain, 1.0)                                              # 밝은 레이어는 그대로 둔다
        total = lab.size
        share = {a: 100.0 * meta["label_px"][a] / total for a in m.AB[2:] if meta["label_px"][a] > 0}
        have = " ".join(f"{a} {v:.1f}%" if v >= 0.05 else f"{a} <0.1%" for a, v in share.items()) or "없음"
        py = top + i * (CELL + cap + 10)
        d.text((left, py + 4), f"{r['id']}  ·  {r['slicing_set']} L{r['layer']}  ·  켠 결함 {r['switches_on']}  ·  라벨의 결함 {have}  ·  밝기 입력 {float(r['bright_in0']):.0f} / {float(r['bright_in1']):.0f}"
               f"  ·  사진 표시 ×{gain:.1f}" + (f"  ·  {r['flags']}" if r["flags"] else ""), fill=(0, 0, 0), font=f_c)
        tiles = [Image.fromarray(part.astype(np.uint8) * 255).resize((CELL, CELL), Image.BOX).convert("RGB"), label_tile(lab, CELL)] + \
                [Image.fromarray(np.clip(p.astype(np.float32) * gain, 0, 255).astype(np.uint8)).resize((CELL, CELL), Image.BILINEAR).convert("RGB") for p in ph]
        for k, t in enumerate(tiles):
            px = left + k * (CELL + gap)
            im.paste(t, (px, py + cap))
            d.rectangle([px, py + cap, px + CELL - 1, py + cap + CELL - 1], outline=(150, 150, 150))
        record.append({"id": r["id"], "set": r["slicing_set"], "layer": int(r["layer"]), "switches_on": r["switches_on"], "flags": r["flags"], "display_gain": round(gain, 2)})
    im.save(args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps({"seed": args.seed, "layers": record}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {args.out}  ({W} × {H})")


if __name__ == "__main__":
    main()
