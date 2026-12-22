"""진짜 사람 GT 에서 넓은 IS · PS 영역 안의 부품이 어떻게 보이는가 — [라벨 · visible/0 (용융 직후) · visible/1 (도포 직후)] (2026-12-15).

`exposed.json` (`measure_exposed.py`) 에서 결함 구역의 부품 화소가 많은 레이어를 고른다. 사진은 표시만 늘인다 (레이어마다 0.5 – 99.8 백분위). 데이터를 읽기만 한다.

    cd /home/taehoon && DefSeg_AM/venv/bin/python -B "<이 파일>"
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_exposed as me  # noqa: E402
from DefSeg_AM.experiments.generators.gen_dataset import make_slicing_dataset as m  # noqa: E402  (색 · 글꼴만)

PICK = [("hbnu", "0000045", "IS"), ("hbnu", "0000060", "IS"), ("hbnu", "0000059", "PS"), ("hbnu", "0000133", "PS"), ("legacy", "0000009", "IS"), ("legacy", "0000038", "IS")]
C = 520


def main() -> None:
    data = json.loads((HERE / "exposed.json").read_text(encoding="utf-8"))["data"]
    gap, cap, top = 8, 30, 44
    im = Image.new("RGB", (3 * C + 4 * gap, top + len(PICK) * (C + cap + 6)), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    f_h, f_c = m.font(20, True), m.font(17)
    for c, h in enumerate(["라벨 (사람 GT)", "visible/0 — 용융 직후 (진짜)", "visible/1 — 도포 직후 (진짜)"]):
        dr.text((gap + c * (C + gap), 10), h, fill=(0, 0, 0), font=f_h)
    for i, (name, rid, d) in enumerate(PICK):
        r = next(x for x in data[name]["layers"] if x["id"] == rid and x["defect"] == d)
        root = me.SETS[name]
        lab = np.load(root / "annotations" / f"{rid}.npy")
        v0, v1 = me.gray(root / "visible/0" / f"{rid}.png"), me.gray(root / "visible/1" / f"{rid}.png")
        lo, hi = np.percentile(np.concatenate([v0.ravel()[::50], v1.ravel()[::50]]), [0.5, 99.8])
        ph = lambda v: Image.fromarray((np.clip((v - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)).resize((C, C), Image.BILINEAR).convert("RGB")
        li = Image.fromarray(np.where((lab < 0)[..., None], np.array([255, 255, 255], np.uint8), m.PAL[np.clip(lab, 0, 9)])).resize((C, C), Image.NEAREST)
        y = top + i * (C + cap + 6)
        z, n = r["defect_zone"], r.get("normal_zone")
        dr.text((gap, y + 4), f"{name} {rid} · {r['process']} L{r['layer']} · {d} 가 사진의 {r['share'] * 100:.0f}% · {d} 구역의 부품: 드러난 정도 E {z['E']:.2f} · 두 사진의 상관 {z['corr']:.2f} · SE 로 칠한 몫 {r['se_share']:.2f}"
                + (f"  |  보통 구역의 부품: E {n['E']:.2f}" if n else ""), fill=(0, 0, 0), font=f_c)
        for c, t in enumerate([li, ph(v0), ph(v1)]):
            im.paste(t, (gap + c * (C + gap), y + cap))
    im.save(HERE / "sheet_real_examples.png")
    print(HERE / "sheet_real_examples.png")


if __name__ == "__main__":
    main()
