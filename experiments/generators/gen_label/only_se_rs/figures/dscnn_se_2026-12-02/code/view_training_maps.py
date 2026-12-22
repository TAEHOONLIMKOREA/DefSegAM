import sys, json
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from DefSeg_AM.gen_labelmap import config_labelmap as cfg
from DefSeg_AM.gen_labelmap.data.label_pool import LabelPool
from DefSeg_AM.gen_labelmap.data.maps import to_targets, make_coords
from DefSeg_AM.gen_labelmap.sampling.sheet import render
pool = LabelPool("f0")
want = ["ORNL-B2/0000008", "ORNL-B2/0000508", "ORNL-B2/0000826", "ORNL-B2/0001355", "ORNL-B3/0000007", "ORNL-B3/0000103",
        "ORNL-B4/0000325", "ORNL-B4/0000612", "ORNL-B5/0000578", "ORNL-B5/0000659", "ORNL-B5/0000660", "ORNL-B5/0001038"]
keys = [m["key"] for m in pool.layers]
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
coords = make_coords(cfg.MAP_SIZE, "cpu")
T = 512
sheet = Image.new("RGB", (4 * (T + 4), 3 * (T + 26)), (255, 255, 255))
d = ImageDraw.Draw(sheet)
for n, k in enumerate(want):
    i = keys.index(k)
    t = to_targets(torch.from_numpy(pool.frac[i:i + 1]).float() / 255.0, coords)
    img = render(t["cls"][0].numpy(), t["part"][0].numpy(), t["valid_b"][0].numpy())
    r, c = divmod(n, 4)
    sheet.paste(Image.fromarray(img), (c * (T + 4), r * (T + 26) + 24))
    cls = t["cls"][0].numpy()
    d.text((c * (T + 4) + 4, r * (T + 26) + 4), f"{k}  RS {int((cls == 1).sum())} cells  SE {int((cls == 2).sum())} cells  sw {t['sw'][0].tolist()}", fill=(0, 0, 0), font=font)
sheet.save(sys.argv[1]); print(sheet.size)
# 섞임 확인: 묶음 1,000 개의 출처 비율
from DefSeg_AM.gen_labelmap.data.maps import MapBatcher
b = MapBatcher(pool.frac, "cpu", seed=1, size=128)
data = np.array([m["data"] for m in pool.layers])
cnt = {}
n_batches_all3 = 0
for _ in range(1000):
    idx = b.sample(16, augment=False)["idx"].numpy()
    src = data[idx]
    for s in src: cnt[s] = cnt.get(s, 0) + 1
    n_batches_all3 += len(set(src)) == 3
tot = sum(cnt.values())
print({k: round(v / tot, 3) for k, v in cnt.items()}, "batches(16) with all three sources:", n_batches_all3 / 1000)
# 스위치 조합
sw = MapBatcher(pool.frac, "cpu", seed=1).all_classes()
rs_on = (sw == 1).flatten(1).sum(1) >= cfg.MIN_SWITCH_CELLS; se_on = (sw == 2).flatten(1).sum(1) >= cfg.MIN_SWITCH_CELLS
for name in cfg.DATA_NAMES:
    m = torch.from_numpy(data == name)
    print(name, int(m.sum()), {(a, b_): int((m & (rs_on == bool(a)) & (se_on == bool(b_))).sum()) for a in (0, 1) for b_ in (0, 1)})
print("all", {(a, b_): int(((rs_on == bool(a)) & (se_on == bool(b_))).sum()) for a in (0, 1) for b_ in (0, 1)})
