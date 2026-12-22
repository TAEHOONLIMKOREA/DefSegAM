import sys, json
import numpy as np, h5py
from PIL import Image, ImageDraw, ImageFont
from DefSeg_AM.common import config as c
from DefSeg_AM.gen_labelmap.data.dscnn_se import read_layer, hdf5_path
OUT = sys.argv[1]
want = [("B2", 8), ("B2", 14), ("B2", 27), ("B2", 826), ("B2", 1355), ("B3", 5), ("B3", 7), ("B3", 12), ("B3", 103), ("B4", 6), ("B4", 304), ("B4", 612)]
PAL = np.array([[40,40,40],[170,170,170],[255,160,0],[230,40,40],[255,0,255],[120,200,120],[150,90,40],[0,220,255],[250,230,60],[90,90,255],[255,120,180],[60,160,90]], np.uint8)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
T = 420
tiles = []
for b, li in want:
    cad, lab = read_layer(b, li)
    with h5py.File(hdf5_path(b), "r") as f:
        v0 = np.clip(np.rint(np.asarray(f["slices/camera_data/visible/0"][li])), 0, 255).astype(np.uint8)
        v1 = np.clip(np.rint(np.asarray(f["slices/camera_data/visible/1"][li])), 0, 255).astype(np.uint8)
    col = np.full(lab.shape + (3,), (90, 0, 120), np.uint8); m = lab >= 0; col[m] = PAL[lab[m]]
    cadc = np.where(cad[..., None], np.uint8(175), np.uint8(38)).repeat(3, -1)
    ys, xs = np.nonzero(lab == 7)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    H = lab.shape[0]
    h = min(max(110, int(1.3 * max(ys.max() - ys.min(), xs.max() - xs.min()) / 2) + 40), H // 2)
    y0 = min(max(cy - h, 0), H - 2 * h); x0 = min(max(cx - h, 0), H - 2 * h)
    ims = [Image.fromarray(v0).convert("RGB"), Image.fromarray(v1).convert("RGB"), Image.fromarray(col), Image.fromarray(cadc)]
    row = Image.new("RGB", (7 * (T + 4), T + 26), (255, 255, 255))
    d = ImageDraw.Draw(row)
    cnt = np.bincount(lab[lab >= 0].ravel(), minlength=12)
    d.text((4, 3), f"{b} layer {li}  SE {cnt[7]} px(native)  RS {cnt[3]}  Spatter {cnt[8]}  v0 mean {v0.mean():.0f} v1 mean {v1.mean():.0f}  | melt, recoat, DSCNN, CAD | crop: recoat, DSCNN, CAD", fill=(0, 0, 0), font=font)
    for k, im in enumerate(ims):
        im2 = im.resize((T, T), Image.BILINEAR if k < 2 else Image.NEAREST)
        dd = ImageDraw.Draw(im2); s_ = T / H
        dd.rectangle((x0 * s_, y0 * s_, (x0 + 2 * h) * s_, (y0 + 2 * h) * s_), outline=(0, 255, 0), width=2)
        row.paste(im2, (k * (T + 4), 26))
    for k, im in enumerate(ims[1:]):
        row.paste(im.crop((x0, y0, x0 + 2 * h, y0 + 2 * h)).resize((T, T), Image.NEAREST), ((4 + k) * (T + 4), 26))
    tiles.append(row)
per = 6
for p in range(0, len(tiles), per):
    chunk = tiles[p:p + per]
    sheet = Image.new("RGB", (chunk[0].width, sum(t.height + 4 for t in chunk)), (255, 255, 255))
    y = 0
    for t in chunk:
        sheet.paste(t, (0, y)); y += t.height + 4
    sheet.save(f"{OUT}/early_p{p // per + 1}.png"); print("saved", p // per + 1, sheet.size)
