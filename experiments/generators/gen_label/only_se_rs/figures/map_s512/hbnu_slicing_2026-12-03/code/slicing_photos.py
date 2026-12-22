"""슬라이싱 단면으로 만든 라벨 맵 (`label_maps_1036.npz`) 을 사진 생성 모델 (gen_photo 의 `fill_w256`) 에 넣어 사진 두 장을 그린다 (짧은 점검 — 저장소 코드가 아니다).

사진 생성 모델은 레이어를 통째로 그릴 때 진짜 사진의 가장자리 5% (52 px) 를 "아는 화소" 로 받는다 (`gen_photo/synth/layer.py`). 가장자리를 두 가지로 줬다:
    hbnu   공정 PR-2-1363 의 진짜 사진 (라벨 맵의 배치가 이 공정의 것이다) — 생성 모델이 본 적 없는 장비
    ornl   ORNL B3 의 진짜 사진 (배경 캐시) — 생성 모델이 배운 장비
그리는 설정은 세트를 만들 때의 기본값 그대로다 (DDIM 50 단계 · guidance 2 · quad · 창 간격 192 · spiral).

    cd 3DP_VPPM && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from DefSeg_AM.common.data.image_utils import resize_image_uint8
from DefSeg_AM.gen_photo import config_genaug as cfg
from DefSeg_AM.gen_photo.data.canvas_pool import CanvasPool
from DefSeg_AM.gen_photo.sampling.fill import load_generator
from DefSeg_AM.gen_photo.synth.layer import draw_layers, frame_px
from DefSeg_AM.gen_labelmap.sampling.sheet import COLORS, _font

OUT = Path(__file__).resolve().parent.parent   # 스크립트는 code/ 안에 있다 — 결과 · 입력은 그 위의 점검 폴더
PHOTO_DIR = OUT / "photos_fill_w256"
HBNU = cfg.PROJECT_ROOT / "HBNU_Data" / "HBNU_Dataset_pbf-2026.11"
LAYERS = [3, 60, 99, 115, 130, 159, 200, 250, 300, 340]
MAP_KEY = "L{n:03d}_g8_n42"                                   # 층마다 라벨 맵 하나 (guidance 8 · 처음 잡음 42)
HBNU_PHOTOS = {115: "0000127", 130: "0000128", 159: "0000129"}   # PR-2-1363 의 사진이 있는 층 → 데이터셋의 id
ORNL_BUILD, ORNL_ROW = "B3", 300
S = cfg.IMG_SIZE
E = frame_px(S)


def hbnu_layer_for(n: int) -> int:
    """가장자리를 빌릴 PR-2-1363 의 층 — 높이가 가장 가까운 것."""
    return min(HBNU_PHOTOS, key=lambda k: abs(k - n))


def read_hbnu(layer: int):
    return [resize_image_uint8(np.asarray(Image.open(HBNU / "visible" / v / f"{HBNU_PHOTOS[layer]}.png").convert("L")), S) for v in ("0", "1")]


def label_rgb(lab: np.ndarray) -> np.ndarray:
    img = np.empty(lab.shape + (3,), np.uint8)
    img[:] = COLORS["powder"]
    img[lab == 1] = COLORS["part"]
    img[lab == 4] = COLORS["RS"]
    img[lab == 6] = COLORS["SE"]
    return img


device = torch.device("cuda")
model, diff, ck = load_generator(cfg.ckpt_dir(cfg.RUN_NAME) / "last.pt", device)
maps = np.load(OUT / "label_maps_1036.npz")
labels = np.stack([maps[MAP_KEY.format(n=n)] for n in LAYERS]).astype(np.uint8)
assert labels.shape[1:] == (S, S) and set(np.unique(labels)) <= {0, 1, 4, 6}

real = {}
hb = {k: read_hbnu(k) for k in HBNU_PHOTOS}
real["hbnu"] = (np.stack([hb[hbnu_layer_for(n)][0] for n in LAYERS]), np.stack([hb[hbnu_layer_for(n)][1] for n in LAYERS]))
o0, o1, _ = CanvasPool((ORNL_BUILD,)).crop(ORNL_BUILD, ORNL_ROW, 0, 0, S, S)
real["ornl"] = (np.repeat(o0[None], len(LAYERS), 0), np.repeat(o1[None], len(LAYERS), 0))

PHOTO_DIR.mkdir(exist_ok=True)
gen, stats = {}, []
inner = np.zeros((S, S), bool)
inner[E:S - E, E:S - E] = True
for frame, (r0, r1) in real.items():
    t0 = time.time()
    g = draw_layers(model, diff, r0, r1, labels, seeds=[1000 + n for n in LAYERS])          # (B, 2, S, S) uint8
    gen[frame] = g
    print(f"{frame}: {len(LAYERS)} 장 {time.time() - t0:.0f}초", flush=True)
    for r, n in enumerate(LAYERS):
        for v in (0, 1):
            Image.fromarray(g[r, v]).save(PHOTO_DIR / f"L{n:03d}_{frame}_visible{v}.png")
        rec = {"layer": n, "frame": frame, "frame_source": f"PR-2-1363 L{hbnu_layer_for(n)}" if frame == "hbnu" else f"ORNL {ORNL_BUILD} cache row {ORNL_ROW}"}
        for name, cls in (("powder", 0), ("printed", 1), ("RS", 4), ("SE", 6)):
            m = (labels[r] == cls) & inner
            rec[name] = None if m.sum() < 50 else {"px": int(m.sum()), "median_v0": float(np.median(g[r, 0][m])), "median_v1": float(np.median(g[r, 1][m]))}
        rec["real_median_inside"] = [float(np.median(r0[r][inner])), float(np.median(r1[r][inner]))]
        stats.append(rec)

# ── 시트: 한 줄 = 층, 열 = 라벨 맵 · 그린 사진 둘 · 가장자리를 빌린 진짜 사진 둘
T = S // 2
f_big, f_mid, f_small = _font(24), _font(20), _font(16)
gap, top, colhead, rowhead = 6, 76, 34, 30
W = 5 * T + 6 * gap
Hrow = rowhead + T + 10


def tile(a: np.ndarray, gain: float) -> Image.Image:
    if a.ndim == 2:
        a = np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return Image.fromarray(a).resize((T, T), Image.BILINEAR if a.ndim == 2 else Image.NEAREST)


def sheet(frame: str, rows: list[int], path: Path, gain: float):
    im = Image.new("RGB", (W, top + colhead + len(rows) * Hrow), (255, 255, 255))
    d = ImageDraw.Draw(im)
    who = "HBNU PR-2-1363 real photo (machine NOT seen by the photo model)" if frame == "hbnu" else f"ORNL {ORNL_BUILD} real photo (machine the photo model was trained on)"
    d.text((8, 6), f"photo model {cfg.RUN_NAME} (step {ck.get('step', '?')}, EMA)  -  label map from slicing image -> two photos.  known frame (outer 5%) = {who}", fill=(0, 0, 0), font=f_big)
    d.text((8, 40), f"label map: dark = powder, light gray = part, red = RS, cyan = SE.   photos shown at half size, display gain x{gain:g} (saved files are not changed).   "
                    "visible 0 = after melting, visible 1 = after recoating", fill=(70, 70, 70), font=f_small)
    heads = ["label map (generated)", "GENERATED photo - visible 0", "GENERATED photo - visible 1", "REAL photo - visible 0 (frame source)", "REAL photo - visible 1 (frame source)"]
    for c, h in enumerate(heads):
        d.text((gap + c * (T + gap) + 2, top + 2), h, fill=(0, 0, 0), font=f_mid)
    for i, n in enumerate(rows):
        r = LAYERS.index(n)
        y = top + colhead + i * Hrow
        src = f"real photo = PR-2-1363 layer {hbnu_layer_for(n)}" + (" (same layer)" if n in HBNU_PHOTOS else " (nearest labelled layer)") if frame == "hbnu" else f"real photo = ORNL {ORNL_BUILD} (unrelated layout)"
        d.text((8, y + 2), f"slice layer {n}      {src}", fill=(0, 0, 120), font=f_mid)
        imgs = [label_rgb(labels[r]), gen[frame][r, 0], gen[frame][r, 1], real[frame][0][r], real[frame][1][r]]
        for c, a in enumerate(imgs):
            im.paste(tile(a, gain), (gap + c * (T + gap), y + rowhead))
    im.save(path)
    print(path, im.size)


for frame, gain in (("hbnu", 2.5), ("ornl", 1.0)):
    sheet(frame, LAYERS[:5], OUT / f"photo_sheet_{frame}_1_layers_003-130.png", gain)
    sheet(frame, LAYERS[5:], OUT / f"photo_sheet_{frame}_2_layers_159-340.png", gain)
(OUT / "photos.json").write_text(json.dumps({
    "photo_model": cfg.RUN_NAME, "step": ck.get("step"), "holdout": ck.get("config", {}).get("holdout"),
    "sampling": {"steps": cfg.SAMPLE_STEPS, "guidance": cfg.SAMPLE_CFG, "spacing": cfg.SET_SPACING, "stride": cfg.SET_STRIDE, "order": cfg.SET_ORDER},
    "label_maps": MAP_KEY, "frame_px": E, "photos": stats}, indent=1, ensure_ascii=False))
for rec in stats:
    f = lambda k: "-" if rec[k] is None else f"{rec[k]['median_v0']:.0f}/{rec[k]['median_v1']:.0f}"
    print(f"L{rec['layer']:3d} {rec['frame']:4s}  중앙값 (녹인 뒤/도포 뒤)  분말 {f('powder')}  부품 {f('printed')}  RS {f('RS')}  SE {f('SE')}   진짜 사진의 안쪽 {rec['real_median_inside'][0]:.0f}/{rec['real_median_inside'][1]:.0f}")
