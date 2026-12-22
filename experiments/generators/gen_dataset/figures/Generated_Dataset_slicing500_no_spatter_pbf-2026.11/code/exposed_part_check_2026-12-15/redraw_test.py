"""고칠 길의 시험 — IS · PS 구역 안의 부품을 도포 직후 사진에서 드러나게 그릴 수 있는가 (2026-12-15).

만든 레이어 여섯 장 (IS 셋 · PS 셋) 을 같은 조건 (사진 seed · 밝기 입력 · 장비 · guidance) 으로 다시 그린다. 달라지는 것은 하나씩이다:
  orig   저장한 라벨 그대로                       — 저장한 사진과 같은지 (다시 그릴 수 있는지) 의 확인
  se     결함 구역 안의 Printed 화소 → Super Elevation  — 라벨로 푸는 길. 분류 체계의 SE = "Deposition 에서 파우더에 안 덮인 모든 출력물 부분", 기존 GT 가 그렇게 칠해져 있다
  copy   orig 의 사진에서 결함 구역 안의 부품 화소만 용융 직후 사진의 것으로 바꾼다 (경계는 2 화소 흐리게) — 사진에서 푸는 길. 모델을 쓰지 않는다

결함 구역 = 규칙이 놓은 IS / PS 의 범위 (`front_extent.py` 가 되찾은 `front_extents.npz`) 안의 부품 화소. **데이터셋은 건드리지 않는다** — 결과는 이 폴더에만 쓴다.
(처음에는 구역을 "가장 가까운 부품 아닌 화소의 라벨" 로 어림했는데, 속에 홈이 있는 큰 부품에서는 테두리의 가는 띠만 잡혀서 진짜 범위로 바꿨다.)
orig 는 저장한 사진을 쓴다 (같은 조건으로 다시 그리면 화소 하나 다르지 않은 것을 처음 시험에서 여섯 장 모두 확인했다). GPU 한 대 (6 장을 그린다 — 약 2분. 학습이 아니다).

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B "<이 파일>" | tee "<이 폴더>/redraw_test.log"
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from DefSeg_AM.experiments.generators.gen_dataset import make_slicing_dataset as m
from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.sampling.fill import load_generator
from DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.synth.layer import draw_layers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_exposed as me  # noqa: E402

ROOT = m.DATA_ROOT / m.NAME
PICK = [("0000192", "IS"), ("0000423", "IS"), ("0000014", "IS"), ("0000010", "PS"), ("0000151", "PS"), ("0000410", "PS")]   # 앞의 둘은 사용자가 본 시트 (random10_4col) 의 레이어
CODE = {"IS": me.IS, "PS": me.PS}
CELL = 400


def up(mask: np.ndarray, out: int) -> np.ndarray:
    s = mask.shape[0]
    ix = np.minimum(np.arange(out) * s // out, s - 1)
    return mask[ix][:, ix]


def load_extents() -> dict:
    z = np.load(HERE / "front_extents.npz")
    S = int(z["size"])
    return {(str(i), str(d)): np.unpackbits(b)[:S * S].reshape(S, S).astype(bool) for i, d, b in zip(z["ids"], z["defect"], z["bits"])}


def stats(lab, ext, v0, v1, code) -> dict:
    """구역 = 범위 안의 부품. 둘레 = 부품 밖 12 화소 띠 가운데 범위 안의 그 결함 화소. 보통 구역 = 범위 밖의 부품 · 분말."""
    part = (lab == me.PRT) | (lab == me.SE) | (lab == me.OM)
    do = ndi.distance_transform_edt(~part)
    ring = (do > 0) & (do <= me.RING)
    zd, rd, zn, rn = part & ext, ring & ext & (lab == code), part & ~ext, ring & ~ext & (lab == me.POW)
    out = {"defect_zone": me.zone_stats(v0.astype(np.float32), v1.astype(np.float32), zd, rd)}
    if min(zn.sum(), rn.sum()) >= me.MIN_PX:
        out["normal_zone"] = me.zone_stats(v0.astype(np.float32), v1.astype(np.float32), zn, rn)
    return out


def main() -> None:
    dev = torch.device("cuda")
    pmodel, pdiff, ck = load_generator(m.pcfg.ckpt_dir(m.PHOTO_RUN) / "last.pt", dev)
    src_id = list(ck["config"]["sources"]).index(m.SOURCE)
    metas = [json.loads((ROOT / "meta" / f"{i}.json").read_text(encoding="utf-8")) for i, _ in PICK]
    labs = [np.load(ROOT / "annotations" / f"{i}.npy").astype(np.uint8) for i, _ in PICK]
    stored = [np.stack([np.asarray(Image.open(ROOT / "visible" / str(v) / f"{i}.png")) for v in (0, 1)]) for i, _ in PICK]
    exts = load_extents()
    ext = [up(exts[(i, d)], labs[0].shape[0]) for i, d in PICK]
    zone = [e & ((lab == me.PRT) | (lab == me.SE) | (lab == me.OM)) for e, lab in zip(ext, labs)]
    labs_se = []
    for lab, z in zip(labs, zone):
        x = lab.copy()
        x[z & (lab == me.PRT)] = me.SE
        labs_se.append(x)
    seeds = [int(x["photo_seed"]) for x in metas]
    bri = np.array([x["bright_in"] for x in metas], np.float32) / 255.0
    src = np.full(len(PICK), src_id, np.int64)

    def draw(labels):
        t0 = time.time()
        out = draw_layers(pmodel, pdiff, None, None, np.stack(labels), seeds=seeds, guidance=m.PHOTO_GUIDANCE, frame=False, source=src, bright=bri)
        print(f"  {len(labels)} 장 {time.time() - t0:.0f}초", flush=True)
        return out

    p_orig = np.stack(stored)                                    # 저장한 사진 (다시 그린 것과 같다)
    print("se 를 그린다"); p_se = draw(labs_se)
    res, tiles = [], []
    for k, (sid, d) in enumerate(PICK):
        w = np.clip(ndi.gaussian_filter(zone[k].astype(np.float32), 2.0) * 1.6, 0, 1) * ndi.binary_dilation(zone[k], iterations=3)
        v1c = np.clip(p_orig[k, 1] * (1 - w) + p_orig[k, 0] * w, 0, 255).astype(np.uint8)
        rec = {"id": sid, "defect": d, "set": metas[k]["set"], "layer": metas[k]["layer"], "zone_part_px": int(zone[k].sum()),
               "zone_share_of_part": float(zone[k].sum() / max(int(((labs[k] == me.PRT) | (labs[k] == me.SE) | (labs[k] == me.OM)).sum()), 1)),
               "stored": stats(labs[k], ext[k], stored[k][0], stored[k][1], CODE[d]),
               "se": stats(labs[k], ext[k], p_se[k, 0], p_se[k, 1], CODE[d]),        # 구역은 원래 라벨로 잰다 (se 라벨에서도 부품은 같은 화소다)
               "copy": stats(labs[k], ext[k], p_orig[k, 0], v1c, CODE[d]),
               "se_v0_change_in_zone": float(np.abs(p_se[k, 0].astype(float) - p_orig[k, 0].astype(float))[zone[k]].mean()),
               "se_v1_change_outside_zone": float(np.abs(p_se[k, 1].astype(float) - p_orig[k, 1].astype(float))[~ndi.binary_dilation(zone[k], iterations=20)].mean())}
        res.append(rec)
        print(f"{sid} {d} {metas[k]['set']} L{metas[k]['layer']}: 범위 안의 부품 {rec['zone_share_of_part'] * 100:.0f}%  |  E  저장 {rec['stored']['defect_zone']['E']:.2f} → se {rec['se']['defect_zone']['E']:.2f} · copy {rec['copy']['defect_zone']['E']:.2f}"
              f"  |  corr 저장 {rec['stored']['defect_zone']['corr']:.2f} → se {rec['se']['defect_zone']['corr']:.2f} · copy {rec['copy']['defect_zone']['corr']:.2f}"
              f"  |  se: 구역 안 v0 의 변화 {rec['se_v0_change_in_zone']:.1f} · 구역 밖 v1 의 변화 {rec['se_v1_change_outside_zone']:.1f}", flush=True)
        np.savez_compressed(HERE / f"redraw_{sid}.npz", label=labs[k], label_se=labs_se[k], zone=zone[k], orig=p_orig[k], se=p_se[k], copy_v1=v1c)
        tiles.append((sid, d, metas[k], labs[k], labs_se[k], p_orig[k], p_se[k], v1c, rec))
    (HERE / "redraw_test.json").write_text(json.dumps({"photo_run": m.PHOTO_RUN, "guidance": m.PHOTO_GUIDANCE, "source": m.SOURCE, "layers": res}, indent=1), encoding="utf-8")

    # 시트 — [라벨 · v0 · v1 (지금) | se 의 라벨 · se 의 v0 · se 의 v1 | copy 의 v1]
    heads = ["라벨 (지금)", "visible/0 (지금)", "visible/1 (지금)", "라벨 (se — 구역 안의 부품 → SE)", "visible/0 (se)", "visible/1 (se)", "visible/1 (copy)"]
    gap, cap, top = 6, 30, 44
    W, H = len(heads) * (CELL + gap) + gap, top + len(tiles) * (CELL + cap + 6)
    im = Image.new("RGB", (W, H), (255, 255, 255)); dr = ImageDraw.Draw(im)
    f_h, f_c = m.font(20, True), m.font(17)
    for c, h in enumerate(heads):
        dr.text((gap + c * (CELL + gap), 10), h, fill=(0, 0, 0), font=f_h)
    for r, (sid, d, meta, lab, lab_se, po, ps, v1c, rec) in enumerate(tiles):
        y = top + r * (CELL + cap + 6)
        gain = min(2.0, 150.0 / max(float(np.percentile(po, 99.5)), 1.0))
        dr.text((gap, y + 4), f"{sid} · {meta['set']} L{meta['layer']} · {d} · 드러난 정도 E: 지금 {rec['stored']['defect_zone']['E']:.2f} → se {rec['se']['defect_zone']['E']:.2f} · copy {rec['copy']['defect_zone']['E']:.2f}   (사진 표시 ×{gain:.2f})", fill=(0, 0, 0), font=f_c)
        def ph(a): return Image.fromarray(np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)).resize((CELL, CELL), Image.BILINEAR).convert("RGB")
        def lb(a): return Image.fromarray(m.PAL[a]).resize((CELL, CELL), Image.NEAREST)
        for c, t in enumerate([lb(lab), ph(po[0]), ph(po[1]), lb(lab_se), ph(ps[0]), ph(ps[1]), ph(v1c)]):
            im.paste(t, (gap + c * (CELL + gap), y + cap))
    im.save(HERE / "sheet_redraw_test.png")
    print("시트:", HERE / "sheet_redraw_test.png")


if __name__ == "__main__":
    main()
