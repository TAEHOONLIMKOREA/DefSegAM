"""Spatter 의 모양을 숫자로 — 사람 GT · DSCNN 예측 (pseudo label) · 지금의 결함 맵 모델 (`all_8_defects` 의 `map_c8_s512`) 이 만든 맵을 같은 격자 (512²) 에서 견준다.

이 실험 (DSCNN 예측을 먼저 학습 → 사람 GT 를 추가로 학습) 을 시작한 까닭이 "만든 맵의 Spatter 가 이상한 모양" 이라, 학습 전에 세 가지를 재 둔다 (2026-12-13, CPU):
    ① 사람 GT 의 Spatter 는 어떤 모양인가 (맞춰야 할 것)
    ② 지금 모델이 만든 Spatter 는 거기서 얼마나 벗어나 있는가 (고쳐야 할 것)
    ③ 1 단계가 배울 DSCNN 예측의 Spatter 는 어느 쪽에 가까운가 (먼저 배우면 도움이 될 모양인가)

레이어마다 (Spatter 가 4 칸 이상 있는 것만):
    share      판의 칸 가운데 Spatter 의 몫 (%)
    comps      조각 수 (8 방향으로 이어진 칸의 묶음)
    area_med   조각의 넓이의 중앙값 (칸)
    big        Spatter 칸 가운데 100 칸 이상인 조각에 든 몫
    on_part    Spatter 칸 가운데 부품 자리 위에 있는 몫
    near_part  Spatter 칸 가운데 부품에서 4 칸 안에 있는 몫 (부품 위 포함)
    fill       조각의 넓이 / 조각을 감싸는 네모의 넓이 (9 칸 이상인 조각의 평균 — 둥근 점은 높고, 가지를 뻗은 덩어리는 낮다)

실행 (CWD = DefSeg_AM 의 부모 폴더):
    DefSeg_AM/venv/bin/python DefSeg_AM/experiments/generators/gen_label/dscnn_pretrain_gt_finetune/figures/code/spatter_check_2026-12-13/spatter_shape.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]                                # …/DefSeg_AM
sys.path.insert(0, str(REPO.parent))

import torch  # noqa: E402

from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune import config_pretrain_finetune as cfg  # noqa: E402
from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.data.maps import make_coords, to_targets  # noqa: E402

SP = cfg.GEN_ABBRS.index("SP") + 1                    # 맵의 채널 번호
EIGHT = np.ones((3, 3), bool)
BIG = 100                                             # "큰 조각" 의 넓이 (칸)
NEAR = 4                                              # "부품 가까이" 의 거리 (칸)
DSCNN_EVERY = 10                                      # DSCNN 예측은 열 층에 한 층만 잰다
GENERATED = REPO / "experiments/generators/gen_label/all_8_defects/figures/map_c8_s512/code/placement_check_2026-12-13/maps_held65.npz"


def layer_stats(sp: np.ndarray, part: np.ndarray) -> dict | None:
    n = int(sp.sum())
    if n < cfg.MIN_SWITCH_CELLS:
        return None
    lab, k = ndi.label(sp, structure=EIGHT)
    area = np.bincount(lab.ravel())[1:]
    fills = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        if area[i] >= 9:
            fills.append(area[i] / ((sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)))
    near = ndi.binary_dilation(part, structure=EIGHT, iterations=NEAR)
    return {"share": n / sp.size * 100, "comps": int(k), "area_med": float(np.median(area)), "area_p90": float(np.percentile(area, 90)),
            "big": float(area[area >= BIG].sum() / n), "on_part": float((sp & part).sum() / n), "near_part": float((sp & near).sum() / n),
            "fill": float(np.mean(fills)) if fills else float("nan"), "areas": area}


def summarize(name: str, rows: list[dict], n_layers: int) -> dict:
    out = {"set": name, "layers": n_layers, "layers_with_sp": len(rows)}
    for k in ("share", "comps", "area_med", "area_p90", "big", "on_part", "near_part", "fill"):
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        out[k] = {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "mean": float(v.mean())}
    areas = np.concatenate([r["areas"] for r in rows])
    cells = float(areas.sum())
    out["pooled"] = {"pieces": int(len(areas)), "area_median": float(np.median(areas)),
                     "cells_in_pieces_ge100": float(areas[areas >= BIG].sum() / cells), "cells_in_pieces_ge1000": float(areas[areas >= 1000].sum() / cells),
                     "cells_in_pieces_lt20": float(areas[areas < 20].sum() / cells)}
    return out


def gt_maps() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """사람 GT 의 풀 (319 장) → 칸별 클래스 · 부품 자리 (학습이 보는 것과 같은 문턱)."""
    frac = np.load(cfg.GT_POOL_FILE)["frac"]
    meta = json.loads(cfg.GT_POOL_META.read_text(encoding="utf-8"))
    coords = make_coords(cfg.MAP_SIZE, "cpu")
    cls, part = [], []
    for i in range(0, len(frac), 32):
        t = to_targets(torch.from_numpy(frac[i:i + 32]).float() / 255.0, coords)
        cls.append(t["cls"].numpy()); part.append(t["part"].numpy())
    return np.concatenate(cls), np.concatenate(part), [m["data"] for m in meta["layers"]]


def main():
    res, examples = [], {}

    cls, part, data = gt_maps()
    for name, sel in (("사람 GT — 전부", np.arange(len(cls))), ("사람 GT — 기존 GT (ORNL 장비)", np.flatnonzero(np.array(data) == "legacy")),
                      ("사람 GT — HBNU", np.flatnonzero(np.array(data) == "hbnu"))):
        rows = [r for i in sel if (r := layer_stats(cls[i] == SP, part[i])) is not None]
        res.append(summarize(name, rows, len(sel)))
    examples["human GT"] = (cls, part)

    st = np.load(cfg.DSCNN_POOL_STATS)
    mm = np.load(cfg.DSCNN_POOL_FILE, mmap_mode="r")
    d_cls, d_part = [], []
    for b in cfg.DSCNN_POOL_BUILDS:
        idx = np.flatnonzero(st["build"] == b)[::DSCNN_EVERY]
        p = np.asarray(mm[idx])
        c, pt = (p & cfg.P_CLS_MASK), (p & cfg.P_PART) > 0
        rows = [r for i in range(len(idx)) if (r := layer_stats(c[i] == SP, pt[i])) is not None]
        res.append(summarize(f"DSCNN 예측 — {b}" + (" (학습의 기본에서 뺀다)" if b not in cfg.DSCNN_BUILDS_DEFAULT else ""), rows, len(idx)))
        if b in cfg.DSCNN_BUILDS_DEFAULT:
            d_cls.append(c); d_part.append(pt)
    d_cls, d_part = np.concatenate(d_cls), np.concatenate(d_part)
    rows = [r for i in range(len(d_cls)) if (r := layer_stats(d_cls[i] == SP, d_part[i])) is not None]
    res.append(summarize("DSCNN 예측 — 학습의 기본 (B2 – B5)", rows, len(d_cls)))
    examples["DSCNN pseudo label"] = (d_cls, d_part)

    if GENERATED.is_file():
        z = np.load(GENERATED)
        for key, name in (("real", "뺀 사람 GT 65 장 (아래 만든 맵과 같은 배치)"), ("g2_s1234", "만든 맵 — map_c8_s512 · guidance 2"), ("g4_s1234", "만든 맵 — map_c8_s512 · guidance 4")):
            rows = [r for i in range(len(z[key])) if (r := layer_stats(z[key][i] == SP, z["part"][i])) is not None]
            res.append(summarize(name, rows, len(z[key])))
        examples["generated (map_c8_s512, guidance 4)"] = (z["g4_s1234"], z["part"])

    (HERE / "spatter_shape.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'':44s} 층    SP층   몫%(중앙)  조각수  조각넓이  큰조각몫  부품위  부품가까이  채움")
    for r in res:
        print(f"{r['set']:<44s} {r['layers']:5d} {r['layers_with_sp']:5d}   {r['share']['median']:7.3f}  {r['comps']['median']:6.0f}  {r['area_med']['median']:7.1f}   "
              f"{r['pooled']['cells_in_pieces_ge100']:6.2f}   {r['on_part']['median']:5.2f}    {r['near_part']['median']:5.2f}     {r['fill']['median']:5.2f}")

    # 본보기 그림 — 세트마다 Spatter 의 양이 중앙값에 가까운 네 장 (부품 = 회색, Spatter = 자홍, 그 밖의 결함은 그리지 않는다)
    from PIL import Image, ImageDraw
    tiles, S = [], cfg.MAP_SIZE
    for name, (c, pt) in examples.items():
        n = (c == SP).reshape(len(c), -1).sum(1)
        ok = np.flatnonzero(n >= cfg.MIN_SWITCH_CELLS)
        order = ok[np.argsort(np.abs(n[ok] - np.median(n[ok])))][:4]
        row = []
        for i in order:
            img = np.full((S, S, 3), cfg.COLORS["powder"], np.uint8)
            img[pt[i]] = cfg.COLORS["part"]
            img[c[i] == SP] = cfg.COLORS["SP"]
            row.append(img)
        tiles.append((name, row))
    sheet = Image.new("RGB", (4 * (S + 6) + 6, len(tiles) * (S + 30) + 6), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for r, (name, row) in enumerate(tiles):
        d.text((8, 6 + r * (S + 30)), f"{name} - layers with a median amount of Spatter (part = grey, Spatter = magenta)", fill=(0, 0, 0))
        for k, img in enumerate(row):
            sheet.paste(Image.fromarray(img), (6 + k * (S + 6), 24 + r * (S + 30)))
    sheet.save(HERE / "spatter_examples.png")
    print(f"→ {HERE / 'spatter_shape.json'} · spatter_examples.png")


if __name__ == "__main__":
    main()
