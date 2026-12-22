"""학습용 생성 데이터셋을 만든다 — HBNU 슬라이싱 단면 → 결함 맵 → 사진 두 장 (2026-12-14, 사용자 요청).

사용자가 준 조건 셋:
  1. 결함 생성 규칙은 그대로 걸되 **Spatter 는 빼고** 만든다
  2. 부품 배치는 `Data/HBNU/Slicing_Img/` 의 슬라이싱 데이터셋 셋에서 — 무작위로 뽑되 **모양이 겹치지 않게 띄엄띄엄**, **파트 면적이 너무 작은 단면은 뺀다**
  3. **500 레이어**

만드는 법은 `experiments/generators/figures/slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_no_spatter_2026-12-14/` 의 것 그대로다 (다시 학습하지 않는다):
  결함 맵  `gen_label/dscnn_pretrain_gt_finetune` 의 `finetune_gt_s512` (EMA 사본 · guidance 4) + 결함 생성 규칙 전부 (`gen_label/rules` — T1 · T3 · D1 · T2 · U1 · U2 · U3).
           Spatter 는 (가) 스위치를 끄고 (나) 그리는 단계마다 그 채널을 모든 칸에서 끈다
  사진     `gen_photo/ornl_hbnu_gt` 의 `fill_w256_cond_gtall` — 진짜 화소 없이 판 전체 (frame=False), 장비 `hbnu_mc2`, guidance 2

**드러난 부품 (규칙 U4 — 2026-12-15, 사용자가 찾은 오류를 고친 것)**: IS · PS 의 범위 안에 든 부품은 분말에 덮이지 않는다 — 도포 직후 사진에서 드러나야 하고, 그 부품은 Super Elevation 이다.
  규칙은 IS · PS 를 분말 칸에만 칠하고 (T1) 사진 모델은 라벨 맵만 보고 그려서, 그대로 두면 범위 안의 부품이 분말에 덮인 것처럼 그려진다. 그래서 사진을 그린 뒤에 `expose_parts` 가
  (가) 범위 안의 Printed 화소를 SE 로 바꾸고 (나) 도포 직후 사진의 그 부품 화소를 용융 직후 사진의 것으로 바꾼다. 사진 모델에는 바꾸기 전의 라벨을 준다 (용융 직후 사진은 그대로다).

명령 넷 (CWD = repo 의 부모 폴더):
  select     단면을 고르고 레이어마다의 조건 (스위치 · 쪽 · 밝기 · seed) 을 정해 `selection.json` 에 적는다 (CPU, 1 – 2분)
  generate   `selection.json` 대로 그린다 — 묶음 (레이어 BATCH 장) 단위로 저장하고, 끝난 묶음은 건너뛴다 (GPU 한 대. `--shard i/n` 으로 여러 GPU 에 나눈다)
  expose     규칙 U4 를 넣기 전에 만든 레이어 (meta 에 "exposed" 가 없는 것) 에 U4 를 건다 — 결함 맵 단계만 같은 seed 로 다시 돌려 범위를 얻고 (사진은 다시 그리지 않는다),
             다시 만든 라벨이 저장한 것과 같은지 확인한 뒤 라벨과 도포 직후 사진을 고친다. 고치기 전의 파일은 `--backup` 폴더에 남긴다 (GPU 한 대, 500 장에 약 7분. 지금의 generate 가 만든 레이어에는 할 일이 없다)
  finalize   `index.csv` · `classes.json` · `manifest.json` 을 쓰고 미리보기 시트를 그린다 (CPU)

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B -m DefSeg_AM.experiments.generators.gen_dataset.make_slicing_dataset select
    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B -m DefSeg_AM.experiments.generators.gen_dataset.make_slicing_dataset generate
    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B -m DefSeg_AM.experiments.generators.gen_dataset.make_slicing_dataset finalize

"정함" 이라고 적은 값은 Claude 가 고른 것이다 (사용자가 정한 것이 아니다 — 데이터셋의 README.md 에 모았다).
이 폴더는 생성 모델 둘과 규칙 폴더를 임포트한다 (모델의 코드는 고치지 않는다 — 부르기만 한다).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..gen_label.dscnn_pretrain_gt_finetune import config_pretrain_finetune as lcfg
from ..gen_photo.ornl_hbnu_gt import config_photo_hbnu as pcfg

HERE = Path(__file__).resolve().parent
FIGURE_DIR = HERE / "figures"

# ── 만드는 데이터셋 ───────────────────────────────────────────────────────
NAME = f"Generated_Dataset_slicing500_no_spatter_{lcfg.SCHEMA_VERSION}"      # 폴더 이름 (정함)
DATA_ROOT = lcfg.PROJECT_ROOT / "Data" / "Generated"                          # `Data/` 아래의 새 폴더 (정함 — 사용자: "Data/ 폴더 안에 새로운 폴더")
N_LAYERS = 500                                                                # 사용자가 준 값
DROP = "SP"                                                                   # 빼는 결함 — Spatter (사용자가 준 조건)
GROUP_PREFIX = "synth_"      # index.csv 의 process_code 의 머리 — v7 의 학습이 생성 세트 (`--synth-set <폴더>`) 로 읽을 때 요구하는 것 (`config_v7.SYNTH_GROUP_PREFIX`). 사람 GT 의 공정 이름과 겹치지 않는다

# ── 입력 — 슬라이싱 데이터셋 셋 ───────────────────────────────────────────
SLICING_ROOT = lcfg.PROJECT_ROOT / "Data" / "HBNU" / "Slicing_Img"
SLICING_SETS = {                                                              # 짧은 이름 (정함) → 폴더. process_code = "synth_<짧은 이름>"
    "downskin4": "20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm",     # 공정 PR-2-1363 의 배치 (2026-12-03 에 라벨과 맞춰 확인)
    "BH": "Merged_20261105_BH_slices_t0.04mm_px0.2mm",                        # 맞는 HBNU 공정이 없다 (가장 닮은 것과의 겹침 0.56)
    "veltzparts": "veltzparts_merge_slices_t0.04mm_px0.2mm",                  # 맞는 HBNU 공정이 없다 (0.12)
}
SIDE_FROM_PROCESS = {"downskin4": "PR-2-1363"}                                # SE · OM 의 쪽을 진짜 라벨에서 가져올 공정 (그 공정의 "같은 쪽" 층의 평균)

# STL 의 좌표 (mm) → HBNU 사진 틀 (화소). PR-2-1363 의 라벨과 맞춘 값 (CLAUDE.md §2) 을 mm 로 풀어 쓴 것 — 세 데이터셋의 STL 좌표가 같은 판의 좌표라고 본다 (정함.
# 첫 데이터셋에서는 2026-12-03 의 맞춤과 화소까지 같다. 나머지 둘은 견줄 라벨이 없어 확인하지 못했다 — 부품은 틀 안에 다 들어온다).
FRAME_W, FRAME_H = 1726, 1706
KX, KY = 0.6254 / 0.05, 0.6107 / 0.05            # 사진의 가로 ← STL 의 y · 사진의 세로 ← STL 의 x (단면을 시계 90° 돌린 뒤) — 화소 / mm
Y0_MM, X0_MM = 12.5 - 142.8 / KX, 1.9 - 40.3 / KY   # 사진의 (0, 0) 에 오는 STL 의 (y, x)

# ── 고르기 (모두 정함) ─────────────────────────────────────────────────────
MIN_PART_SHARE = 0.010       # 부품이 판 (사진 틀) 의 이 몫에 못 미치는 단면은 뺀다 — "파트 면적이 너무 작은 이미지". HBNU 사람 GT 의 18% 가 이보다 작다 (10 백분위 0.5% · 중앙값 4.3%)
MIN_GAP = 3                  # 한 데이터셋 안에서 고른 층끼리의 최소 간격 (층) — 붙은 층은 고르지 않는다
IOU_STAGES = (0.90, 0.95, 0.98, 0.99)   # 무작위 순서로 훑으며 "이미 고른 단면 (같은 데이터셋) 과의 겹침 IoU 가 이 값 미만" 인 것만 받는다 — 값을 차례로 푼다
#                              이 단계를 다 돌고도 모자라면 남은 자리는 고른 층에서 가장 멀리 떨어진 층부터 채운다 (모양이 같은 구간 — 띄엄띄엄만 지킨다)
SELECT_SEED = 20261214

# ── 레이어마다의 조건 (모두 정함) ──────────────────────────────────────────
SWITCH_DATA = "hbnu"         # 스위치 (넣을 결함의 조합) 를 뽑는 표 — HBNU 사람 GT 의 학습 레이어 (결함 맵 모델이 본 것). Spatter 를 끄고, 남은 결함이 없으면 다시 뽑는다
SOURCE = "hbnu_mc2"          # 사진 모델에 주는 장비
BRIGHT_MC_ID = "2"           # 밝기 입력 (사진 두 장의 화소 중앙값) 을 뽑는 곳 — HBNU 사람 GT 의 이 장비의 레이어 (layer_stats.csv)

# ── 그리기 ────────────────────────────────────────────────────────────────
MAP_RUN, PHOTO_RUN = "finetune_gt_s512", "fill_w256_cond_gtall"
MAP_GUIDANCE = 4.0           # 결함 맵의 guidance (정함 — 뺀 레이어 점검에서 끈 결함이 덜 나오고 양이 고르게 맞는 값)
PHOTO_GUIDANCE = 2.0         # 사진의 guidance (사진 모델의 기본값 — 1 로 내리면 결함이 흐려진다)
BATCH = 8                    # 한 묶음의 레이어 수. 결함 맵의 처음 잡음은 묶음마다 하나의 seed 로 뽑는다 — 이 값을 바꾸면 맵이 달라진다
MAP_SEED_BASE, PHOTO_SEED_BASE = 61000, 71000

# ── 드러난 부품 (규칙 U4 — `gen_label/rules`. 2026-12-15) ───────────────────
# IS · PS 의 범위 안에 든 부품은 분말에 덮이지 않는다 (사용자). 라벨: 그 부품의 Printed 화소 → SE. 사진: 도포 직후 사진의 그 부품 화소를 용융 직후 사진의 것으로 바꾼다
# (덮이지 않은 부품은 용융 직후의 면이 그대로 보인다). 아래 셋은 바꾼 화소와 둘레를 잇는 값이다 (정함 — 2026-12-15 에 여섯 장에서 시험한 값)
EXPOSE_SIGMA = 2.0           # 범위 안의 부품의 테두리 밖을 이만큼 (화소) 흐리게 섞는다
EXPOSE_GAIN = 1.6            # 흐린 값에 곱한다 — 테두리 바로 밖 화소가 용융 직후의 것 절반쯤이 된다
EXPOSE_REACH = 3             # 부품 밖으로 섞는 폭 (화소). 그 너머의 화소는 값이 그대로다

AB = lcfg.CLASS_ABBRS        # ['Pow', 'Prt', 'IS', 'PS', 'RS', 'RH', 'SE', 'SP', 'OM', 'DB'] — pbf-2026.11 의 번호 순
PAL = np.array([lcfg.COLORS["powder"], lcfg.COLORS["part"]] + [lcfg.COLORS[a] for a in AB[2:]], np.uint8)
INDEX_COLUMNS = ["id", "agency", "mc_id", "pp_id", "process_code", "layer", "status", "labeler", "updated_at", "width", "height", "unlabeled_px", "swap_sd", "recoat_axis",
                 "machine", "material", "process_type", "orig_ann",                                   # ← 여기까지는 사람 GT 데이터셋의 index.csv 와 같은 열
                 "slicing_set", "z_mm", "part_share", "switches_on", "side_deg", "bright_in0", "bright_in1", "map_seed", "photo_seed",
                 "exposed_se_px",                                                                     # 규칙 U4 가 Printed → SE 로 바꾼 화소 수 (IS · PS 의 범위 안의 부품. 모델이 그린 SE 가 아니다)
                 "flags"]


def log(msg: str) -> None:
    print(f"[gen-dataset {datetime.now():%H:%M:%S}] {msg}", flush=True)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ── 슬라이싱 단면 ─────────────────────────────────────────────────────────
def read_slicing(short: str) -> tuple[Path, dict, list[dict]]:
    d = SLICING_ROOT / SLICING_SETS[short]
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    with open(d / "index.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return d, man, rows


def place_slice(short: str, layer: int, image: dict | None = None) -> np.ndarray:
    """슬라이싱 단면 → HBNU 사진 틀 (FRAME_H, FRAME_W) 의 부품 배치 (bool). 시계 90° 돌려 리코팅 축을 가로로 맞춘다 (HBNU 사진을 데이터셋으로 옮길 때와 같은 회전)."""
    d = SLICING_ROOT / SLICING_SETS[short]
    if image is None:
        image = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["image"]
    p = float(image["pixel_mm"])
    sl = np.rot90(np.asarray(Image.open(d / "slices" / f"layer_{layer:05d}.png").convert("L")) > 127, -1)      # 줄 = STL 의 x · 칸 = STL 의 y (둘 다 커지는 쪽)
    w, h = int(round(sl.shape[1] * p * KX)), int(round(sl.shape[0] * p * KY))
    small = Image.fromarray(sl.astype(np.uint8) * 255).resize((w, h), Image.BOX if p * KX <= 1.0 else Image.BILINEAR)      # 줄일 때는 넓이 평균, 키울 때는 보간
    y_min = float(image["y_max_mm"]) - int(image["height_px"]) * p
    ox, oy = int(round(KX * (y_min - Y0_MM))), int(round(KY * (float(image["x_min_mm"]) - X0_MM)))
    canvas = Image.new("L", (FRAME_W, FRAME_H), 0)
    canvas.paste(small, (ox, oy))                                              # 단면의 틀이 사진 틀보다 크면 넘는 곳은 잘린다 — 부품이 잘리는지는 아래에서 본다
    part = np.asarray(canvas) >= 128
    solid = int((np.asarray(small) >= 128).sum())
    if solid and int(part.sum()) < 0.995 * solid:
        raise RuntimeError(f"FATAL: {short} 의 {layer} 층의 부품이 사진 틀 밖으로 나간다 (틀 안에 남는 것 {part.sum() / solid:.3f})")
    return part


def to_grid(part: np.ndarray, size: int) -> np.ndarray:
    """부품 배치 → size² 의 bool (칸의 절반 이상이 부품이면 부품) — 결함 맵 모델의 `part_to_grid` 와 같은 계산 (torch 없이 쓰려고 옮겨 적었다. generate 에서 같은지 확인한다)."""
    f = np.asarray(Image.fromarray(part.astype(np.uint8) * 255).resize((size, size), Image.BOX), dtype=np.float32) / 255.0
    return f >= lcfg.PART_FRAC


def _candidate(task):
    short, layer, image = task
    part = place_slice(short, layer, image)
    return short, layer, float(part.mean()), np.packbits(to_grid(part, lcfg.MAP_SIZE))


def iou_matrix(grids: np.ndarray) -> np.ndarray:
    """(N, S, S) bool → (N, N) 겹침 IoU."""
    import torch
    m = torch.from_numpy(grids.reshape(len(grids), -1)).float()
    inter = m @ m.T
    area = m.sum(1)
    return (inter / (area[:, None] + area[None] - inter).clamp(min=1)).numpy()


def pick_layers(cands: list[dict], ious: dict, n_pick: int, rng: np.random.Generator) -> list[dict]:
    """후보 (dict: set · layer · local) 에서 n_pick 장. 무작위 순서로 훑되 (가) 고른 층에서 MIN_GAP 층 안의 것과 (나) 고른 단면과 모양이 겹치는 것 (IoU ≥ 단계의 값) 을 건너뛴다.

    단계를 다 돌아도 모자라면 남은 자리는 "고른 층에서 가장 멀리 떨어진 층" 부터 채운다 — 단면이 층마다 같은 구간에서 오는 것이라 모양은 겹치고, 간격만 지킨다.
    """
    order = [int(i) for i in rng.permutation(len(cands))]
    chosen: dict[int, dict] = {}
    by_set: dict[str, list[int]] = {s: [] for s in SLICING_SETS}

    def gap(c: int) -> float:
        return min((abs(cands[c]["layer"] - cands[o]["layer"]) for o in by_set[cands[c]["set"]]), default=float("inf"))

    def max_iou(c: int) -> float:
        s = cands[c]["set"]
        return max((float(ious[s][cands[c]["local"], cands[o]["local"]]) for o in by_set[s]), default=0.0)

    def take(c: int, stage: str) -> None:
        chosen[c] = {"stage": stage, "iou_at_pick": round(max_iou(c), 4), "gap_at_pick": None if gap(c) == float("inf") else int(gap(c))}
        by_set[cands[c]["set"]].append(c)

    for tau in IOU_STAGES:
        for c in order:
            if len(chosen) >= n_pick:
                break
            if c not in chosen and gap(c) >= MIN_GAP and max_iou(c) < tau:
                take(c, f"iou<{tau:g}")
    while len(chosen) < n_pick:
        best, best_gap = None, -1.0
        for c in order:
            if c in chosen:
                continue
            g = gap(c)
            if g >= MIN_GAP and g > best_gap:
                best, best_gap = c, g
        if best is None:
            raise RuntimeError(f"FATAL: 간격 {MIN_GAP} 층을 지키며 고를 단면이 모자란다 ({len(chosen)} / {n_pick})")
        take(best, "spread")
    out = []
    for c, rec in chosen.items():
        s = cands[c]["set"]
        others = [o for o in by_set[s] if o != c]
        rec = {**cands[c], **rec,
               "nearest_gap": min((abs(cands[c]["layer"] - cands[o]["layer"]) for o in others), default=None),
               "max_iou_other": round(max((float(ious[s][cands[c]["local"], cands[o]["local"]]) for o in others), default=0.0), 4)}
        rec.pop("local")
        out.append(rec)
    return out


def font(size: int, bold: bool = False):
    for p in (f"/usr/share/fonts/opentype/noto/NotoSansCJK-{'Bold' if bold else 'Regular'}.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
        if Path(p).exists():
            return ImageFont.truetype(p, size, index=1)                    # ttc 의 1 번 = KR
    return ImageFont.load_default()


def layout_sheet(layers: list[dict], grids: dict, path: Path, cell: int = 96, ncol: int = 25) -> None:
    """고른 단면의 부품 배치를 한 장에 (id 순). 테두리의 색 = 데이터셋, 밝은 테두리 = 모양이 겹치는 구간에서 채운 것 ("spread")."""
    tint = {"downskin4": (70, 130, 230), "BH": (230, 140, 40), "veltzparts": (60, 180, 110)}
    nrow = (len(layers) + ncol - 1) // ncol
    top = 64
    im = Image.new("RGB", (ncol * (cell + 4) + 4, top + nrow * (cell + 18) + 4), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((6, 4), f"고른 단면 {len(layers)} 장의 부품 배치 (사진 틀 · 리코팅 축이 가로)  —  " + " · ".join(f"{s} {sum(1 for x in layers if x['set'] == s)}" for s in SLICING_SETS),
           fill=(0, 0, 0), font=font(22, True))
    x = 6
    for s, c in tint.items():
        d.rectangle([x, 38, x + 16, 54], fill=c); d.text((x + 22, 34), s, fill=(0, 0, 0), font=font(18)); x += 40 + 11 * len(s)
    d.text((x + 10, 34), "굵은 검은 밑줄 = 모양이 같은 구간에서 채운 것 (spread)", fill=(0, 0, 0), font=font(18))
    f_s = font(12)
    for i, x in enumerate(layers):
        g = grids[(x["set"], x["layer"])]
        th = np.asarray(Image.fromarray(g.astype(np.uint8) * 255).resize((cell, cell), Image.BOX))
        rgb = np.where(th[..., None] > 60, np.array(tint[x["set"]], np.uint8), np.array((245, 245, 245), np.uint8)).astype(np.uint8)
        px, py = 4 + (i % ncol) * (cell + 4), top + (i // ncol) * (cell + 18)
        im.paste(Image.fromarray(rgb), (px, py))
        d.rectangle([px, py, px + cell - 1, py + cell - 1], outline=(150, 150, 150))
        if x["stage"] == "spread":
            d.rectangle([px, py + cell, px + cell - 1, py + cell + 2], fill=(0, 0, 0))
        d.text((px + 1, py + cell + 3), f"{x['id'][-3:]} L{x['layer']}", fill=(60, 60, 60), font=f_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


# ── select ────────────────────────────────────────────────────────────────
def cmd_select(args) -> None:
    import torch  # noqa: F401  (IoU · 스위치의 빈도표)
    from ..gen_label.dscnn_pretrain_gt_finetune.data.gt_pool import GtPool
    from ..gen_label.dscnn_pretrain_gt_finetune.data.maps import MapBatcher
    from ..gen_label.dscnn_pretrain_gt_finetune.sampling.draw import sample_switches, switch_table
    from ..gen_label.rules import apply as rules
    from ..gen_label.rules import defect_rules as rule_table

    root = Path(args.out)
    sel_path = root / "selection.json"
    if sel_path.exists() and not args.overwrite:
        raise SystemExit(f"FATAL: {sel_path} 가 이미 있다 — 다시 고르면 만든 레이어와 맞지 않게 된다. 정말 다시 고르려면 --overwrite (만든 것은 지우고 시작할 것)")
    t0 = time.time()

    # ① 후보 — 부품이 판의 MIN_PART_SHARE 이상인 단면
    tasks, info = [], {}
    for short in SLICING_SETS:
        _, man, rows = read_slicing(short)
        info[short] = {"folder": SLICING_SETS[short], "stl": man["source"]["name"], "layers": len(rows), "pixel_mm": man["image"]["pixel_mm"],
                       "inexact_layers": len(man["layers"].get("inexact", [])), "rows": {int(r["layer"]): r for r in rows}}
        tasks += [(short, int(r["layer"]), man["image"]) for r in rows if int(r["solid_px"]) > 0]
    with Pool(min(24, os.cpu_count() or 4)) as pool:
        res = pool.map(_candidate, tasks, chunksize=16)
    S = lcfg.MAP_SIZE
    cands, grids = [], {}
    for short, layer, share, packed in res:
        if share >= args.min_part_share:
            grids[(short, layer)] = np.unpackbits(packed)[:S * S].reshape(S, S).astype(bool)
            r = info[short]["rows"][layer]
            cands.append({"set": short, "layer": layer, "z_mm": float(r["z_mm"]), "area_mm2": float(r["area_mm2"]), "part_share": round(share, 5), "inexact": int(r["inexact"])})
    ious = {}
    for short in SLICING_SETS:
        mine = [c for c in cands if c["set"] == short]
        for k, c in enumerate(mine):
            c["local"] = k
        ious[short] = iou_matrix(np.stack([grids[(short, c["layer"])] for c in mine]))
        info[short].update(nonempty=sum(1 for t in tasks if t[0] == short), candidates=len(mine))
        info[short].pop("rows")
        log(f"{short:<11} 단면 {info[short]['layers']:>5} 장 → 부품이 판의 {100 * args.min_part_share:g}% 이상 {len(mine):>5} 장")

    # ② 고르기
    picked = pick_layers(cands, ious, args.n, np.random.default_rng([args.seed, 0]))
    picked.sort(key=lambda x: (list(SLICING_SETS).index(x["set"]), x["layer"]))
    stages = [f"iou<{t:g}" for t in IOU_STAGES] + ["spread"]
    by_stage = {st: {s: sum(1 for x in picked if x["stage"] == st and x["set"] == s) for s in SLICING_SETS} for st in stages}
    for st in stages:
        log(f"   단계 {st:<9} " + " · ".join(f"{s} {by_stage[st][s]:>3}" for s in SLICING_SETS) + f"   (합 {sum(by_stage[st].values())})")
    for s in SLICING_SETS:
        mine = [x for x in picked if x["set"] == s]
        log(f"   {s:<11} {len(mine):>3} 장 — 부품의 몫 중앙값 {100 * np.median([x['part_share'] for x in mine]):.2f}% · 이웃한 고른 층과의 간격 중앙값 {np.median([x['nearest_gap'] for x in mine]):.0f} 층 · "
            f"가장 닮은 고른 단면과의 IoU 중앙값 {np.median([x['max_iou_other'] for x in mine]):.3f} (≥ 0.99 인 것 {sum(1 for x in mine if x['max_iou_other'] >= 0.99)} 장)")

    # ③ 레이어마다의 조건 — 스위치 · 쪽 · 밝기 · seed
    K = lcfg.GEN_ABBRS.index(DROP)
    gt = GtPool(holdout=lcfg.DEFAULT_HOLDOUT)
    table = switch_table(MapBatcher(gt.frac, "cpu", seed=0, size=S).iter_classes())
    table = table[np.array([m["data"] == SWITCH_DATA for m in gt.layers])]
    rng_sw = np.random.default_rng([args.seed, 1])
    sw_raw = sample_switches(table, len(picked), rng_sw)
    redrawn = 0
    while True:
        sw = sw_raw.copy()
        sw[:, K] = 0
        bad = sw.sum(1) == 0
        if not bad.any():
            break
        redrawn += int(bad.sum())
        sw_raw[bad] = sample_switches(table, int(bad.sum()), rng_sw)
    log(f"스위치: {SWITCH_DATA} 학습 레이어 {len(table)} 장의 조합에서 — {DROP} 를 끄면 결함이 남지 않아 다시 뽑은 것 {redrawn} 번")

    rng_side = np.random.default_rng([args.seed, 2])
    sides = {}
    for s in SLICING_SETS:
        if s in SIDE_FROM_PROCESS:
            rows = [x for x in rules.side_table() if x["key"].startswith(SIDE_FROM_PROCESS[s] + "/") and x["agree"] > rule_table.SIDE_AGREE_MIN]
            ang = np.radians([x["deg"] for x in rows])
            sides[s] = {"deg": round(float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()))), 1),
                        "from": f"공정 {SIDE_FROM_PROCESS[s]} 의 진짜 라벨 {len(rows)} 층의 평균 (이 단면이 그 공정의 배치다)"}
        else:
            deg = None
            while deg is None:                                              # 사람 GT 의 빈도대로 — "같은 쪽" 이 아닌 레이어가 뽑히면 다시 (쪽 없는 빌드는 만들지 않는다)
                deg = rules.pick_side(rng_side, "hbnu")
            sides[s] = {"deg": round(deg, 1), "from": "HBNU 사람 GT 의 쪽의 표에서 무작위로 하나 (맞는 공정이 없다)"}
        log(f"쪽 (SE · OM): {s:<11} {sides[s]['deg']:+.1f}°  — {sides[s]['from']}")

    hb = lcfg.GT_ROOTS["hbnu"]
    with open(hb / "index.csv", encoding="utf-8-sig", newline="") as f:
        mc = {r["id"]: r["mc_id"] for r in csv.DictReader(f)}
    with open(hb / "layer_stats.csv", encoding="utf-8-sig", newline="") as f:
        bright = [(f"{r['process_code']}/{int(r['layer']):07d}", float(r["median_v0"]), float(r["median_v1"])) for r in csv.DictReader(f) if mc[r["id"]] == BRIGHT_MC_ID]
    rng_br = np.random.default_rng([args.seed, 3])
    bi = rng_br.integers(0, len(bright), size=len(picked))
    log(f"밝기 입력: HBNU 장비 {BRIGHT_MC_ID} 번의 사람 GT {len(bright)} 레이어의 (용융 직후, 도포 직후) 화소 중앙값에서 — "
        f"뽑힌 값의 범위 {min(bright[i][1] for i in bi):.0f} – {max(bright[i][1] for i in bi):.0f}, 중앙값 {np.median([bright[i][1] for i in bi]):.0f}")

    layers = []
    for i, x in enumerate(picked):
        layers.append({"id": f"{i:07d}", **x, "batch": i // BATCH, "switches": [int(v) for v in sw[i]], "switches_on": [a for a, v in zip(lcfg.GEN_ABBRS, sw[i]) if v],
                       "side_deg": sides[x["set"]]["deg"], "bright_in": [bright[bi[i]][1], bright[bi[i]][2]], "bright_from": bright[bi[i]][0],
                       "map_seed": MAP_SEED_BASE + i // BATCH, "photo_seed": PHOTO_SEED_BASE + i})
    sel = {"name": NAME, "created": now_iso(), "n_layers": len(layers),
           "user_conditions": ["규칙은 그대로 적용하되 Spatter 를 제외하고 만든다", "슬라이싱 데이터셋 셋 — 무작위로 뽑되 모양이 겹치지 않게 띄엄띄엄, 파트 면적이 너무 작은 것은 제외", "500 레이어"],
           "settings": {"min_part_share": args.min_part_share, "min_gap_layers": MIN_GAP, "iou_stages": list(IOU_STAGES), "select_seed": args.seed, "batch": BATCH,
                        "frame": [FRAME_W, FRAME_H], "px_per_mm": [KX, KY], "drop": DROP, "switch_data": SWITCH_DATA, "switch_holdout": lcfg.DEFAULT_HOLDOUT,
                        "source": SOURCE, "bright_mc_id": BRIGHT_MC_ID},
           "slicing_sets": info, "picked_by_stage": by_stage, "sides": sides, "switch_table_layers": int(len(table)), "switch_redrawn": redrawn,
           "switch_freq": {a: int(sw[:, k].sum()) for k, a in enumerate(lcfg.GEN_ABBRS)}, "layers": layers}
    root.mkdir(parents=True, exist_ok=True)
    write_json(sel_path, sel)
    fig = Path(args.fig) if args.fig else FIGURE_DIR / root.name
    layout_sheet(layers, grids, fig / "selected_layouts.png")
    log("스위치를 켠 레이어 수: " + " · ".join(f"{a} {n}" for a, n in sel["switch_freq"].items()))
    log(f"→ {sel_path}  ·  {fig / 'selected_layouts.png'}   ({time.time() - t0:.0f}초)")


# ── generate ──────────────────────────────────────────────────────────────
def save_png(arr: np.ndarray, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, path)


def save_label(lab: np.ndarray, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, lab.astype(np.int8))
    os.replace(tmp, path)


def draw_batch_maps(rows: list[dict], images: dict, model, diff, device) -> dict:
    """한 묶음의 결함 맵 단계 — 부품 배치 → 결함 맵 (그릴 때의 규칙 · 그린 뒤의 규칙) → 1036² 의 라벨 + 놓인 IS · PS 의 범위. `generate` 와 `expose` 가 함께 쓴다.

    묶음의 레이어가 다 있어야 한다 (처음 잡음을 묶음마다 하나의 seed 로 뽑는다) — 같은 `selection.json` 이면 같은 결과다.
    돌려주는 `labels` 는 **드러난 부품을 칠하기 전** 의 라벨이다 (IS · PS 의 범위 안의 부품이 Printed — 사진 모델에는 이것을 준다). `extents[r]` = {약어: (S, S) bool}.
    """
    import torch
    from ..gen_label.dscnn_pretrain_gt_finetune.models.diffusion import decode, sample_maps
    from ..gen_label.dscnn_pretrain_gt_finetune.sampling.draw import apply_rules, compose_label, cond_from_part, part_to_grid, rule_masks

    K, SP_ID = lcfg.GEN_ABBRS.index(DROP), lcfg.CLASS_ABBRS.index(DROP)
    S, OUT = lcfg.MAP_SIZE, lcfg.OUT_SIZE
    parts_full = [place_slice(x["set"], x["layer"], images[x["set"]]) for x in rows]
    grid_arr = np.stack([part_to_grid(p, S) for p in parts_full])
    assert all((to_grid(p, S) == g).all() for p, g in zip(parts_full, grid_arr))                      # select 가 본 격자와 같은 계산인지
    parts_out = [part_to_grid(p, OUT) for p in parts_full]
    sw = np.array([x["switches"] for x in rows], np.int64)
    assert int(sw[:, K].sum()) == 0
    gen = torch.Generator(device=device)
    gen.manual_seed(int(rows[0]["map_seed"]))
    cond = torch.cat([cond_from_part(p, device) for p in grid_arr])
    allowed = rule_masks(grid_arr, device)                                # T1 자리 — 그리는 단계마다
    allowed[:, K] = False                                                 # Spatter 는 어느 칸에도 그리지 않는다
    with torch.no_grad():
        raw = decode(sample_maps(model, diff, cond, torch.from_numpy(sw).long().to(device), steps=lcfg.SAMPLE_STEPS, guidance=MAP_GUIDANCE,
                                 generator=gen, amp=True, allowed=allowed)).cpu().numpy()
    extents: list[dict] = [{} for _ in rows]                              # 놓인 IS · PS 의 범위 — 규칙 U4 (드러난 부품) 가 쓴다
    dec = np.stack([apply_rules(d, p, x["side_deg"], w, extents=e) for d, p, x, w, e in zip(raw, grid_arr, rows, sw, extents)])      # T3 · D1 · T2 · U1 · U2 · U3 — 그린 뒤
    labels = np.stack([compose_label(dec[r], parts_out[r]) for r in range(len(rows))]).astype(np.uint8)       # (B, 1036, 1036) pbf-2026.11 의 번호
    if int((dec == K + 1).sum()) or int((labels == SP_ID).sum()):
        raise RuntimeError(f"FATAL: 묶음 {rows[0]['batch']} 의 맵에 {DROP} 가 있다")
    return {"grid": grid_arr, "parts_out": parts_out, "sw": sw, "raw": raw, "dec": dec, "labels": labels, "extents": extents}


def expose_parts(lab: np.ndarray, v0: np.ndarray, v1: np.ndarray, extents: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """규칙 U4 — IS · PS 의 범위 안에 든 부품은 분말에 덮이지 않는다: 도포 직후 사진에서 드러나고, 라벨은 Super Elevation 이다 (사용자, 2026-12-15).

    lab (OUT, OUT) 은 드러난 부품을 칠하기 전의 라벨 · v0 / v1 은 그 라벨로 그린 용융 직후 / 도포 직후 사진 · extents 는 `draw_batch_maps` 가 준 그 레이어의 범위.
    구역 = 범위 안의 부품 화소 (Printed · SE · OM) 전부 — 작은 조각도 빼지 않는다 (모델이 그린 결함의 잔조각이 아니라 단면의 부품이다: 지지대의 점 · 범위의 경계에 걸린 부품의 끝.
    30 화소 미만의 조각을 빼 봤더니 범위 안의 지지대 점들만 분말에 덮인 채로 남았다).
      라벨   구역의 Printed → SE. 구역 안의 SE · OM 은 그대로 둔다 (IS · PS 자체는 전처럼 분말 화소에만 있다)
      사진   도포 직후 사진의 구역 화소 = 용융 직후 사진의 그 화소 (덮이지 않은 부품은 용융 직후의 면이 그대로 보인다). 구역 밖 `EXPOSE_REACH` 화소는 두 사진을 섞어 잇고,
             그 너머의 화소와 용융 직후 사진은 건드리지 않는다
    (고친 라벨, 고친 도포 직후 사진, 기록) 을 돌려준다. 구역이 없으면 받은 것을 그대로 돌려준다.
    """
    from scipy import ndimage as ndi
    from ..gen_label.rules import apply as rules
    from ..gen_label.rules import defect_rules as rule_table

    ext = {a: e for a, e in extents.items() if rule_table.RULES[a].exposes_parts}
    part = np.isin(lab, lcfg.PART_CLASSES)
    zone = rules.exposed_zone(part, ext)
    info = {"rule": "U4", "to": rule_table.EXPOSED_PART_ABBR, "extent_share": {a: round(float(e.mean()), 5) for a, e in ext.items()},
            "part_px": int(part.sum()), "zone_px": int(zone.sum()), "zone_px_in": {a: int((zone & rules.exposed_zone(part, {a: e})).sum()) for a, e in ext.items()},
            "relabelled_px": 0, "photo_px_changed": 0}
    if not zone.any():
        return lab, v1, info
    out = lab.copy()
    ch = zone & (lab == lcfg.PRINTED)
    out[ch] = AB.index(rule_table.EXPOSED_PART_ABBR)
    w = np.clip(ndi.gaussian_filter(zone.astype(np.float32), EXPOSE_SIGMA) * EXPOSE_GAIN, 0.0, 1.0) * ndi.binary_dilation(zone, iterations=EXPOSE_REACH)
    w[zone] = 1.0
    m = w > 0
    v1n = v1.copy()
    v1n[m] = np.clip(np.rint(v1[m].astype(np.float32) * (1.0 - w[m]) + v0[m].astype(np.float32) * w[m]), 0, 255).astype(np.uint8)
    info.update(relabelled_px=int(ch.sum()), photo_px_changed=int((v1n != v1).sum()))
    return out, v1n, info


def layer_numbers(lab: np.ndarray, v0: np.ndarray, v1: np.ndarray) -> dict:
    """레이어의 수치 (meta 에 적는다) — 클래스별 화소 수 · 사진의 분말 / Printed 밝기 · 결함의 밝기 차. 저장하는 라벨과 사진 (드러난 부품을 칠한 뒤) 으로 잰다."""
    from scipy import ndimage as ndi

    ph = (v0, v1)
    px = {AB[c]: int((lab == c).sum()) for c in range(len(AB))}
    pow_m = ndi.binary_erosion(lab == lcfg.POWDER, iterations=5)
    prt_m = ndi.binary_erosion(lab == lcfg.PRINTED, iterations=3)
    med = {f"v{v}": {"powder": float(np.median(ph[v][pow_m])) if pow_m.sum() > 200 else None,
                     "printed": float(np.median(ph[v][prt_m])) if prt_m.sum() > 200 else None} for v in (0, 1)}
    contrast = {}                                                     # 결함 화소의 밝기 중앙값 − 그 결함이 놓이는 바탕 (부품 위의 결함은 부품, 나머지는 분말) 의 밝기 중앙값
    for c in range(2, len(AB)):
        if px[AB[c]] >= 200:
            base = "printed" if c in lcfg.ON_PART_CLASSES else "powder"
            contrast[AB[c]] = {f"v{v}": (round(float(np.median(ph[v][lab == c])) - med[f"v{v}"][base], 1) if med[f"v{v}"][base] is not None else None) for v in (0, 1)}
    return {"label_px": px, "photo_median": med, "contrast": contrast}


def switch_flags(switches_on: list[str], lab_drawn: np.ndarray) -> list[str]:
    """스위치와 라벨이 어긋난 것 — 모델이 그린 라벨 (드러난 부품을 SE 로 칠하기 전) 로 본다: 규칙 U4 가 칠한 SE 는 SE 스위치와 무관하다."""
    on = set(switches_on)
    px = {a: int((lab_drawn == c).sum()) for a, c in zip(lcfg.GEN_ABBRS, lcfg.GEN_CLASSES)}
    return [f"on_but_absent:{a}" for a in switches_on if px[a] == 0] + [f"off_but_present:{a}" for a in lcfg.GEN_ABBRS if a not in on and px[a] > 0]


def cmd_generate(args) -> None:
    import torch
    from ..gen_label.dscnn_pretrain_gt_finetune.models.diffusion import Diffusion as MapDiffusion
    from ..gen_label.dscnn_pretrain_gt_finetune.sampling.draw import load_model
    from ..gen_label.rules import apply as rules
    from ..gen_photo.ornl_hbnu_gt.sampling.fill import load_generator
    from ..gen_photo.ornl_hbnu_gt.synth.layer import draw_layers

    root = Path(args.out)
    sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    if sel["settings"]["batch"] != BATCH:
        raise SystemExit(f"FATAL: selection.json 은 묶음 {sel['settings']['batch']} 장으로 만든 것이다 (지금의 BATCH {BATCH})")
    for sub in ("visible/0", "visible/1", "annotations", "meta"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = (int(v) for v in args.shard.split("/"))
    batches: dict[int, list[dict]] = {}
    for x in sel["layers"]:
        batches.setdefault(x["batch"], []).append(x)
    mine = [b for b in sorted(batches) if b % shard_n == shard_i]
    if args.limit:
        mine = mine[:args.limit]
    todo = [b for b in mine if not all((root / "meta" / f"{x['id']}.json").exists() for x in batches[b])]
    log(f"묶음 {len(batches)} 개 가운데 이 실행의 몫 {len(mine)} 개 (shard {args.shard}) — 남은 것 {len(todo)} 개 ({sum(len(batches[b]) for b in todo)} 레이어)")
    if not todo:
        return

    device = torch.device("cuda")
    model, info = load_model(lcfg.ckpt_dir(MAP_RUN) / "last.pt", device)
    if info["config"].get("holdout", lcfg.DEFAULT_HOLDOUT) != sel["settings"]["switch_holdout"]:
        raise SystemExit("FATAL: 결함 맵 모델의 holdout 이 스위치의 빈도표를 센 것과 다르다")
    diff = MapDiffusion(lcfg.T_STEPS, device)
    pmodel, pdiff, ck = load_generator(pcfg.ckpt_dir(PHOTO_RUN) / "last.pt", device)
    src_id = list(ck["config"]["sources"]).index(SOURCE)
    images = {s: json.loads((SLICING_ROOT / SLICING_SETS[s] / "manifest.json").read_text(encoding="utf-8"))["image"] for s in SLICING_SETS}
    log(f"결함 맵 모델 {MAP_RUN} (step {info['step']}) · 사진 모델 {PHOTO_RUN} (step {int(ck.get('step', 0))}) · 장비 {SOURCE} = {src_id}")

    t_run, n_done = time.time(), 0
    for b in todo:
        rows = batches[b]
        t0 = time.time()
        mp = draw_batch_maps(rows, images, model, diff, device)
        labels, raw, dec, grid_arr, parts_out = mp["labels"], mp["raw"], mp["dec"], mp["grid"], mp["parts_out"]
        t_map = time.time() - t0
        bri = np.array([x["bright_in"] for x in rows], np.float32) / 255.0
        photos = draw_layers(pmodel, pdiff, None, None, labels, seeds=[int(x["photo_seed"]) for x in rows], guidance=PHOTO_GUIDANCE,
                             frame=False, source=np.full(len(rows), src_id, np.int64), bright=bri)                # (B, 2, 1036, 1036) uint8 — 드러난 부품을 칠하기 전의 라벨로 그린다
        t_all = time.time() - t0
        for r, x in enumerate(rows):
            sid = x["id"]
            lab, v1, exposed = expose_parts(labels[r], photos[r, 0], photos[r, 1], mp["extents"][r])      # U4 — IS · PS 의 범위 안의 부품: 라벨 SE · 도포 직후 사진에서 드러나게
            save_png(photos[r, 0], root / "visible" / "0" / f"{sid}.png")
            save_png(v1, root / "visible" / "1" / f"{sid}.png")
            save_label(lab, root / "annotations" / f"{sid}.npy")
            meta = {"id": sid, "set": x["set"], "layer": x["layer"], "batch": b, "switches_on": x["switches_on"], "side_deg": x["side_deg"], "bright_in": x["bright_in"],
                    "map_seed": x["map_seed"], "photo_seed": x["photo_seed"], "part_share_1036": round(float(parts_out[r].mean()), 5),
                    "cells_512_raw": {a: int((raw[r] == k + 1).sum()) for k, a in enumerate(lcfg.GEN_ABBRS)},
                    "cells_512": {a: int((dec[r] == k + 1).sum()) for k, a in enumerate(lcfg.GEN_ABBRS)},
                    "rule_check_512": rules.check(dec[r], grid_arr[r], lcfg.GEN_ABBRS), **layer_numbers(lab, photos[r, 0], v1), "exposed": exposed,
                    "flags": switch_flags(x["switches_on"], labels[r]), "made": now_iso()}
            write_json(root / "meta" / f"{sid}.json", meta)                   # 맨 나중에 쓴다 — 이 파일이 있으면 그 레이어는 끝난 것
        n_done += len(rows)
        left = sum(len(batches[x]) for x in todo) - n_done
        per = (time.time() - t_run) / n_done
        log(f"묶음 {b:>3} ({rows[0]['id']} – {rows[-1]['id']}, {rows[0]['set']})  맵 {t_map:.0f}초 · 사진까지 {t_all:.0f}초  |  레이어당 {per:.1f}초 · 남은 {left} 장 ≈ {left * per / 60:.0f}분  "
            f"| GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    log(f"끝 — {n_done} 레이어 {time.time() - t_run:.0f}초")


# ── expose ────────────────────────────────────────────────────────────────
def cmd_expose(args) -> None:
    """규칙 U4 (드러난 부품) 를 넣기 전에 만든 레이어에 U4 를 건다 — meta 에 "exposed" 가 없는 레이어가 대상이다 (지금의 `generate` 가 만든 레이어에는 할 일이 없다).

    결함 맵 단계만 같은 seed 로 다시 돌려 IS · PS 의 범위를 얻는다 (사진은 다시 그리지 않는다 — 사진 모델을 읽지 않는다). 다시 만든 라벨이 저장한 라벨과 다르면 멈춘다
    (그 데이터셋은 지금의 코드 · 모델로 만든 것이 아니다). 고치는 것은 범위 안에 부품이 있는 레이어의 `annotations/{id}.npy` 와 `visible/1/{id}.png` 뿐이고 (`visible/0` 은 그대로),
    고치기 전의 두 파일과 meta 는 `--backup` 폴더에 남긴다. 끊기면 같은 명령을 다시 준다 (끝난 레이어는 건너뛰고, 고치다 끊긴 레이어는 남겨 둔 사본에서 다시 시작한다).
    끝나면 `finalize` 를 다시 돌린다 (index.csv · manifest.json · layer_stats.csv · 그림).
    """
    import torch
    from ..gen_label.dscnn_pretrain_gt_finetune.models.diffusion import Diffusion as MapDiffusion
    from ..gen_label.dscnn_pretrain_gt_finetune.sampling.draw import load_model

    root = Path(args.out)
    backup = Path(args.backup) if args.backup else lcfg.CACHE_DIR / "gen_dataset" / f"{root.name}__before_expose"
    sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    if sel["settings"]["batch"] != BATCH:
        raise SystemExit(f"FATAL: selection.json 은 묶음 {sel['settings']['batch']} 장으로 만든 것이다 (지금의 BATCH {BATCH})")
    files = {"v0": ("visible/0", ".png"), "v1": ("visible/1", ".png"), "ann": ("annotations", ".npy"), "meta": ("meta", ".json")}
    batches: dict[int, list[dict]] = {}
    pending, not_made = set(), 0
    for x in sel["layers"]:
        batches.setdefault(x["batch"], []).append(x)
        p = root / "meta" / f"{x['id']}.json"
        if not p.exists():
            not_made += 1
        elif "exposed" not in json.loads(p.read_text(encoding="utf-8")):
            pending.add(x["id"])
    todo = [b for b in sorted(batches) if any(x["id"] in pending for x in batches[b])]
    if args.limit:
        todo = todo[:args.limit]
    log(f"레이어 {len(sel['layers'])} 장 — 규칙 U4 를 아직 걸지 않은 것 {len(pending)} 장 (묶음 {len(todo)} 개를 돈다)" + (f" · 아직 만들지 않은 것 {not_made} 장" if not_made else ""))
    if not todo:
        return

    device = torch.device("cuda")
    model, info = load_model(lcfg.ckpt_dir(MAP_RUN) / "last.pt", device)
    diff = MapDiffusion(lcfg.T_STEPS, device)
    images = {s: json.loads((SLICING_ROOT / SLICING_SETS[s] / "manifest.json").read_text(encoding="utf-8"))["image"] for s in SLICING_SETS}
    log(f"결함 맵 모델 {MAP_RUN} (step {info['step']}) — 맵 단계만 다시 돈다 (사진은 다시 그리지 않는다) · 고치기 전의 파일은 {backup}")
    t_run = time.time()
    n_done = n_fixed = n_px = n_num_diff = 0
    for b in todo:
        rows = batches[b]
        mp = draw_batch_maps(rows, images, model, diff, device)
        fixed = []
        for r, x in enumerate(rows):
            sid = x["id"]
            if sid not in pending:
                continue
            cur = {k: root / sub / f"{sid}{ext}" for k, (sub, ext) in files.items()}
            bak = {k: backup / sub / f"{sid}{ext}" for k, (sub, ext) in files.items()}
            src = bak if bak["meta"].exists() else cur                        # 고치다 끊긴 레이어 — 고치기 전의 라벨 · 사진은 남겨 둔 사본에 있다 (사본의 meta 를 맨 나중에 쓴다)
            stored = np.load(src["ann"])
            if stored.shape != mp["labels"][r].shape or not (stored == mp["labels"][r]).all():
                raise SystemExit(f"FATAL: {sid} — 다시 만든 라벨이 저장한 라벨과 다르다 (이 데이터셋은 지금의 코드 · 모델 · selection.json 으로 만든 것이 아니다). 아무것도 고치지 않았다")
            v0, v1 = np.asarray(Image.open(cur["v0"])), np.asarray(Image.open(src["v1"]))
            lab, v1n, exposed = expose_parts(mp["labels"][r], v0, v1, mp["extents"][r])
            meta = json.loads(cur["meta"].read_text(encoding="utf-8"))
            num = layer_numbers(lab, v0, v1n)
            if exposed["zone_px"]:
                if not bak["meta"].exists():
                    for k in ("v1", "ann", "meta"):                           # meta 가 맨 나중 — 이 파일이 있으면 사본이 다 있는 것
                        bak[k].parent.mkdir(parents=True, exist_ok=True)
                        tmp = bak[k].with_name(bak[k].name + ".tmp")
                        shutil.copyfile(cur[k], tmp)
                        os.replace(tmp, bak[k])
                save_png(v1n, cur["v1"])
                save_label(lab, cur["ann"])
                fixed.append(sid)
                n_px += exposed["relabelled_px"]
            elif any(num[k] != meta[k] for k in num):                         # 고치지 않은 레이어의 수치는 만들 때 적은 것과 같아야 한다
                n_num_diff += 1
            meta.update(num)
            meta["exposed"] = exposed
            meta["exposed_at"] = now_iso()
            write_json(cur["meta"], meta)                                     # 맨 나중에 쓴다 — "exposed" 가 있으면 그 레이어는 끝난 것
            n_done += 1
        n_fixed += len(fixed)
        log(f"묶음 {b:>3} ({rows[0]['id']} – {rows[-1]['id']}, {rows[0]['set']})  고친 레이어 {len(fixed)} 장{(' — ' + ' '.join(fixed)) if fixed else ''}  |  {time.time() - t_run:.0f}초")
    log(f"끝 — {n_done} 레이어를 봤고 {n_fixed} 장을 고쳤다 (Printed → SE {n_px:,} 화소) · {time.time() - t_run:.0f}초" + (f"  !! 고치지 않았는데 수치가 달라진 레이어 {n_num_diff} 장" if n_num_diff else ""))
    log("이어서 finalize 를 돌린다 (index.csv · manifest.json · layer_stats.csv · 그림)")


# ── finalize ──────────────────────────────────────────────────────────────
NAMES = ["Powder", "Printed", "IS Incomplete Spreading", "PS Powder Slumping", "RS Recoater Streaking", "RH Recoater Hopping",
         "SE Super Elevation", "SP Spatter", "OM Over Melting", "DB Debris"]


def sample_sheet(root: Path, rows: list[dict], path: Path, cell: int = 420) -> None:
    """레이어마다 [결함 맵 · 용융 직후 사진 · 도포 직후 사진] — 한 줄에 두 레이어. 사진은 표시만 밝게 한다 (저장한 사진은 그대로다)."""
    per_row, gap, top, cap = 2, 8, 96, 30
    f_t, f_c, f_l = font(26, True), font(17), font(18)
    W = 12 + per_row * (3 * cell + 2 * gap + 22)
    H = top + ((len(rows) + per_row - 1) // per_row) * (cell + cap + 8) + 8
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((12, 8), f"{root.name} — 표본 {len(rows)} 장  [결함 맵 · visible/0 용융 직후 · visible/1 도포 직후]  (사진은 표시만 밝게)", fill=(0, 0, 0), font=f_t)
    x = 12
    for c in range(len(NAMES)):
        if AB[c] == DROP:
            continue
        d.rectangle([x, 56, x + 18, 74], fill=tuple(int(v) for v in PAL[c]), outline=(90, 90, 90))
        d.text((x + 24, 52), NAMES[c], fill=(0, 0, 0), font=f_l)
        x += 34 + int(d.textlength(NAMES[c], font=f_l))
    for i, r in enumerate(rows):
        lab = np.load(root / "annotations" / f"{r['id']}.npy")
        ph = [np.asarray(Image.open(root / "visible" / str(v) / f"{r['id']}.png")) for v in (0, 1)]
        gain = float(min(4.0, 235.0 / max(np.percentile(np.concatenate([p.ravel()[::5] for p in ph]), 99.7), 1.0)))
        px, py = 12 + (i % per_row) * (3 * cell + 2 * gap + 22), top + (i // per_row) * (cell + cap + 8)
        d.text((px, py), f"{r['id']}  {r['process_code']} L{r['layer']}  ·  켠 결함 {r['switches_on']}  ·  밝기 입력 {float(r['bright_in0']):.0f} / {float(r['bright_in1']):.0f}" + (f"  ·  {r['flags']}" if r["flags"] else ""),
               fill=(0, 0, 0), font=f_c)
        tiles = [Image.fromarray(PAL[lab]).resize((cell, cell), Image.NEAREST)] + \
                [Image.fromarray(np.clip(p.astype(np.float32) * gain, 0, 255).astype(np.uint8)).resize((cell, cell), Image.BILINEAR).convert("RGB") for p in ph]
        for k, t in enumerate(tiles):
            im.paste(t, (px + k * (cell + gap), py + cap))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def cmd_finalize(args) -> None:
    from ..gen_label.rules import defect_rules as rule_table

    root = Path(args.out)
    sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    fig = Path(args.fig) if args.fig else FIGURE_DIR / root.name
    metas, missing = {}, []
    for x in sel["layers"]:
        p = root / "meta" / f"{x['id']}.json"
        if p.exists() and all((root / sub / f"{x['id']}{ext}").exists() for sub, ext in (("visible/0", ".png"), ("visible/1", ".png"), ("annotations", ".npy"))):
            metas[x["id"]] = json.loads(p.read_text(encoding="utf-8"))
        else:
            missing.append(x["id"])
    if missing and not args.partial:
        raise SystemExit(f"FATAL: 아직 만들지 않은 레이어 {len(missing)} 장 (예: {missing[:5]}) — generate 를 마저 돌린다 (지금까지의 것만 묶으려면 --partial)")
    layers = [x for x in sel["layers"] if x["id"] in metas]
    old = [i for i, m in metas.items() if "exposed" not in m]
    if old:
        raise SystemExit(f"FATAL: 규칙 U4 (IS · PS 의 범위 안의 부품 → SE · 도포 직후 사진에서 드러나게) 를 걸지 않은 레이어 {len(old)} 장 (예: {old[:5]}) — expose 를 먼저 돌린다")
    S = lcfg.OUT_SIZE
    rows = []
    for x in layers:
        m = metas[x["id"]]
        rows.append({"id": x["id"], "agency": "generated", "mc_id": BRIGHT_MC_ID, "pp_id": "", "process_code": f"{GROUP_PREFIX}{x['set']}", "layer": x["layer"], "status": "generated",
                     "labeler": "gen_dataset/make_slicing_dataset", "updated_at": m["made"], "width": S, "height": S, "unlabeled_px": 0, "swap_sd": 0, "recoat_axis": "horizontal",
                     "machine": SOURCE, "material": "", "process_type": "", "orig_ann": f"{SLICING_SETS[x['set']]}/slices/layer_{x['layer']:05d}.png",
                     "slicing_set": x["set"], "z_mm": x["z_mm"], "part_share": x["part_share"], "switches_on": " ".join(x["switches_on"]), "side_deg": x["side_deg"],
                     "bright_in0": x["bright_in"][0], "bright_in1": x["bright_in"][1], "map_seed": x["map_seed"], "photo_seed": x["photo_seed"],
                     "exposed_se_px": m["exposed"]["relabelled_px"], "flags": " ".join(m["flags"])})
    tmp = root / "index.csv.tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, root / "index.csv")
    shutil.copyfile(lcfg.GT_ROOTS["hbnu"] / "classes.json", root / "classes.json")
    with open(root / "layer_stats.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "process_code", "layer", "median_v0", "median_v1", "powder_v0", "powder_v1", "printed_v0", "printed_v1"] + AB + ["exposed_se_px", "flags"])
        for r in rows:
            m = metas[r["id"]]
            v0 = np.asarray(Image.open(root / "visible" / "0" / f"{r['id']}.png"))[::4, ::4]
            v1 = np.asarray(Image.open(root / "visible" / "1" / f"{r['id']}.png"))[::4, ::4]
            w.writerow([r["id"], r["process_code"], r["layer"], float(np.median(v0)), float(np.median(v1)), m["photo_median"]["v0"]["powder"], m["photo_median"]["v1"]["powder"],
                        m["photo_median"]["v0"]["printed"], m["photo_median"]["v1"]["printed"]] + [m["label_px"][a] for a in AB] + [r["exposed_se_px"], r["flags"]])

    # 수치 — 클래스별 양 · 켠 결함이 실제로 나왔는가 · 사진에서의 밝기 차
    total = len(layers) * S * S
    class_px = {a: int(sum(metas[x["id"]]["label_px"][a] for x in layers)) for a in AB}
    layers_with = {a: int(sum(1 for x in layers if metas[x["id"]]["label_px"][a] > 0)) for a in AB}
    switched = {a: int(sum(1 for x in layers if a in x["switches_on"])) for a in lcfg.GEN_ABBRS}
    absent = {a: int(sum(1 for x in layers if f"on_but_absent:{a}" in metas[x["id"]]["flags"])) for a in lcfg.GEN_ABBRS}
    leaked = {a: int(sum(1 for x in layers if f"off_but_present:{a}" in metas[x["id"]]["flags"])) for a in lcfg.GEN_ABBRS}
    share_when = {a: [metas[x["id"]]["label_px"][a] / (S * S) for x in layers if metas[x["id"]]["label_px"][a] > 0] for a in lcfg.GEN_ABBRS}
    contrast = {}
    for a in lcfg.GEN_ABBRS:
        for v in ("v0", "v1"):
            vals = [metas[x["id"]]["contrast"][a][v] for x in layers if a in metas[x["id"]]["contrast"] and metas[x["id"]]["contrast"][a][v] is not None]
            contrast.setdefault(a, {})[v] = {"n": len(vals), "median": round(float(np.median(vals)), 1) if vals else None,
                                              "p10": round(float(np.percentile(vals, 10)), 1) if vals else None, "p90": round(float(np.percentile(vals, 90)), 1) if vals else None}
    ex = [metas[x["id"]]["exposed"] for x in layers]
    hit = [e for e in ex if e["zone_px"] > 0]
    ex_from = [a for a, r in rule_table.RULES.items() if r.exposes_parts]
    ex_to = rule_table.EXPOSED_PART_ABBR
    exposed = {"what": f"규칙 U4 — {' · '.join(ex_from)} 의 범위 안에 든 부품: 라벨은 Printed → {ex_to}, 도포 직후 사진의 그 화소는 용융 직후 사진의 것 (zone_px = 범위 안의 부품 화소 · relabelled_px = 그 가운데 Printed 였던 것)",
               "layers": len(hit), "layers_in": {a: int(sum(1 for e in hit if e["zone_px_in"].get(a, 0) > 0)) for a in ex_from},
               "zone_px": int(sum(e["zone_px"] for e in hit)), "relabelled_px": int(sum(e["relabelled_px"] for e in hit)),
               "share_of_part_px_in_those_layers": round(sum(e["zone_px"] for e in hit) / max(sum(e["part_px"] for e in hit), 1), 4),
               f"share_of_all_{ex_to}_px": round(sum(e["relabelled_px"] for e in hit) / max(class_px[ex_to], 1), 4),
               f"layers_with_drawn_{ex_to}": int(sum(1 for x in layers if metas[x["id"]]["label_px"][ex_to] - metas[x["id"]]["exposed"]["relabelled_px"] > 0))}
    pm = {k: [metas[x["id"]]["photo_median"][v][k2] for x in layers if metas[x["id"]]["photo_median"][v][k2] is not None]
          for k, v, k2 in (("powder_v0", "v0", "powder"), ("powder_v1", "v1", "powder"), ("printed_v0", "v0", "printed"), ("printed_v1", "v1", "printed"))}
    stats = {"layers": len(layers), "by_set": {s: sum(1 for x in layers if x["set"] == s) for s in SLICING_SETS},
             "class_px": class_px, "class_share": {a: round(class_px[a] / total, 5) for a in AB}, "layers_with": layers_with,
             "switched_on": switched, "on_but_absent": absent, "off_but_present": leaked, "exposed_parts": exposed,
             "share_when_present_median": {a: (round(float(np.median(v)), 5) if v else None) for a, v in share_when.items()},
             "photo_median": {k: {"median": round(float(np.median(v)), 1), "p10": round(float(np.percentile(v, 10)), 1), "p90": round(float(np.percentile(v, 90)), 1)} for k, v in pm.items()},
             "contrast_vs_base": {"what": "결함 화소의 밝기 중앙값 − 바탕 (SE · OM 은 부품, 나머지는 분말) 의 밝기 중앙값 — 레이어마다 재고 그 중앙값 · 10 · 90 백분위 (결함이 200 px 이상인 레이어만)", **contrast}}
    if class_px[DROP] != 0:
        raise RuntimeError(f"FATAL: 라벨에 {DROP} 가 {class_px[DROP]} px 있다")
    gen = {"name": root.name, "created": now_iso(), "kind": "generated-layers (slicing → defect map → two photos, no real pixels)", "n_layers": len(layers), "complete": not missing,
           "gt_holdout": "gt_all",                                            # 사진 모델의 holdout 종류 — 사람 GT 를 하나도 빼지 않았다 (v9 의 `GEN_HOLDOUT_SEES_ALL_HBNU` 가 보는 값)
           "purpose": "분할 모델의 학습용 생성 데이터 (2026-12-14 사용자 요청)",
           "valid_folds": [], "valid_folds_why": "사진 모델 fill_w256_cond_gtall 이 사람 GT 324 레이어를 전부 학습했다 (gt_all) — 이 데이터를 넣고 학습한 모델을 사람 GT 의 검증 fold 로 재면 그 fold 의 사진이 새어 들어간 것이다. "
                                                "결함 맵 모델은 v9 의 fold 0 의 검증 65 장만 보지 않았다",
           "format": {"visible": "visible/{0,1}/{id}.png — 1036², 8-bit 회색조 (0 = 용융 직후 · 1 = 도포 직후)", "annotations": "annotations/{id}.npy — (1036, 1036) int8, pbf-2026.11 의 번호 0 – 9 (미레이블 없음)",
                      "recoat_axis": "horizontal"},
           "dropped_class": {"abbr": DROP, "how": "스위치를 끄고 + 그리는 단계마다 그 채널을 모든 칸에서 끈다 (다시 학습하지 않았다)"},
           "map_model": {"experiment": "gen_label/dscnn_pretrain_gt_finetune", "run": MAP_RUN, "weights": "ema", "guidance": MAP_GUIDANCE, "ddim_steps": lcfg.SAMPLE_STEPS,
                         "rules": "gen_label/rules — T1 자리 (그릴 때) · T3 SP ↔ OM (켠 결함으로만) · D1 SE / OM 의 같은 쪽 · T2 RS 줄 · U1 · U2 · U3 IS / PS 의 영역 · 규모 · 모양 (그린 뒤) · "
                                  "U4 IS / PS 의 범위 안의 부품 → SE (사진을 그린 뒤 — exposed_parts)"},
           "photo_model": {"experiment": "gen_photo/ornl_hbnu_gt", "run": PHOTO_RUN, "weights": "ema", "guidance": PHOTO_GUIDANCE, "frame": False, "source": SOURCE,
                           "label_given": "규칙 U4 를 걸기 전의 라벨 (IS · PS 의 범위 안의 부품이 Printed)"},
           "exposed_parts": {"rule": "gen_label/rules 의 U4 — IS · PS 의 범위 안에 든 부품은 분말에 덮이지 않는다: 도포 직후 사진에서 드러나고 라벨은 Super Elevation 이다 (사용자, 2026-12-15)",
                             "extent": "규칙 U3 이 영역을 놓을 때의 순서 값이 '칠해진 칸의 가장 큰 값' 이하인 칸 (512²) — 부품 · 다른 결함 · 버린 조각까지 든 한 덩어리. IS · PS 자체는 분말 화소에만 있다",
                             "label": f"범위 안의 부품 화소 가운데 Printed → {ex_to} (SE · OM 은 그대로. 작은 조각 — 지지대의 점 등 — 도 빼지 않는다)",
                             "photo": "visible/1 (도포 직후) 의 그 부품 화소 = visible/0 (용융 직후) 의 그 화소 — 모델이 그린 것이 아니라 옮긴 화소다. "
                                      f"부품 밖 {EXPOSE_REACH} 화소는 두 사진을 섞어 잇는다 (sigma {EXPOSE_SIGMA:g} · gain {EXPOSE_GAIN:g}). visible/0 과 그 밖의 화소는 사진 모델이 그린 그대로다",
                             "index_column": "exposed_se_px (레이어마다 Printed → SE 로 바꾼 화소 수 — 모델이 그린 SE 는 SE 의 화소 수에서 이것을 뺀 것)",
                             "flags": "스위치와 라벨의 어긋남 (on_but_absent · off_but_present) 은 U4 를 걸기 전의 라벨로 본다 — U4 가 칠한 SE 는 SE 스위치와 무관하다"},
           "selection": {k: sel[k] for k in ("settings", "slicing_sets", "picked_by_stage", "sides", "switch_freq")}, "stats": stats}
    write_json(root / "manifest.json", gen)

    # 그림 — 실험 폴더의 figures/ 에 (데이터 폴더에는 데이터만 둔다)
    fig.mkdir(parents=True, exist_ok=True)
    pick = [rows[i] for i in np.linspace(0, len(rows) - 1, min(args.samples, len(rows))).round().astype(int)]
    sample_sheet(root, pick, fig / "samples.png")
    write_json(fig / "stats.json", stats)
    log(f"레이어 {len(layers)} 장 ({' · '.join(f'{s} {n}' for s, n in stats['by_set'].items())})" + (f" — 아직 없는 것 {len(missing)} 장" if missing else ""))
    log("클래스별 화소의 몫: " + " · ".join(f"{a} {100 * stats['class_share'][a]:.2f}%" for a in AB))
    log(f"드러난 부품 (U4): {exposed['layers']} 레이어 ({' · '.join(f'{a} 의 범위 {n}' for a, n in exposed['layers_in'].items())}) — Printed → {ex_to} {exposed['relabelled_px']:,} 화소 "
        f"(그 레이어의 부품 화소의 {100 * exposed['share_of_part_px_in_those_layers']:.0f}% · {ex_to} 화소 전체의 {100 * exposed[f'share_of_all_{ex_to}_px']:.0f}%)")
    log("켠 레이어 / 실제로 나온 레이어 / 켰는데 없는 것 / 껐는데 있는 것 (나온 레이어의 SE 는 U4 가 칠한 것도 센다): " + " · ".join(f"{a} {switched[a]}/{layers_with[a]}/{absent[a]}/{leaked[a]}" for a in lcfg.GEN_ABBRS))
    log("사진에서의 밝기 차 (결함 − 바탕, 용융 직후 / 도포 직후): " + " · ".join(f"{a} {contrast[a]['v0']['median']}/{contrast[a]['v1']['median']}" for a in lcfg.GEN_ABBRS if contrast[a]["v0"]["n"]))
    log(f"→ {root / 'index.csv'} · manifest.json · layer_stats.csv  |  {fig / 'samples.png'} · stats.json")


def main() -> None:
    ap = argparse.ArgumentParser(description="학습용 생성 데이터셋 (HBNU 슬라이싱 단면 → 결함 맵 → 사진 두 장, Spatter 제외. IS · PS 의 범위 안의 부품은 SE — 도포 직후 사진에서 드러난다)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "generate", "expose", "finalize"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=str(DATA_ROOT / NAME), help="데이터셋 폴더")
        p.add_argument("--fig", default="", help="그림 폴더 (기본: 이 폴더의 figures/<데이터셋 이름>)")
        if name == "select":
            p.add_argument("--n", type=int, default=N_LAYERS)
            p.add_argument("--min-part-share", type=float, default=MIN_PART_SHARE)
            p.add_argument("--seed", type=int, default=SELECT_SEED)
            p.add_argument("--overwrite", action="store_true")
        if name == "generate":
            p.add_argument("--shard", default="0/1", help="i/n — 묶음 번호를 n 으로 나눈 나머지가 i 인 것만 그린다 (GPU 여러 대에 나눌 때)")
            p.add_argument("--limit", type=int, default=0, help="이 실행의 몫 가운데 앞의 묶음 몇 개만 (스모크)")
        if name == "expose":
            p.add_argument("--backup", default="", help="고치기 전의 라벨 · 도포 직후 사진 · meta 를 남길 폴더 (기본: cache/gen_dataset/<데이터셋 이름>__before_expose)")
            p.add_argument("--limit", type=int, default=0, help="할 일이 남은 묶음 가운데 앞의 몇 개만 (스모크)")
        if name == "finalize":
            p.add_argument("--partial", action="store_true", help="아직 다 만들지 않았어도 있는 것만 묶는다")
            p.add_argument("--samples", type=int, default=24)
    args = ap.parse_args()
    {"select": cmd_select, "generate": cmd_generate, "expose": cmd_expose, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
