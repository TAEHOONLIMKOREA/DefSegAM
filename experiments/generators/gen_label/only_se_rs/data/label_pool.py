"""라벨 풀 — 학습 자료의 라벨 맵을 512² 로 줄여 모아 둔 것 (PLAN_LABELMAP §2).

출처가 셋이다 (config_labelmap.DATA_NAMES):
    legacy · hbnu   사람 GT — `Data/ORNL/DSCNN_Dataset_pbf-2026.11/` 와 `Data/HBNU/HBNU_Dataset_pbf-2026.11/` 의 `annotations/{id}.npy` · `index.csv` · `classes.json`
    dscnn           ORNL 빌드의 DSCNN 예측 가운데 SE 가 나온 층 (2026-12-02 사용자 결정) — `splits/dscnn_se_v1.json` 의 층을 HDF5 에서 읽는다 (`data/dscnn_se.py`).
                    사람이 칠한 것이 아니라 모델의 출력이다. 부품 자리는 라벨이 아니라 CAD 에서 온다
사진은 읽지 않는다.

레이어마다 원본 해상도에서 네 장의 그림을 만들고, 칸마다 "덮은 넓이의 비율" 로 512² 에 줄여 둔다 (uint8, 0 – 255):
    RS        Recoater Streaking 화소
    SE        Super-Elevation 화소
    부품 자리   사람 GT: (Printed ∪ SE ∪ OM) + 분말이 없는 구멍 + 부품을 가로지르는 RS 화소 (CAD 가 없다).  DSCNN 층: CAD (`slices/part_ids > 0`)
    라벨 있음   미레이블 (−1) 이 아닌 화소
비율로 두는 까닭: 학습 때의 증강 (이동 · 크기) 을 이 그림에 건 뒤에 문턱을 넘는 칸만 그 클래스로 친다 — 가는 줄이 줄이는 과정에서 끊기지 않는다.

풀에는 세 출처의 레이어가 전부 들어 있다 (라벨이 절반도 안 되는 레이어, 줄이고 나니 SE 가 스위치를 켤 만큼 남지 않은 DSCNN 층만 뺀다).
학습에서 뺄 레이어와 쓸 출처는 읽을 때 가른다 (`LabelPool(holdout=…, sources=…)`). 학습은 풀 전체에서 무작위로 뽑는다 — 출처를 섞는다.

만들기 (CPU, 1 – 2분):
    python -m DefSeg_AM.experiments.generators.gen_label.only_se_rs.data.label_pool [--overwrite] [--workers 16]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .. import config_labelmap as cfg
from . import dscnn_se

_CC8 = np.ones((3, 3), dtype=bool)


def check_schema(root: Path) -> None:
    path = root / "classes.json"
    if not path.is_file():
        raise FileNotFoundError(f"FATAL: {path} 없음 — 변환한 레이블 데이터셋이 아니다")
    meta = json.loads(path.read_text(encoding="utf-8"))
    keys = [c["key"] for c in meta.get("classes", [])]
    ids = [c["id"] for c in meta.get("classes", [])]
    if meta.get("schema") != cfg.SCHEMA_VERSION or keys != cfg.CLASS_KEYS or ids != list(range(cfg.N_CLASSES)):
        raise RuntimeError(f"FATAL: {path} 의 클래스가 config_labelmap ({cfg.SCHEMA_VERSION}) 와 다르다: {meta.get('schema')} {keys}")
    if meta.get("unlabeled") != cfg.IGNORE_INDEX:
        raise RuntimeError(f"FATAL: {path} 의 미레이블 값이 {cfg.IGNORE_INDEX} 이 아니다")


def read_index(name: str) -> list[dict]:
    root = cfg.GT_ROOTS[name]
    check_schema(root)
    with open(root / "index.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != cfg.GT_EXPECTED[name]:
        raise RuntimeError(f"FATAL: {root / 'index.csv'} 의 레이어가 {len(rows)} 장이다 (기대 {cfg.GT_EXPECTED[name]}) — config_labelmap.GT_EXPECTED 를 확인할 것")
    return rows


def layer_key(row: dict) -> str:
    return f"{row['process_code']}/{int(row['layer']):07d}"


def part_region(lab: np.ndarray) -> np.ndarray:
    """라벨 맵 → 부품 자리 (원본 해상도, bool). 규칙은 config_labelmap 의 "부품 배치를 라벨에서 얻는 규칙"."""
    part = np.isin(lab, cfg.PART_CLASSES)
    # 분말이 거의 없는 구멍만 메운다
    hole = ndi.binary_fill_holes(part) & ~part
    if hole.any():
        lh, nh = ndi.label(hole, structure=_CC8)
        size = np.bincount(lh.ravel(), minlength=nh + 1)
        powder = np.bincount(lh.ravel(), weights=(lab == cfg.POWDER).ravel().astype(np.float64), minlength=nh + 1)
        fill = powder / np.maximum(size, 1) < cfg.HOLE_POWDER_MAX
        fill[0] = False
        part = part | fill[lh]
    # 부품을 가로지르는 RS 줄 — 같은 열의 위 · 아래 가까이에 부품이 있는 RS 화소
    rs = lab == cfg.RS
    if rs.any():
        h = lab.shape[0]
        k = cfg.RS_BRIDGE_PX * max(lab.shape) / cfg.OUT_SIZE
        rows = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], lab.shape)
        up = np.maximum.accumulate(np.where(part, rows, -10 ** 6), axis=0)
        down = np.minimum.accumulate(np.where(part, rows, 10 ** 6)[::-1], axis=0)[::-1]
        part = part | (rs & ((rows - up) <= k) & ((down - rows) <= k))
    return part


def box_reduce(mask: np.ndarray, size: int = cfg.MAP_SIZE) -> np.ndarray:
    """bool 그림 → 칸마다 덮은 넓이의 비율 (uint8, 0 – 255). PIL 의 BOX 는 칸에 드는 화소의 평균이다."""
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.BOX), dtype=np.uint8)


def _se_cells(frac: np.ndarray) -> int:
    """줄인 뒤 SE 로 치는 칸의 수 (학습 때의 문턱 그대로)."""
    return int(((frac[cfg.F_SE] / 255.0 >= cfg.CELL_FRAC) & (frac[cfg.F_VALID] / 255.0 >= cfg.VALID_FRAC)).sum())


def _build_dscnn(row: dict):
    """DSCNN 예측의 한 층 → 넓이 비율 그림. RS · SE 는 DSCNN 라벨, 부품 자리는 CAD."""
    build, li = row["build"], int(row["layer"])
    cad, lab = dscnn_se.read_layer(build, li)
    valid = lab != cfg.IGNORE_INDEX
    rs, se = lab == cfg.DSCNN_RS, lab == cfg.DSCNN_SE
    frac = np.stack([box_reduce(rs), box_reduce(se), box_reduce(cad), box_reduce(valid)])
    scale = (max(lab.shape) / cfg.OUT_SIZE) ** 2
    other = valid & ~rs & ~se & (lab > 1)                  # Powder (0) · Printed (1) 가 아닌 나머지 DSCNN 클래스 — "결함 없음" 으로 읽는다
    meta = {
        "data": "dscnn", "id": f"{build}_{li:04d}", "key": f"ORNL-{build}/{li:07d}", "source": build,
        "shape": list(lab.shape), "valid": float(valid.mean()), "part": float(cad.mean()),
        "rs_px": float(rs.sum() / scale), "se_px": float(se.sum() / scale), "other_defect_px": float(other.sum() / scale),
        "se_cells": _se_cells(frac),
    }
    return frac, meta


def _build_one(task):
    name, root, row = task
    if name == "dscnn":
        return _build_dscnn(row)
    lab = np.load(Path(root) / "annotations" / f"{row['id']}.npy")
    if lab.ndim != 2 or int(lab.min()) < cfg.IGNORE_INDEX or int(lab.max()) >= cfg.N_CLASSES:
        raise RuntimeError(f"FATAL: {name} {row['id']} 의 라벨 값이 범위 밖이다")
    valid = lab != cfg.IGNORE_INDEX
    part = part_region(lab)
    frac = np.stack([box_reduce(lab == cfg.RS), box_reduce(lab == cfg.SE), box_reduce(part), box_reduce(valid)])
    scale = (max(lab.shape) / cfg.OUT_SIZE) ** 2
    meta = {
        "data": name, "id": row["id"], "key": layer_key(row), "source": row["process_code"] if name == "legacy" else f"mc{row['mc_id']}",
        "shape": list(lab.shape), "valid": float(valid.mean()), "part": float(part.mean()),
        "rs_px": float((lab == cfg.RS).sum() / scale), "se_px": float((lab == cfg.SE).sum() / scale),     # 1036² 로 환산한 화소 수
        "other_defect_px": float(np.isin(lab, [c for c in range(2, cfg.N_CLASSES) if c not in cfg.GEN_CLASSES]).sum() / scale),
        "se_cells": _se_cells(frac),
    }
    return frac, meta


def pool_settings() -> dict:
    return {"version": cfg.POOL_VERSION, "size": cfg.MAP_SIZE, "schema": cfg.SCHEMA_VERSION, "gen_classes": list(cfg.GEN_CLASSES),
            "part_classes": list(cfg.PART_CLASSES), "hole_powder_max": cfg.HOLE_POWDER_MAX, "rs_bridge_px": cfg.RS_BRIDGE_PX,
            "min_valid_frac": cfg.MIN_VALID_FRAC, "channels": ["RS", "SE", "part", "valid"],
            "cell_frac": cfg.CELL_FRAC, "min_switch_cells": cfg.MIN_SWITCH_CELLS, "dscnn": dscnn_se.list_settings()}


def dataset_stamps() -> dict:
    """자료가 바뀌었는지 알아보는 표 — 두 사람 GT 는 변환 기록의 만든 시각, DSCNN 층은 고른 목록의 만든 시각 · 층 수."""
    out = {}
    for name, root in cfg.GT_ROOTS.items():
        p = root / "conversion.json"
        out[name] = json.loads(p.read_text(encoding="utf-8")).get("created_at", "") if p.is_file() else ""
    out["dscnn"] = dscnn_se.list_stamp()
    return out


def build_pool(workers: int = 16, overwrite: bool = False, log=print) -> None:
    if cfg.POOL_FILE.is_file() and cfg.POOL_META.is_file() and not overwrite:
        meta = json.loads(cfg.POOL_META.read_text(encoding="utf-8"))
        if meta.get("settings") == pool_settings() and meta.get("dataset_stamps") == dataset_stamps():
            log(f"[labelmap] 라벨 풀이 이미 있다: {cfg.POOL_FILE} ({meta['n']} 장) — 다시 만들려면 --overwrite")
            return
        log("[labelmap] 라벨 풀의 설정이나 데이터셋이 바뀌었다 — 다시 만든다")
    t0 = time.time()
    tasks = [(name, str(cfg.GT_ROOTS[name]), row) for name in cfg.GT_ROOTS for row in read_index(name)]
    tasks += [("dscnn", "", row) for row in dscnn_se.load_list()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_build_one, tasks, chunksize=2))

    def why_not(m: dict) -> str:
        if m["valid"] < cfg.MIN_VALID_FRAC:
            return "valid"                                  # 라벨이 절반에 못 미친다
        if m["data"] == "dscnn" and m["se_cells"] < cfg.MIN_SWITCH_CELLS:
            return "se_cells"                               # 줄이고 나니 SE 가 스위치를 켤 만큼 남지 않았다 — "SE 가 나온 층" 이 아니게 된다
        return ""

    for _, m in res:
        m["why_dropped"] = why_not(m)
    keep = [i for i, (_, m) in enumerate(res) if not m["why_dropped"]]
    dropped = [res[i][1] for i in range(len(res)) if i not in set(keep)]
    frac = np.stack([res[i][0] for i in keep])
    layers = [res[i][1] for i in keep]
    keys = [m["key"] for m in layers]
    if len(set(keys)) != len(keys):
        raise RuntimeError("FATAL: 출처끼리 레이어 key 가 겹친다")
    cfg.POOL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cfg.POOL_FILE.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, frac=frac)
    tmp.replace(cfg.POOL_FILE)
    meta = {"settings": pool_settings(), "dataset_stamps": dataset_stamps(), "n": len(layers), "layers": layers,
            "dropped": [{"key": m["key"], "data": m["data"], "valid": m["valid"], "why": m["why_dropped"], "se_cells": m["se_cells"]} for m in dropped],
            "created": time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))}
    cfg.POOL_META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {n: sum(1 for m in layers if m["data"] == n) for n in cfg.DATA_NAMES}
    why = {w: sum(1 for m in dropped if m["why_dropped"] == w) for w in ("valid", "se_cells")}
    log(f"[labelmap] 라벨 풀: {len(layers)} 장 (기존 GT {by['legacy']} · HBNU {by['hbnu']} · DSCNN 예측의 SE 층 {by['dscnn']})  "
        f"뺀 것: 라벨이 절반에 못 미친 {why['valid']} 장 · 줄이고 나니 SE 가 남지 않은 DSCNN 층 {why['se_cells']} 장 → {cfg.POOL_FILE}  ({time.time() - t0:.0f}초)")


def load_holdout() -> dict[str, list[str]]:
    spec = json.loads(cfg.HOLDOUT_FILE.read_text(encoding="utf-8"))
    if spec["left"] != cfg.HOLDOUTS["f0"]:
        raise RuntimeError(f"FATAL: {cfg.HOLDOUT_FILE.name} 의 남는 레이어 수 {spec['left']} 가 config ({cfg.HOLDOUTS['f0']}) 와 다르다")
    return spec["keys"]


class LabelPool:
    """라벨 풀을 읽어 학습 몫과 뺀 몫으로 가른다.

    frac      (N, 4, S, S) uint8   학습에 쓰는 레이어 (채널: RS · SE · 부품 자리 · 라벨 있음) — 고른 출처 (sources) 를 한데 섞은 것
    held_frac (M, 4, S, S) uint8   뺀 레이어 (표본 시트 · 점검에서 부품 배치와 진짜 맵으로 쓴다). holdout="none" 이면 비어 있다
    layers / held_layers           레이어의 기록 (key · data · source · 화소 수)
    """

    def __init__(self, holdout: str = cfg.DEFAULT_HOLDOUT, log=None, limit: int = 0, sources=cfg.DATA_NAMES):
        if holdout not in cfg.HOLDOUTS:
            raise ValueError(f"FATAL: holdout 은 {list(cfg.HOLDOUTS)} 가운데 하나다: {holdout!r}")
        sources = tuple(n for n in cfg.DATA_NAMES if n in set(sources))
        if not sources or set(sources) - set(cfg.DATA_NAMES):
            raise ValueError(f"FATAL: sources 는 {list(cfg.DATA_NAMES)} 가운데서 고른다: {sources!r}")
        if not (cfg.POOL_FILE.is_file() and cfg.POOL_META.is_file()):
            raise FileNotFoundError(f"FATAL: 라벨 풀 {cfg.POOL_FILE} 없음 — python -m DefSeg_AM.experiments.generators.gen_label.only_se_rs.data.label_pool 로 만든다 (compose 의 pool phase)")
        meta = json.loads(cfg.POOL_META.read_text(encoding="utf-8"))
        if meta.get("settings") != pool_settings():
            raise RuntimeError(f"FATAL: 라벨 풀 {cfg.POOL_FILE.name} 의 설정이 지금의 config 와 다르다 — --overwrite 로 다시 만들 것")
        if meta.get("dataset_stamps") != dataset_stamps():
            raise RuntimeError("FATAL: 라벨 풀을 만든 뒤에 데이터셋을 다시 변환했거나 DSCNN 층의 목록이 바뀌었다 — --overwrite 로 다시 만들 것")
        frac = np.load(cfg.POOL_FILE)["frac"]
        layers = meta["layers"]
        if frac.shape != (len(layers), 4, cfg.MAP_SIZE, cfg.MAP_SIZE):
            raise RuntimeError(f"FATAL: 라벨 풀의 모양이 다르다: {frac.shape}")
        held_keys = set()
        if holdout == "f0":
            hk = load_holdout()
            held_keys = set(hk["legacy"]) | set(hk["hbnu"])
            all_keys = {m["key"] for m in layers} | {m["key"] for m in meta["dropped"]}
            missing = held_keys - all_keys
            if missing:
                raise RuntimeError(f"FATAL: 뺄 목록의 레이어 {len(missing)} 장이 데이터셋에 없다: {sorted(missing)[:3]}")
        is_held = np.array([m["key"] in held_keys for m in layers])
        # 뺀 뒤의 레이어 수가 기대값과 같은지 (라벨이 모자라 풀에서 빠진 것까지 세어)
        for name, want in cfg.HOLDOUTS[holdout].items():
            got = sum(1 for m, h in zip(layers, is_held) if m["data"] == name and not h) + \
                sum(1 for m in meta["dropped"] if m["data"] == name and m["key"] not in held_keys)
            if got != want:
                raise RuntimeError(f"FATAL: holdout {holdout!r} 에서 {name} 의 학습 레이어가 {got} 장이다 (기대 {want})")
        n_dscnn = sum(1 for m in layers if m["data"] == "dscnn") + sum(1 for m in meta["dropped"] if m["data"] == "dscnn")
        if n_dscnn != len(dscnn_se.load_list()):
            raise RuntimeError(f"FATAL: 라벨 풀의 DSCNN 층이 {n_dscnn} 장이다 (목록 {len(dscnn_se.load_list())} 장)")
        use = np.array([m["data"] in sources for m in layers])
        tr = np.flatnonzero(~is_held & use)
        if limit:
            tr = tr[np.linspace(0, len(tr) - 1, min(limit, len(tr))).round().astype(int)]
        self.holdout = holdout
        self.sources = sources
        self.frac = frac[tr]
        self.layers = [layers[i] for i in tr]
        hd = np.flatnonzero(is_held)
        self.held_frac = frac[hd]
        self.held_layers = [layers[i] for i in hd]
        self.dropped = meta["dropped"]
        if log is not None:
            by = {n: sum(1 for m in self.layers if m["data"] == n) for n in cfg.DATA_NAMES}
            log.info(f"라벨 풀: 학습 {len(self.layers)} 장 — 한데 섞는다 (기존 GT {by['legacy']} · HBNU {by['hbnu']} · DSCNN 예측의 SE 층 {by['dscnn']})  "
                     f"뺀 것 {len(self.held_layers)} 장  [holdout {holdout}, 출처 {'+'.join(sources)}, 풀에 넣지 않은 것 {len(self.dropped)} 장]")

    def stats(self) -> dict:
        def one(layers):
            return {"layers": len(layers), "with_RS": sum(1 for m in layers if m["rs_px"] >= cfg.REFINE_MIN_PX),
                    "with_SE": sum(1 for m in layers if m["se_px"] >= cfg.REFINE_MIN_PX),
                    "by_data": {n: sum(1 for m in layers if m["data"] == n) for n in cfg.DATA_NAMES}}
        return {"holdout": self.holdout, "sources": list(self.sources), "train": one(self.layers), "held": one(self.held_layers), "dropped": len(self.dropped)}


def main():
    ap = argparse.ArgumentParser(description="결함 맵 모델 — 라벨 풀 만들기 (CPU. 사람 GT 둘 + DSCNN 예측의 SE 층)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    build_pool(args.workers, args.overwrite)
    for h in cfg.HOLDOUTS:
        print(f"[labelmap] holdout {h}: {json.dumps(LabelPool(h).stats(), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
