"""라벨 풀 — 학습 자료의 라벨 맵을 512² 로 줄여 모아 둔 것 (PLAN_LABELMAP_C8 §2). `experiments/generators/gen_label/only_se_rs/data/label_pool.py` 를 복사해 결함 여덟 종류로 넓혔다.

출처가 셋이다 (config 의 DATA_NAMES):
    legacy · hbnu   사람 GT — `Data/ORNL/DSCNN_Dataset_pbf-2026.11/` 와 `Data/HBNU/HBNU_Dataset_pbf-2026.11/` 의 `annotations/{id}.npy` · `index.csv` · `classes.json`
    dscnn           ORNL 빌드의 DSCNN 예측 가운데 SE 가 나온 층 — `splits/dscnn_se_v1.json` 의 층을 HDF5 에서 읽는다 (`data/dscnn_se.py`).
                    사람이 칠한 것이 아니라 모델의 출력이다. 부품 자리는 라벨이 아니라 CAD 에서 온다
사진은 읽지 않는다.

레이어마다 원본 해상도에서 열 장의 그림을 만들고, 칸마다 "덮은 넓이의 비율" 로 512² 에 줄여 둔다 (uint8, 0 – 255):
    결함 여덟    IS · PS · RS · RH · SE · SP · OM · DB 의 화소 (config 의 GEN_CLASSES 순서)
    부품 자리    사람 GT: (Printed ∪ SE ∪ OM) + 분말이 없는 구멍 + 부품을 가로지르는 결함 화소 (CAD 가 없다).  DSCNN 층: CAD (`slices/part_ids > 0`)
    라벨 있음    미레이블 (−1) 이 아닌 화소
비율로 두는 까닭: 학습 때의 증강 (이동 · 크기) 을 이 그림에 건 뒤에 문턱을 넘는 칸만 그 클래스로 친다 — 가는 줄이 줄이는 과정에서 끊기지 않는다.

풀에는 세 출처의 레이어가 전부 들어 있다 (라벨이 절반도 안 되는 레이어, 줄이고 나니 SE 가 스위치를 켤 만큼 남지 않은 DSCNN 층만 뺀다).
DSCNN 층은 대응되는 결함 (RS · RH · SE · SP · OM · DB) 이 다 들어 있다 — 학습에 무엇을 쓸지는 읽을 때 고른다 (`LabelPool(dscnn_classes=…)`).
학습에서 뺄 레이어와 쓸 출처도 읽을 때 가른다 (`holdout=…, sources=…`). 학습은 풀 전체에서 무작위로 뽑는다 — 출처를 섞는다.

만들기 (CPU, 1분 안팎):
    python -m DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.label_pool [--overwrite] [--workers 16]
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

from .. import config_labelmap_c8 as cfg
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
        raise RuntimeError(f"FATAL: {path} 의 클래스가 config ({cfg.SCHEMA_VERSION}) 와 다르다: {meta.get('schema')} {keys}")
    if meta.get("unlabeled") != cfg.IGNORE_INDEX:
        raise RuntimeError(f"FATAL: {path} 의 미레이블 값이 {cfg.IGNORE_INDEX} 이 아니다")


def read_index(name: str) -> list[dict]:
    root = cfg.GT_ROOTS[name]
    check_schema(root)
    with open(root / "index.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != cfg.GT_EXPECTED[name]:
        raise RuntimeError(f"FATAL: {root / 'index.csv'} 의 레이어가 {len(rows)} 장이다 (기대 {cfg.GT_EXPECTED[name]}) — config 의 GT_EXPECTED 를 확인할 것")
    return rows


def layer_key(row: dict) -> str:
    return f"{row['process_code']}/{int(row['layer']):07d}"


def _between(part: np.ndarray, k: float, axis: int) -> np.ndarray:
    """axis 방향의 양쪽 k 화소 안에 부품이 있는 화소 (axis 0 = 같은 열의 위 · 아래, 1 = 같은 행의 왼쪽 · 오른쪽)."""
    idx = np.arange(part.shape[axis], dtype=np.int32)
    pos = np.broadcast_to(idx[:, None] if axis == 0 else idx[None, :], part.shape)
    before = np.maximum.accumulate(np.where(part, pos, -10 ** 6), axis=axis)
    after = np.flip(np.minimum.accumulate(np.flip(np.where(part, pos, 10 ** 6), axis=axis), axis=axis), axis=axis)
    return ((pos - before) <= k) & ((after - pos) <= k)


def part_region(lab: np.ndarray) -> np.ndarray:
    """라벨 맵 → 부품 자리 (원본 해상도, bool). 규칙은 config 의 "부품 배치를 라벨에서 얻는 규칙"."""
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
    # 부품을 가로지르는 결함 — 양쪽 가까이에 부품이 있는 결함 화소 (가로 줄은 위 · 아래, 세로 줄은 왼쪽 · 오른쪽, 덩어리는 네 방향 모두)
    present = [c for c in cfg.GAP_RULES if (lab == c).any()]
    if present:
        k = cfg.GAP_PX * max(lab.shape) / cfg.OUT_SIZE
        rules = {cfg.GAP_RULES[c] for c in present}
        gv = _between(part, k, 0) if rules & {"v", "both"} else None
        gh = _between(part, k, 1) if rules & {"h", "both"} else None
        add = np.zeros_like(part)
        for c in present:
            rule = cfg.GAP_RULES[c]
            add |= (lab == c) & (gv if rule == "v" else gh if rule == "h" else (gv & gh))
        part = part | add
    return part


def box_reduce(mask: np.ndarray, size: int = cfg.MAP_SIZE) -> np.ndarray:
    """bool 그림 → 칸마다 덮은 넓이의 비율 (uint8, 0 – 255). PIL 의 BOX 는 칸에 드는 화소의 평균이다."""
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.BOX), dtype=np.uint8)


def _layer_frac(lab: np.ndarray, part: np.ndarray) -> tuple[np.ndarray, dict, dict]:
    """pbf-2026.11 의 라벨 맵 + 부품 자리 → (넓이 비율 그림 (N_POOL_CH, S, S), 클래스별 화소 수 @1036², 줄인 뒤 클래스별 칸 수)."""
    valid = lab != cfg.IGNORE_INDEX
    scale = (max(lab.shape) / cfg.OUT_SIZE) ** 2
    frac = np.zeros((cfg.N_POOL_CH, cfg.MAP_SIZE, cfg.MAP_SIZE), np.uint8)
    px = {}
    for k, c in enumerate(cfg.GEN_CLASSES):
        m = lab == c
        n = int(m.sum())
        px[cfg.CLASS_ABBRS[c]] = round(n / scale, 1)       # 1036² 로 환산한 화소 수
        if n:
            frac[k] = box_reduce(m)
    frac[cfg.F_PART] = box_reduce(part)
    frac[cfg.F_VALID] = box_reduce(valid)
    ok = frac[cfg.F_VALID] / 255.0 >= cfg.VALID_FRAC
    cells = {a: int(((frac[k] / 255.0 >= cfg.CELL_FRAC) & ok).sum()) for k, a in enumerate(cfg.GEN_ABBRS)}   # 문턱을 넘는 칸 (겹치는 칸을 가르기 전)
    return frac, px, cells


def _build_dscnn(row: dict):
    """DSCNN 예측의 한 층 → 넓이 비율 그림. 결함은 DSCNN 라벨을 pbf-2026.11 로 옮긴 것, 부품 자리는 CAD."""
    build, li = row["build"], int(row["layer"])
    cad, lab12 = dscnn_se.read_layer(build, li)
    lab = dscnn_se.to_new(lab12)                           # 대응이 없는 클래스 (IS · Swelling · Misprint · Under Melting) 는 라벨 없음이 된다
    frac, px, cells = _layer_frac(lab, cad)
    scale = (max(lab.shape) / cfg.OUT_SIZE) ** 2
    meta = {
        "data": "dscnn", "id": f"{build}_{li:04d}", "key": f"ORNL-{build}/{li:07d}", "source": build,
        "shape": list(lab.shape), "valid": float((lab != cfg.IGNORE_INDEX).mean()), "part": float(cad.mean()),
        "px": px, "cells": cells,
        "unmapped_px": round(float(((lab12 != cfg.IGNORE_INDEX) & (lab == cfg.IGNORE_INDEX)).sum() / scale), 1),   # 대응이 없어 라벨 없음으로 둔 화소
    }
    return frac, meta


def _build_one(task):
    name, root, row = task
    if name == "dscnn":
        return _build_dscnn(row)
    lab = np.load(Path(root) / "annotations" / f"{row['id']}.npy")
    if lab.ndim != 2 or int(lab.min()) < cfg.IGNORE_INDEX or int(lab.max()) >= cfg.N_CLASSES:
        raise RuntimeError(f"FATAL: {name} {row['id']} 의 라벨 값이 범위 밖이다")
    part = part_region(lab)
    frac, px, cells = _layer_frac(lab, part)
    meta = {
        "data": name, "id": row["id"], "key": layer_key(row), "source": row["process_code"] if name == "legacy" else f"mc{row['mc_id']}",
        "shape": list(lab.shape), "valid": float((lab != cfg.IGNORE_INDEX).mean()), "part": float(part.mean()),
        "px": px, "cells": cells, "unmapped_px": 0.0,
    }
    return frac, meta


def pool_settings() -> dict:
    return {"version": cfg.POOL_VERSION, "size": cfg.MAP_SIZE, "schema": cfg.SCHEMA_VERSION, "gen_classes": list(cfg.GEN_CLASSES),
            "part_classes": list(cfg.PART_CLASSES), "hole_powder_max": cfg.HOLE_POWDER_MAX,
            "gap_px": cfg.GAP_PX, "gap_rules": {cfg.CLASS_ABBRS[c]: r for c, r in cfg.GAP_RULES.items()},
            "min_valid_frac": cfg.MIN_VALID_FRAC, "channels": list(cfg.GEN_ABBRS) + ["part", "valid"],
            "cell_frac": cfg.CELL_FRAC, "min_switch_cells": cfg.MIN_SWITCH_CELLS,
            "dscnn": dscnn_se.list_settings(), "ornl12_to_new": {str(k): v for k, v in cfg.ORNL12_TO_NEW.items()}}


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
            log(f"[labelmap-c8] 라벨 풀이 이미 있다: {cfg.POOL_FILE} ({meta['n']} 장) — 다시 만들려면 --overwrite")
            return
        log("[labelmap-c8] 라벨 풀의 설정이나 데이터셋이 바뀌었다 — 다시 만든다")
    t0 = time.time()
    tasks = [(name, str(cfg.GT_ROOTS[name]), row) for name in cfg.GT_ROOTS for row in read_index(name)]
    tasks += [("dscnn", "", row) for row in dscnn_se.load_list()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_build_one, tasks, chunksize=2))

    def why_not(m: dict) -> str:
        if m["valid"] < cfg.MIN_VALID_FRAC:
            return "valid"                                  # 라벨이 절반에 못 미친다
        if m["data"] == "dscnn" and m["cells"]["SE"] < cfg.MIN_SWITCH_CELLS:
            return "se_cells"                               # 줄이고 나니 SE 가 스위치를 켤 만큼 남지 않았다 — "SE 가 나온 층" 이 아니게 된다
        return ""

    for _, m in res:
        m["why_dropped"] = why_not(m)
    keep = [i for i, (_, m) in enumerate(res) if not m["why_dropped"]]
    kept = set(keep)
    dropped = [res[i][1] for i in range(len(res)) if i not in kept]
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
            "dropped": [{"key": m["key"], "data": m["data"], "valid": m["valid"], "why": m["why_dropped"], "se_cells": m["cells"]["SE"]} for m in dropped],
            "created": time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))}
    cfg.POOL_META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {n: sum(1 for m in layers if m["data"] == n) for n in cfg.DATA_NAMES}
    why = {w: sum(1 for m in dropped if m["why_dropped"] == w) for w in ("valid", "se_cells")}
    log(f"[labelmap-c8] 라벨 풀: {len(layers)} 장 (기존 GT {by['legacy']} · HBNU {by['hbnu']} · DSCNN 예측의 SE 층 {by['dscnn']})  "
        f"뺀 것: 라벨이 절반에 못 미친 {why['valid']} 장 · 줄이고 나니 SE 가 남지 않은 DSCNN 층 {why['se_cells']} 장 → {cfg.POOL_FILE}  ({time.time() - t0:.0f}초)")


def load_holdout() -> dict[str, list[str]]:
    spec = json.loads(cfg.HOLDOUT_FILE.read_text(encoding="utf-8"))
    if spec["left"] != cfg.HOLDOUTS["f0"]:
        raise RuntimeError(f"FATAL: {cfg.HOLDOUT_FILE.name} 의 남는 레이어 수 {spec['left']} 가 config ({cfg.HOLDOUTS['f0']}) 와 다르다")
    return spec["keys"]


def norm_dscnn_classes(names) -> tuple[str, ...]:
    """DSCNN 층에서 받아들일 결함의 약어 목록 → GEN_CLASSES 의 순서로. 대응이 없는 것 (IS · PS) 을 주면 멈춘다."""
    ok = [cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_MAPPED]
    bad = [a for a in names if a not in ok]
    if bad:
        raise ValueError(f"FATAL: DSCNN 예측에서 올 수 없는 결함이다: {bad} — {ok} 가운데서 고른다 (DSCNN 의 Incomplete Spreading 은 새 체계의 IS / PS 로 가를 수 없다)")
    return tuple(a for a in ok if a in set(names))


class LabelPool:
    """라벨 풀을 읽어 학습 몫과 뺀 몫으로 가른다.

    frac      (N, N_POOL_CH, S, S) uint8   학습에 쓰는 레이어 (채널: 결함 여덟 · 부품 자리 · 라벨 있음) — 고른 출처 (sources) 를 한데 섞은 것
    held_frac (M, N_POOL_CH, S, S) uint8   뺀 레이어 (표본 시트 · 점검에서 부품 배치와 진짜 맵으로 쓴다). holdout="none" 이면 비어 있다
    layers / held_layers                   레이어의 기록 (key · data · source · 클래스별 화소 수 `px`)

    dscnn_classes: DSCNN 층에서 받아들일 결함 (약어). 거기에 없는 결함의 비율 그림은 그 층에서 0 으로 지운다 — "결함 없음" 으로 읽힌다. 기록의 `px` 도 0 이 된다.
    """

    def __init__(self, holdout: str = cfg.DEFAULT_HOLDOUT, log=None, limit: int = 0, sources=cfg.DATA_NAMES, dscnn_classes=None):
        if holdout not in cfg.HOLDOUTS:
            raise ValueError(f"FATAL: holdout 은 {list(cfg.HOLDOUTS)} 가운데 하나다: {holdout!r}")
        sources = tuple(n for n in cfg.DATA_NAMES if n in set(sources))
        if not sources or set(sources) - set(cfg.DATA_NAMES):
            raise ValueError(f"FATAL: sources 는 {list(cfg.DATA_NAMES)} 가운데서 고른다: {sources!r}")
        dscnn_classes = norm_dscnn_classes([cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_CLASSES_DEFAULT] if dscnn_classes is None else dscnn_classes)
        if not (cfg.POOL_FILE.is_file() and cfg.POOL_META.is_file()):
            raise FileNotFoundError(f"FATAL: 라벨 풀 {cfg.POOL_FILE} 없음 — python -m DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.label_pool 로 만든다 (compose 의 pool phase)")
        meta = json.loads(cfg.POOL_META.read_text(encoding="utf-8"))
        if meta.get("settings") != pool_settings():
            raise RuntimeError(f"FATAL: 라벨 풀 {cfg.POOL_FILE.name} 의 설정이 지금의 config 와 다르다 — --overwrite 로 다시 만들 것")
        if meta.get("dataset_stamps") != dataset_stamps():
            raise RuntimeError("FATAL: 라벨 풀을 만든 뒤에 데이터셋을 다시 변환했거나 DSCNN 층의 목록이 바뀌었다 — --overwrite 로 다시 만들 것")
        frac = np.load(cfg.POOL_FILE)["frac"]
        layers = meta["layers"]
        if frac.shape != (len(layers), cfg.N_POOL_CH, cfg.MAP_SIZE, cfg.MAP_SIZE):
            raise RuntimeError(f"FATAL: 라벨 풀의 모양이 다르다: {frac.shape}")
        # DSCNN 층에서 받아들이지 않는 결함을 지운다
        off = [k for k, a in enumerate(cfg.GEN_ABBRS) if a not in dscnn_classes]
        for i, m in enumerate(layers):
            if m["data"] == "dscnn":
                frac[i, off] = 0
                m["px_all"] = dict(m["px"])                # 지우기 전의 값 (DSCNN 이 낸 것 전부)
                m["px"] = {a: (v if a in dscnn_classes else 0.0) for a, v in m["px"].items()}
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
        self.dscnn_classes = dscnn_classes
        self.frac = frac[tr]
        self.layers = [layers[i] for i in tr]
        hd = np.flatnonzero(is_held)
        self.held_frac = frac[hd]
        self.held_layers = [layers[i] for i in hd]
        self.dropped = meta["dropped"]
        if log is not None:
            by = {n: sum(1 for m in self.layers if m["data"] == n) for n in cfg.DATA_NAMES}
            log.info(f"라벨 풀: 학습 {len(self.layers)} 장 — 한데 섞는다 (기존 GT {by['legacy']} · HBNU {by['hbnu']} · DSCNN 예측의 SE 층 {by['dscnn']})  "
                     f"뺀 것 {len(self.held_layers)} 장  [holdout {holdout}, 출처 {'+'.join(sources)}, DSCNN 층에서 받는 결함 {'·'.join(dscnn_classes) or '없음'}, "
                     f"풀에 넣지 않은 것 {len(self.dropped)} 장]")

    def stats(self) -> dict:
        def one(layers):
            return {"layers": len(layers),
                    "with": {a: sum(1 for m in layers if m["px"][a] >= cfg.REFINE_MIN_PX) for a in cfg.GEN_ABBRS},     # 그 결함이 있는 레이어 (30 px 이상)
                    "by_data": {n: sum(1 for m in layers if m["data"] == n) for n in cfg.DATA_NAMES}}
        return {"holdout": self.holdout, "sources": list(self.sources), "dscnn_classes": list(self.dscnn_classes),
                "train": one(self.layers), "held": one(self.held_layers), "dropped": len(self.dropped)}


def main():
    ap = argparse.ArgumentParser(description="결함 맵 모델 (8 클래스판) — 라벨 풀 만들기 (CPU. 사람 GT 둘 + DSCNN 예측의 SE 층)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    build_pool(args.workers, args.overwrite)
    for h in cfg.HOLDOUTS:
        print(f"[labelmap-c8] holdout {h}: {json.dumps(LabelPool(h).stats(), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
