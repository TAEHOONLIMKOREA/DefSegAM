"""DSCNN 예측의 풀 — 1 단계 (pretrain) 의 학습 자료 (PLAN_PRETRAIN_FINETUNE §2.1).

ORNL 이 배포한 DSCNN 예측 (HDF5 의 `slices/segmentation_results`, 12-class) 을 **모든 층** 읽어 512² 로 줄여 둔다 (2026-12-13 사용자: "DSCNN 의 모든 pseudo label 을 먼저 학습").
**DSCNN 예측은 사람이 칠한 것이 아니라 모델의 출력이다 (의사 라벨).** 사진은 읽지 않는다. 이 폴더가 DSCNN 예측을 읽는 곳은 이 파일 하나다.

    라벨       12 장의 마스크를 번호 순서대로 덮어쓴 것 (큰 번호가 이긴다 — v4 – v6 · v9 · 다른 두 결함 맵 모델과 같은 규칙). 어느 마스크도 없는 화소는 라벨 없음
    클래스     12-class 를 `pbf-2026.11` 로 옮긴다 (config 의 `ORNL12_TO_NEW`) — 결함은 RS · RH · SE · SP · OM · DB 가 온다.
               대응이 없는 넷 (Incomplete Spreading · Swelling · Misprint · Under Melting) 은 라벨 없음이 된다 — **IS · PS 는 DSCNN 예측에서 오지 않는다**
    부품 배치  라벨에서 뽑지 않고 CAD (`slices/part_ids > 0`) 를 그대로 쓴다
    빼는 층    라벨 있는 화소가 절반에 못 미치는 층 (빌드의 맨 앞 · 맨 뒤의 예측이 없는 층)

풀에는 다섯 빌드가 다 들어 있다. 학습에 쓸 빌드 (기본 B2 – B5 — B1 은 저장소의 비교용 빌드) 와 받아들일 결함 (기본: 대응되는 것 전부) 은 읽을 때 고른다 (`DscnnPool(builds=…, classes=…)`).

풀의 형식 (config 의 "DSCNN 예측의 풀"): 층마다 512² 의 칸에 한 바이트 — 아래 4 비트 = 칸의 결함 (0 결함 없음 · k + 1 = GEN_CLASSES[k]), 0x10 = 부품 자리, 0x20 = 라벨 있음.
칸의 결함은 사람 GT 의 풀과 같은 규칙으로 정한다: 칸마다 그 결함이 덮은 넓이의 비율이 CELL_FRAC 이상인 것 가운데 가장 넓게 덮은 것.

만들기 (CPU, 16 프로세스로 약 5분. 메모리는 프로세스마다 2 GB 쯤):
    python -m DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.data.dscnn_pool [--overwrite] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from ......common.config import ORNL_BUILD_FILES, ORNL_CLASS_NAMES, ORNL_HDF5_DIR
from .. import config_pretrain_finetune as cfg
from .gt_pool import box_reduce

_SEG = "slices/segmentation_results"
_CAD = "slices/part_ids"
N_ORNL = len(ORNL_CLASS_NAMES)

# ORNL 12-class 의 번호 → 맵의 채널 (0 = 결함이 아니다 · k + 1 = GEN_CLASSES[k]) 과 "라벨 있음". 표의 마지막 칸은 라벨 없음 (−1 로 찾으면 이 칸이 나온다)
_DEFECT_OF = {c12: cfg.GEN_CLASSES.index(new) + 1 for c12, new in cfg.ORNL12_TO_NEW.items() if new in cfg.GEN_CLASSES}     # {2: RH, 3: RS, 6: DB, 7: SE, 8: SP, 10: OM}
_VALID_LUT = np.zeros(N_ORNL + 1, bool)
for _c12, _new in cfg.ORNL12_TO_NEW.items():
    _VALID_LUT[_c12] = _new != cfg.IGNORE_INDEX
_UNMAPPED = tuple(c12 for c12, new in cfg.ORNL12_TO_NEW.items() if new == cfg.IGNORE_INDEX)


def hdf5_path(build: str) -> Path:
    return ORNL_HDF5_DIR / ORNL_BUILD_FILES[build]


def pool_settings() -> dict:
    return {"version": cfg.DSCNN_POOL_VERSION, "size": cfg.MAP_SIZE, "schema": cfg.SCHEMA_VERSION, "gen_classes": list(cfg.GEN_CLASSES),
            "builds": list(cfg.DSCNN_POOL_BUILDS), "ornl12_to_new": {str(k): v for k, v in cfg.ORNL12_TO_NEW.items()},
            "label_rule": "larger class id overwrites", "part": "CAD (slices/part_ids > 0)",
            "cell_frac": cfg.CELL_FRAC, "part_frac": cfg.PART_FRAC, "valid_frac": cfg.VALID_FRAC, "min_valid_frac": cfg.DSCNN_MIN_VALID_FRAC,
            "px_grid": cfg.OUT_SIZE, "bits": {"cls": cfg.P_CLS_MASK, "part": cfg.P_PART, "valid": cfg.P_VALID}}


def hdf5_stamps() -> dict:
    """HDF5 가 바뀌었는지 알아보는 표 — 파일의 크기와 고친 시각."""
    out = {}
    for b in cfg.DSCNN_POOL_BUILDS:
        p = hdf5_path(b)
        out[b] = [p.stat().st_size, int(p.stat().st_mtime)] if p.is_file() else []
    return out


def _blocks(build: str) -> list[tuple[str, int, int]]:
    """빌드의 층을 HDF5 의 압축 덩이 두께대로 나눈 묶음 — 묶음마다 덩이를 한 번만 푼다."""
    path = hdf5_path(build)
    if not path.is_file():
        raise FileNotFoundError(f"FATAL: {path} 없음 — ORNL HDF5")
    with h5py.File(path, "r") as f:
        d = f[_SEG]["0"]
        n, step = d.shape[0], (d.chunks[0] if d.chunks else 64)
    return [(build, s, min(s + step, n)) for s in range(0, n, step)]


def _reduce_block(task: tuple[str, int, int]):
    """한 묶음의 층 → (칸마다 한 바이트의 그림 (n, S, S) uint8, 층마다의 기록)."""
    build, start, stop = task
    n = stop - start
    with h5py.File(hdf5_path(build), "r") as f:
        seg, cad_d = f[_SEG], f[_CAD]
        h, w = seg["0"].shape[1:]
        lab12 = np.full((n, h, w), cfg.IGNORE_INDEX, np.int8)
        for c in range(N_ORNL):                                   # 큰 번호가 덮어쓴다
            lab12[np.asarray(seg[str(c)][start:stop]).astype(bool)] = c
        half = max((cad_d.chunks[0] if cad_d.chunks else 32), 1)  # CAD 는 uint32 라 덩이 두께만큼씩 읽어 곧바로 bool 로 줄인다
        cad = np.concatenate([np.asarray(cad_d[s:min(s + half, stop)]) > 0 for s in range(start, stop, half)])
    S = cfg.MAP_SIZE
    scale = (max(h, w) / cfg.OUT_SIZE) ** 2                       # 원본 화소 수 → 1036² 로 환산한 수
    packed = np.zeros((n, S, S), np.uint8)
    st = {"layer": np.arange(start, stop, dtype=np.int32), "valid": np.zeros(n, np.float32), "part": np.zeros(n, np.float32),
          "px": np.zeros((n, cfg.N_GEN), np.float32), "cells": np.zeros((n, cfg.N_GEN), np.int32), "unmapped_px": np.zeros(n, np.float32)}
    for i in range(n):
        lab = lab12[i]
        count = np.bincount(lab.ravel().astype(np.int16) + 1, minlength=N_ORNL + 1)      # [라벨 없음, 0, 1, …, 11]
        valid = _VALID_LUT[lab]
        st["valid"][i] = float(valid.mean())
        st["part"][i] = float(cad[i].mean())
        st["unmapped_px"][i] = sum(int(count[c + 1]) for c in _UNMAPPED) / scale
        ok = box_reduce(valid) / 255.0 >= cfg.VALID_FRAC
        top = np.zeros((S, S), np.uint8)
        cls = np.zeros((S, S), np.uint8)
        for c12, ch in sorted(_DEFECT_OF.items(), key=lambda kv: kv[1]):                 # 채널 번호가 작은 것부터 — 넓이가 같으면 앞 번호가 남는다 (학습 묶음의 규칙과 같다)
            if count[c12 + 1] == 0:
                continue
            st["px"][i, ch - 1] = count[c12 + 1] / scale
            fr = box_reduce(lab == c12)
            better = fr > top
            cls[better] = ch
            top[better] = fr[better]
        cls[top / 255.0 < cfg.CELL_FRAC] = 0
        st["cells"][i] = np.bincount(cls[ok].ravel(), minlength=cfg.N_MAP_CH)[1:]
        part = box_reduce(cad[i]) / 255.0 >= cfg.PART_FRAC
        packed[i] = cls | (part.astype(np.uint8) * cfg.P_PART) | (ok.astype(np.uint8) * cfg.P_VALID)
    return build, packed, st


def build_pool(workers: int = 16, overwrite: bool = False, log=print) -> None:
    files = (cfg.DSCNN_POOL_FILE, cfg.DSCNN_POOL_STATS, cfg.DSCNN_POOL_META)
    if all(p.is_file() for p in files) and not overwrite:
        meta = json.loads(cfg.DSCNN_POOL_META.read_text(encoding="utf-8"))
        if meta.get("settings") == pool_settings() and meta.get("hdf5_stamps") == hdf5_stamps():
            log(f"[label-pretrain] DSCNN 예측의 풀이 이미 있다: {cfg.DSCNN_POOL_FILE} ({meta['n']:,} 층) — 다시 만들려면 --overwrite")
            return
        log("[label-pretrain] DSCNN 예측의 풀의 설정이나 HDF5 가 바뀌었다 — 다시 만든다")
    t0 = time.time()
    tasks = [t for b in cfg.DSCNN_POOL_BUILDS for t in _blocks(b)]
    log(f"[label-pretrain] DSCNN 예측의 풀 만들기: 빌드 {len(cfg.DSCNN_POOL_BUILDS)} 개 · {sum(e - s for _, s, e in tasks):,} 층 · 묶음 {len(tasks)} 개 · 프로세스 {workers} 개")
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, r in enumerate(ex.map(_reduce_block, tasks, chunksize=1)):
            res.append(r)
            if (k + 1) % 20 == 0 or k + 1 == len(tasks):
                log(f"[label-pretrain]   묶음 {k + 1}/{len(tasks)}  ({time.time() - t0:.0f}초)")
    build = np.concatenate([np.full(len(st["layer"]), b) for b, _, st in res])
    stats = {k: np.concatenate([st[k] for _, _, st in res]) for k in res[0][2]}
    keep = stats["valid"] >= cfg.DSCNN_MIN_VALID_FRAC
    packed = np.concatenate([p for _, p, _ in res])[keep]
    cfg.POOL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cfg.DSCNN_POOL_FILE.with_suffix(".tmp.npy")
    np.save(tmp, packed)
    tmp.replace(cfg.DSCNN_POOL_FILE)
    tmp = cfg.DSCNN_POOL_STATS.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, build=build[keep], **{k: v[keep] for k, v in stats.items()})
    tmp.replace(cfg.DSCNN_POOL_STATS)
    by_build = {}
    for b in cfg.DSCNN_POOL_BUILDS:
        m = build == b
        mk = m & keep
        by_build[b] = {
            "layers_in_hdf5": int(m.sum()), "kept": int(mk.sum()), "dropped": [int(v) for v in stats["layer"][m & ~keep]],
            # 그 결함이 스위치를 켤 만큼 (MIN_SWITCH_CELLS 칸) 있는 층의 수와, 판의 칸 가운데 그 결함의 몫 (%)
            "layers_with": {a: int((stats["cells"][mk, k] >= cfg.MIN_SWITCH_CELLS).sum()) for k, a in enumerate(cfg.GEN_ABBRS)},
            "cell_share_pct": {a: round(float(stats["cells"][mk, k].sum() / max(int(mk.sum()) * cfg.MAP_SIZE ** 2, 1) * 100), 4) for k, a in enumerate(cfg.GEN_ABBRS)},
            "unmapped_px_per_layer": round(float(stats["unmapped_px"][mk].mean()), 1) if mk.any() else 0.0,
        }
    meta = {"settings": pool_settings(), "hdf5_stamps": hdf5_stamps(), "n": int(keep.sum()), "by_build": by_build,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600)), "seconds": round(time.time() - t0)}
    cfg.DSCNN_POOL_META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[label-pretrain] DSCNN 예측의 풀: {int(keep.sum()):,} 층 (" + " · ".join(f"{b} {v['kept']:,}" for b, v in by_build.items())
        + f")  뺀 것: 라벨이 절반에 못 미친 {int((~keep).sum())} 층 → {cfg.DSCNN_POOL_FILE}  ({time.time() - t0:.0f}초)")
    for b, v in by_build.items():
        log(f"[label-pretrain]   {b}: 그 결함이 있는 층 — " + " · ".join(f"{a} {n:,}" for a, n in v["layers_with"].items() if n)
            + "  |  판에서의 몫 (%) — " + " · ".join(f"{a} {s:g}" for a, s in v["cell_share_pct"].items() if s))


def norm_classes(names) -> tuple[str, ...]:
    """받아들일 결함의 약어 목록 → GEN_CLASSES 의 순서로. 대응이 없는 것 (IS · PS) 을 주면 멈춘다."""
    ok = [cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_MAPPED]
    bad = [a for a in names if a not in ok]
    if bad:
        raise ValueError(f"FATAL: DSCNN 예측에서 올 수 없는 결함이다: {bad} — {ok} 가운데서 고른다 (DSCNN 의 Incomplete Spreading 은 새 체계의 IS / PS 로 가를 수 없다)")
    return tuple(a for a in ok if a in set(names))


def norm_builds(names) -> tuple[str, ...]:
    bad = [b for b in names if b not in cfg.DSCNN_POOL_BUILDS]
    if bad:
        raise ValueError(f"FATAL: 풀에 없는 빌드다: {bad} — {list(cfg.DSCNN_POOL_BUILDS)} 가운데서 고른다")
    return tuple(b for b in cfg.DSCNN_POOL_BUILDS if b in set(names))


class DscnnPool:
    """DSCNN 예측의 풀을 읽는다 (1 단계의 학습 자료 — 뺀 몫이 없다, 고른 빌드의 층을 전부 학습한다).

    packed  (N, S, S) uint8   칸마다 한 바이트 (config 의 P_CLS_MASK · P_PART · P_VALID)
    layers                    층의 기록 (key · data="dscnn" · source = 빌드 · 클래스별 화소 수 `px`)

    builds:  학습에 쓸 빌드 (기본 config 의 DSCNN_BUILDS_DEFAULT — B1 을 뺀 넷).
    classes: 받아들일 결함 (약어. 기본: 대응되는 것 전부). 거기에 없는 결함의 칸은 "결함 없음" 으로 지운다 — 기록의 `px` 도 0 이 된다.
    """

    def __init__(self, log=None, limit: int = 0, classes=None, builds=None):
        classes = norm_classes([cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_CLASSES_DEFAULT] if classes is None else classes)
        builds = norm_builds(cfg.DSCNN_BUILDS_DEFAULT if builds is None else builds)
        if not builds:
            raise ValueError("FATAL: 학습에 쓸 빌드가 없다")
        files = (cfg.DSCNN_POOL_FILE, cfg.DSCNN_POOL_STATS, cfg.DSCNN_POOL_META)
        if not all(p.is_file() for p in files):
            raise FileNotFoundError(f"FATAL: DSCNN 예측의 풀 {cfg.DSCNN_POOL_FILE} 없음 — python -m DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.data.dscnn_pool 로 만든다 (compose 의 pool phase)")
        meta = json.loads(cfg.DSCNN_POOL_META.read_text(encoding="utf-8"))
        if meta.get("settings") != pool_settings():
            raise RuntimeError(f"FATAL: DSCNN 예측의 풀 {cfg.DSCNN_POOL_FILE.name} 의 설정이 지금의 config 와 다르다 — --overwrite 로 다시 만들 것")
        if meta.get("hdf5_stamps") != hdf5_stamps():
            raise RuntimeError("FATAL: DSCNN 예측의 풀을 만든 뒤에 HDF5 가 바뀌었다 — --overwrite 로 다시 만들 것")
        st = np.load(cfg.DSCNN_POOL_STATS)
        mm = np.load(cfg.DSCNN_POOL_FILE, mmap_mode="r")
        if mm.shape != (meta["n"], cfg.MAP_SIZE, cfg.MAP_SIZE) or len(st["layer"]) != meta["n"]:
            raise RuntimeError(f"FATAL: DSCNN 예측의 풀의 모양이 다르다: {mm.shape}")
        sel = np.flatnonzero(np.isin(st["build"], builds))
        if limit:
            sel = sel[np.linspace(0, len(sel) - 1, min(limit, len(sel))).round().astype(int)]
        contiguous = len(sel) > 0 and int(sel[-1] - sel[0]) + 1 == len(sel)
        packed = np.array(mm[sel[0]:sel[-1] + 1]) if contiguous else np.ascontiguousarray(mm[sel])
        off = [k for k, a in enumerate(cfg.GEN_ABBRS) if a not in classes and cfg.GEN_CLASSES[k] in cfg.DSCNN_MAPPED]
        if off:                                                     # 받아들이지 않는 결함의 칸을 "결함 없음" 으로 — 표 하나로 바꾼다
            lut = np.arange(256, dtype=np.uint8)
            for k in off:
                lut[(lut & cfg.P_CLS_MASK) == k + 1] &= ~np.uint8(cfg.P_CLS_MASK)
            packed = lut[packed]
        px = st["px"][sel]
        keep_col = np.array([a in classes for a in cfg.GEN_ABBRS])
        self.classes, self.builds = classes, builds
        self.packed = packed
        self.cells = st["cells"][sel] * keep_col[None]              # (N, 8) 줄인 뒤의 칸 수 (받아들이는 결함만)
        self.layers = [{"data": "dscnn", "id": f"{b}_{int(li):04d}", "key": f"ORNL-{b}/{int(li):07d}", "source": str(b), "build": str(b), "layer": int(li),
                        "px": {a: (float(p[k]) if keep_col[k] else 0.0) for k, a in enumerate(cfg.GEN_ABBRS)},
                        "px_all": {a: float(p[k]) for k, a in enumerate(cfg.GEN_ABBRS)}}
                       for b, li, p in zip(st["build"][sel], st["layer"][sel], px)]
        self.pool_n = int(meta["n"])
        if log is not None:
            by = {b: int((st["build"][sel] == b).sum()) for b in builds}
            log.info(f"DSCNN 예측의 풀: 학습 {len(self.layers):,} 층 (" + " · ".join(f"{b} {n:,}" for b, n in by.items()) + f")  "
                     f"[빌드 {'+'.join(builds)}, 받는 결함 {'·'.join(classes) or '없음'}, 풀 전체 {self.pool_n:,} 층]")

    def stats(self) -> dict:
        n = len(self.layers)
        return {"layers": n, "builds": list(self.builds), "classes": list(self.classes),
                "by_build": {b: sum(1 for m in self.layers if m["build"] == b) for b in self.builds},
                "with": {a: int((self.cells[:, k] >= cfg.MIN_SWITCH_CELLS).sum()) for k, a in enumerate(cfg.GEN_ABBRS)},      # 그 결함이 스위치를 켤 만큼 있는 층
                "cell_share_pct": {a: round(float(self.cells[:, k].sum() / max(n * cfg.MAP_SIZE ** 2, 1) * 100), 4) for k, a in enumerate(cfg.GEN_ABBRS)}}


def main():
    ap = argparse.ArgumentParser(description="결함 맵 모델 (DSCNN 예측 → 사람 GT) — 1 단계의 자료: ORNL 다섯 빌드의 DSCNN 예측을 모든 층 읽어 풀로 만든다 (CPU)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    build_pool(args.workers, args.overwrite)
    print(f"[label-pretrain] 학습의 기본 (빌드 {'+'.join(cfg.DSCNN_BUILDS_DEFAULT)}): {json.dumps(DscnnPool().stats(), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
