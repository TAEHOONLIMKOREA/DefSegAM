"""ORNL 빌드의 DSCNN 예측 가운데 Super-Elevation 이 나온 층 — 학습 자료에 더하는 셋째 출처 (PLAN_LABELMAP_C8 §2.4).

`experiments/generators/gen_label/only_se_rs/data/dscnn_se.py` 를 복사한 것이다 — **층을 고르는 규칙과 고른 목록 (44 층) 이 그쪽과 같다** (2026-12-03 사용자: "사람 GT + ORNL 의 DSCNN 결과 일부").
달라진 것은 읽은 라벨을 쓰는 법이다: 그쪽은 RS · SE 만 썼고, 여기서는 12-class 를 `pbf-2026.11` 로 옮겨 (`to_new` — config 의 `ORNL12_TO_NEW`)
대응되는 결함을 전부 풀에 넣는다 (학습에 무엇을 쓸지는 `--dscnn-classes` 로 고른다).

ORNL 이 배포한 DSCNN 예측 (HDF5 의 `slices/segmentation_results`, 12-class) 을 B2 – B5 에서 훑어 SE 가 나온 층만 고른다.
**DSCNN 예측은 사람이 칠한 것이 아니라 모델의 출력이다.** 이 층들에는 CAD 가 있다 — 부품 배치는 라벨에서 뽑지 않고 CAD (`slices/part_ids > 0`) 를 그대로 쓴다.

고르는 규칙
    빌드     config 의 DSCNN_BUILDS (B2 – B5. B1 은 저장소의 비교용 빌드라 넣지 않는다)
    라벨     12 장의 마스크를 번호 순서대로 덮어쓴 것 (큰 번호가 이긴다 — v4 – v6 · v9 와 같은 규칙). 어느 마스크도 없는 화소는 라벨 없음
    SE 의 양  그 층의 SE 화소가 DSCNN_SE_MIN_PX 이상 (1036² 로 환산한 수)
    부품     SE 화소의 DSCNN_SE_ON_PART_MIN (절반) 이상이 CAD 의 부품 위에 놓인 층만 — 초반 층 몇 장은 판의 모서리를 SE 라 했다

고른 목록은 `splits/dscnn_se_v1.json` 에 적어 둔다 (저장소에 넣는 파일 — 라벨 풀이 이 목록의 층만 HDF5 에서 읽는다).

다시 훑기 (CPU, 약 1분 반 — 규칙을 바꿨을 때만):
    python -m DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.dscnn_se [--workers 4]        # compose 의 scan phase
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
from .. import config_labelmap_c8 as cfg

_SEG = "slices/segmentation_results"
_CAD = "slices/part_ids"
N_ORNL = len(ORNL_CLASS_NAMES)

# ORNL 12-class → pbf-2026.11 의 표. 마지막 칸은 라벨 없음 (−1 로 찾으면 이 칸이 나온다)
_TO_NEW = np.full(N_ORNL + 1, cfg.IGNORE_INDEX, np.int8)
for _k, _v in cfg.ORNL12_TO_NEW.items():
    _TO_NEW[_k] = _v


def to_new(lab12: np.ndarray) -> np.ndarray:
    """DSCNN 라벨 (ORNL 12-class, 라벨 없음 −1) → pbf-2026.11 의 번호 (대응이 없는 클래스 · 라벨 없음 = −1)."""
    return _TO_NEW[lab12]


def hdf5_path(build: str) -> Path:
    return ORNL_HDF5_DIR / ORNL_BUILD_FILES[build]


def list_settings() -> dict:
    return {"builds": list(cfg.DSCNN_BUILDS), "se_min_px": cfg.DSCNN_SE_MIN_PX, "px_grid": cfg.OUT_SIZE, "se_on_part_min": cfg.DSCNN_SE_ON_PART_MIN,
            "se_class": cfg.DSCNN_SE, "rs_class": cfg.DSCNN_RS, "label_rule": "larger class id overwrites"}


def read_layer(build: str, layer: int) -> tuple[np.ndarray, np.ndarray]:
    """→ (CAD 의 부품 자리 bool, DSCNN 라벨 int8 — ORNL 12-class, 라벨 없음 −1). 원본 해상도."""
    with h5py.File(hdf5_path(build), "r") as f:
        cad = np.asarray(f[_CAD][layer]) > 0
        seg = f[_SEG]
        lab = np.full(cad.shape, cfg.IGNORE_INDEX, np.int8)
        for c in range(N_ORNL):                       # 큰 번호가 덮어쓴다
            lab[np.asarray(seg[str(c)][layer]).astype(bool)] = c
    return cad, lab


def _scan_build(build: str) -> dict:
    path = hdf5_path(build)
    if not path.is_file():
        raise FileNotFoundError(f"FATAL: {path} 없음 — ORNL HDF5")
    picked, off_part = [], []
    with h5py.File(path, "r") as f:
        seg = f[_SEG]
        se = seg[str(cfg.DSCNN_SE)]
        n, h, w = se.shape
        scale = (h * w) / float(cfg.OUT_SIZE ** 2)    # 원본 화소 수 → 1036² 로 환산한 수
        thr = cfg.DSCNN_SE_MIN_PX * scale
        raw = np.zeros(n, np.int64)
        step = se.chunks[0] if se.chunks else 64
        for s in range(0, n, step):                   # 압축 덩이의 두께대로 읽는다
            blk = np.asarray(se[s:s + step])
            raw[s:s + blk.shape[0]] = blk.reshape(blk.shape[0], -1).sum(axis=1)
        for li in np.flatnonzero(raw >= thr):
            li = int(li)
            m = np.asarray(se[li]).astype(bool)
            for c in range(cfg.DSCNN_SE + 1, N_ORNL):  # SE 를 덮어쓰는 클래스
                m &= ~np.asarray(seg[str(c)][li]).astype(bool)
            se_px = int(m.sum())
            if se_px < thr:
                continue
            cad = np.asarray(f[_CAD][li]) > 0
            row = {"build": build, "layer": li, "se_px": round(se_px / scale, 1),
                   "se_on_part": round(float((m & cad).sum() / max(se_px, 1)), 3), "part_frac": round(float(cad.mean()), 4)}
            (picked if row["se_on_part"] >= cfg.DSCNN_SE_ON_PART_MIN else off_part).append(row)
    return {"build": build, "layers": int(n), "shape": [int(h), int(w)], "with_any_se": int((raw > 0).sum()),
            "picked": picked, "off_part": off_part}


def scan(workers: int = 4, log=print) -> dict:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, len(cfg.DSCNN_BUILDS))) as ex:
        res = list(ex.map(_scan_build, cfg.DSCNN_BUILDS))
    layers = [p for r in res for p in r["picked"]]
    out = {
        "name": cfg.DSCNN_LIST_FILE.stem,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600)),
        "description": "ORNL 빌드의 DSCNN 예측 (HDF5 의 slices/segmentation_results) 가운데 Super-Elevation 이 나온 층 — 결함 맵 모델의 학습 자료에 더한다 "
                       "(2026-12-02 사용자 결정). se_px 는 1036² 로 환산한 SE 화소 수, se_on_part 는 그 가운데 CAD 의 부품 위에 놓인 비율.",
        "settings": list_settings(),
        "scanned": {r["build"]: {"layers": r["layers"], "shape": r["shape"], "with_any_se": r["with_any_se"],
                                 "picked": len(r["picked"]), "off_part": len(r["off_part"])} for r in res},
        "n": len(layers),
        "layers": layers,
        "off_part": [p for r in res for p in r["off_part"]],      # SE 가 부품 밖에 놓여 뺀 층
    }
    cfg.DSCNN_LIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    cfg.DSCNN_LIST_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in res:
        log(f"[labelmap-c8] {r['build']}: {r['layers']:,} 층 가운데 SE 가 한 화소라도 있는 층 {r['with_any_se']:,} · 고른 층 {len(r['picked'])}"
            + (f" · SE 가 부품 밖이라 뺀 층 {len(r['off_part'])}" if r["off_part"] else ""))
    log(f"[labelmap-c8] DSCNN 예측의 SE 층: {len(layers)} 층 (SE ≥ {cfg.DSCNN_SE_MIN_PX} px @ {cfg.OUT_SIZE}², 그 {cfg.DSCNN_SE_ON_PART_MIN:.0%} 이상이 부품 위) "
        f"→ {cfg.DSCNN_LIST_FILE}  ({time.time() - t0:.0f}초)")
    return out


def load_list() -> list[dict]:
    """고른 층의 목록. 규칙이 config 와 다르면 멈춘다."""
    if not cfg.DSCNN_LIST_FILE.is_file():
        raise FileNotFoundError(f"FATAL: {cfg.DSCNN_LIST_FILE} 없음 — python -m DefSeg_AM.experiments.generators.gen_label.all_8_defects.data.dscnn_se 로 만든다 (compose 의 scan phase)")
    spec = json.loads(cfg.DSCNN_LIST_FILE.read_text(encoding="utf-8"))
    if spec.get("settings") != list_settings():
        raise RuntimeError(f"FATAL: {cfg.DSCNN_LIST_FILE.name} 을 만든 규칙이 지금의 config 와 다르다 — scan 을 다시 돌릴 것")
    return spec["layers"]


def list_stamp() -> str:
    """목록이 바뀌었는지 알아보는 표."""
    if not cfg.DSCNN_LIST_FILE.is_file():
        return ""
    spec = json.loads(cfg.DSCNN_LIST_FILE.read_text(encoding="utf-8"))
    return f"{spec.get('created', '')}/{spec.get('n', 0)}"


def main():
    ap = argparse.ArgumentParser(description="결함 맵 모델 (8 클래스판) — ORNL 빌드의 DSCNN 예측에서 SE 가 나온 층을 고른다 (CPU)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    scan(args.workers)


if __name__ == "__main__":
    main()
