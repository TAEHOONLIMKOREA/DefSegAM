"""DSCNN 예측의 SE 층 44 개에 든 클래스 (ORNL 12-class, 1036² 로 환산한 화소) 와 CAD 부품 위에 놓인 비율."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from DefSeg_AM.common.config import ORNL_CLASS_NAMES
from DefSeg_AM.gen_labelmap.data import dscnn_se


def one(row):
    cad, lab = dscnn_se.read_layer(row["build"], int(row["layer"]))
    scale = (max(lab.shape) / 1036.0) ** 2
    px = np.array([(lab == c).sum() for c in range(12)]) / scale
    on = np.array([((lab == c) & cad).sum() for c in range(12)]) / scale
    return px, on, float((lab == -1).mean())


def main():
    rows = dscnn_se.load_list()
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(one, rows))
    px = np.stack([r[0] for r in res])
    on = np.stack([r[1] for r in res])
    print(f"layers {len(rows)}  unlabeled share mean {np.mean([r[2] for r in res]):.4f}")
    print("class | layers >=30px | median px in those layers | max px | share of all px | on CAD part")
    for c in range(12):
        have = px[:, c] >= 30
        med = np.median(px[have, c]) if have.any() else 0
        print(f"{c:2d} {ORNL_CLASS_NAMES[c]:22s} | {int(have.sum()):2d} | {med:9.0f} | {px[:, c].max():9.0f} | {px[:, c].sum() / (len(rows) * 1036 ** 2) * 100:6.3f}% | {on[:, c].sum() / max(px[:, c].sum(), 1e-9):.2f}")


if __name__ == "__main__":
    main()
