"""ORNL 5 빌드의 DSCNN 라벨 (v1 캐시, 1036²) 에 클래스가 얼마나 있나 — 빌드별 화소 비율, 그 클래스가 있는 층 수."""
import json, sys
from multiprocessing import Pool
import numpy as np
ROOT = "/home/taehoon/3DP_VPPM/DefSeg_AM/cache/resized_sz1036"
NAMES = ["Powder","Printed","Recoater Hopping","Recoater Streaking","Incomplete Spreading","Swelling","Debris","Super-Elevation","Spatter","Misprint","Over Melting","Under Melting"]
MIN_PX = 100
def one(b):
    lab = np.load(f"{ROOT}/{b}/label.npy", mmap_mode="r")
    n = lab.shape[0]
    tot = np.zeros(13, np.int64); has = np.zeros(13, np.int64); per = np.zeros((n, 13), np.int64)
    for i in range(n):
        c = np.bincount(np.asarray(lab[i]).ravel().astype(np.int64) + 1, minlength=13)
        per[i] = c; tot += c; has += (c >= MIN_PX)
    ncls = ((per[:, [3,4,5,6,7,8,9,11]] >= MIN_PX).sum(1))   # RH RS IS Swelling Debris SE Spatter OM (라벨 +1 자리)
    return b, n, tot.tolist(), has.tolist(), np.bincount(ncls, minlength=9).tolist()
if __name__ == "__main__":
    with Pool(5) as p:
        res = p.map(one, ["B1","B2","B3","B4","B5"])
    out = {}
    print("| 클래스 | " + " | ".join(f"{b} 화소 % (층)" for b, *_ in res) + " | 전체 화소 % | 있는 층 / 전체 |")
    print("|---|" + "---:|" * (len(res) + 2))
    T = np.sum([r[2] for r in res], axis=0); H = np.sum([r[3] for r in res], axis=0); N = sum(r[1] for r in res)
    for k in range(13):
        name = "(라벨 없음)" if k == 0 else NAMES[k - 1]
        cells = [f"{100 * r[2][k] / sum(r[2]):.4f} ({r[3][k]:,})" for r in res]
        print(f"| {name} | " + " | ".join(cells) + f" | {100 * T[k] / T.sum():.4f} | {H[k]:,} / {N:,} |")
    print("결함 종류 수별 층:", {b: d for b, _, _, _, d in res})
    json.dump({b: {"layers": n, "px": t, "layers_with": h, "n_defect_types": d} for b, n, t, h, d in res}, open(sys.argv[1], "w"))
