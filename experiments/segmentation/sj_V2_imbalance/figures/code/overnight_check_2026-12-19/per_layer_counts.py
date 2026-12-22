"""SoMA 가 오른 것이 몇 장의 일인가 — 검증 레이어마다 센다 (2026-12-19, CPU 1초).

`figures/soma_vs_control_2026-12-19/per_layer.json` (그 폴더의 스크립트가 쓴 것 — 레이어 한 장의 결함 mIoU, 네 모델) 을 읽어
SoMA (두 실행의 평균) − 대조군 (두 seed 의 평균) 이 오른 장 · 내린 장을 세고, 대조군의 seed 만 바꾼 차이와 견준다.
결과는 이 폴더의 per_layer_counts.md. 레이어 한 장의 결함 mIoU = 그 장에 정답이 있는 결함 클래스만 평균한 값 (데이터 전체의 mIoU 와 다르다).

  cd /home/taehoon/DefSeg_AM && venv/bin/python experiments/segmentation/sj_V2_imbalance/figures/code/overnight_check_2026-12-19/per_layer_counts.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "soma_vs_control_2026-12-19" / "per_layer.json"
RUNS = ("ctl42", "ctl43", "soma", "somatv")
NAME = {"legacy": "기존 GT 검증 22 장", "hbnu": "HBNU 검증 43 장"}

d = json.loads(SRC.read_text(encoding="utf-8"))
L = ["# SoMA 가 오른 것이 몇 장의 일인가 — 검증 레이어마다 (2026-12-19)", "",
     "레이어 한 장의 결함 mIoU (그 장에 정답이 있는 결함 클래스만 평균) 로 센다. SoMA = 두 실행 (가중 CE · CE + Tversky) 의 평균, 대조군 = 두 seed 의 평균.",
     "값이 없는 장 (결함의 정답이 없는 장) 은 뺐다. 문턱 0.02 는 레이어 한 장에는 작은 값이다 — 대조군의 seed 만 바꿔도 한 장이 평균 0.03 – 0.05 움직인다 (아래 '|차이| 의 평균').", ""]
out = {}
for ds in ("legacy", "hbnu"):
    ks = list(d[ds])
    arr = np.array([[np.nan if d[ds][k]["miou"][n] is None else d[ds][k]["miou"][n] for n in RUNS] for k in ks], dtype=float)
    ok = ~np.isnan(arr).any(1)
    kk = np.array(ks)[ok]
    a = arr[ok]
    gain = a[:, 2:].mean(1) - a[:, :2].mean(1)
    seed = a[:, 1] - a[:, 0]

    def row(name, g):
        return (f"| {name} | {len(g)} | {int((g > 0).sum())} · {int((g < 0).sum())} | {int((g > 0.02).sum())} · {int((g < -0.02).sum())} | "
                f"{g.mean():+.3f} | {np.median(g):+.3f} | {np.abs(g).mean():.3f} |")

    L += [f"## {NAME[ds]}", "", "| 견준 것 | 장 | 오른 · 내린 장 | +0.02 넘게 · −0.02 넘게 | 차이의 평균 | 중앙값 | \\|차이\\| 의 평균 |", "|---|---|---|---|---|---|---|",
          row("SoMA − 대조군", gain), row("대조군 seed 43 − seed 42 (흔들림)", seed)]
    out[ds] = {"n": int(ok.sum()), "up": int((gain > 0).sum()), "down": int((gain < 0).sum()), "mean": float(gain.mean()), "seed_mean": float(seed.mean()),
               "seed_up": int((seed > 0).sum()), "seed_down": int((seed < 0).sum())}
    if ds == "legacy":
        m = np.array(["v2021_LPBF" not in k for k in kk])
        L += [row("SoMA − 대조군, 소스 v2021_LPBF 의 4 장을 빼고", gain[m])]
        out[ds]["no_lpbf"] = {"n": int(m.sum()), "up": int((gain[m] > 0).sum()), "down": int((gain[m] < 0).sum()), "mean": float(gain[m].mean())}
    L += ["", "가장 많이 오른 다섯 장: " + " · ".join(f"`{kk[i]}` {gain[i]:+.2f}" for i in np.argsort(-gain)[:5]),
          "가장 많이 내린 세 장: " + " · ".join(f"`{kk[i]}` {gain[i]:+.2f}" for i in np.argsort(gain)[:3]), ""]
(HERE / "per_layer_counts.md").write_text("\n".join(L), encoding="utf-8")
(HERE / "per_layer_counts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n".join(L))
