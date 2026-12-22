"""HBNU 사람 GT 에서 IS 와 PS 가 한 공정 안에서 어떻게 칠해져 있나 (2026-12-19) — 라벨만 읽는다 (CPU, 몇 초).

밤사이 실행의 HBNU 점수가 IS ↔ PS 의 뒤바뀜에 끌려다녀서 봤다: 한 공정의 층들이 어떤 층은 IS, 어떤 층은 PS 로 칠해져 있는가.
"큰 층" = 그 클래스가 20,000 화소 이상인 층. 결과는 이 폴더의 hbnu_is_ps_labels.md.

  cd /home/taehoon/DefSeg_AM && venv/bin/python experiments/segmentation/sj_V2_imbalance/figures/code/overnight_check_2026-12-19/hbnu_is_ps_labels.py
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
ROOT = REPO / "Data" / "HBNU" / "HBNU_Dataset_pbf-2026.11"
VAL = set(json.loads((REPO / "experiments/segmentation/v9_staged/splits/cv5_v1/hbnu_f0.json").read_text(encoding="utf-8"))["val"])
TH = 20000

rows = list(csv.DictReader(open(ROOT / "index.csv", encoding="utf-8-sig")))
per = {}
for r in rows:
    a = np.load(ROOT / "annotations" / f"{r['id']}.npy")
    per.setdefault(r["process_code"], []).append((int(r["layer"]), int((a == 2).sum()), int((a == 3).sum()), a.size, f"{r['process_code']}/{int(r['layer']):07d}"))
L = ["# HBNU 사람 GT — 한 공정 안에서의 IS 와 PS (2026-12-19)", "",
     f"라벨만 읽었다. 큰 층 = 그 클래스가 {TH:,} 화소 이상인 층. 몫은 그 층의 화소 전체에 대한 것이다. `검증` = v9 의 fold 0 의 검증 몫 (밤사이 실행이 채점한 43 장).", ""]
n_is = n_ps = 0
both = []
for p, x in sorted(per.items()):
    x.sort()
    a, b = [t for t in x if t[1] >= TH], [t for t in x if t[2] >= TH]
    n_is += len(a); n_ps += len(b)
    if a and b:
        both.append(p + (" (검증)" if any(t[4] in VAL for t in x) else " (학습)"))
        L += [f"## {p} — 층 {len(x)} 장 · IS 가 큰 층 {len(a)} · PS 가 큰 층 {len(b)}", "", "| 층 | IS | PS | 검증 |", "|---|---|---|---|"]
        L += [f"| {t[0]} | {t[1] / t[3] * 100:.1f}% | {t[2] / t[3] * 100:.1f}% | {'검증' if t[4] in VAL else ''} |" for t in x if t[1] >= TH or t[2] >= TH]
        L.append("")
L.insert(4, f"공정 {len(per)} 개 · IS 가 큰 층 {n_is} 장 · PS 가 큰 층 {n_ps} 장. **한 공정 안에 IS 가 큰 층과 PS 가 큰 층이 함께 있는 공정: {len(both)} 개** ({', '.join(both)}).\n")
(HERE / "hbnu_is_ps_labels.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[:8]))
