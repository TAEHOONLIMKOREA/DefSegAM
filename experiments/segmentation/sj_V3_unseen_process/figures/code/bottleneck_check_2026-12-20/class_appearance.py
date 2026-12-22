"""sj_V3 — 결함 클래스가 사진에서 **그 공정의 정상에 견줘 얼마나 다르게 보이는가** (2026-12-20, CPU — 사진과 라벨만 읽는다).

본 적 없는 공정에서 OM 은 Printed 로, IS 와 PS 는 서로로 읽힌다 (error_budget.md). 그 클래스들이 사진에서 공정마다 같은 방식으로 보이는지를 센다:
레이어마다 클래스의 화소 밝기 (중앙값 — 용융 직후 사진 · 도포 직후 사진) 에서 **같은 레이어의 기준 정상 클래스** 의 밝기를 뺀다.

    OM − Printed (부품 위의 결함)     SE − Printed      IS − Powder · PS − Powder · RS − Powder · SP − Powder (분말 위의 결함)

공정마다 그 차이의 부호 · 크기가 같으면 모델이 옮겨 갈 수 있는 단서이고, 공정마다 다르면 밝기로는 그 클래스를 정할 수 없다는 뜻이다.
기준선 J 의 fold 0 의 학습 · 검증 공정을 나눠 적고, 검증 레이어에는 J 의 그 클래스 재현율 (gap_check.json 의 레이어별 혼동 행렬) 을 붙인다.

  cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/class_appearance.py
내는 것 (이 폴더): class_appearance.json · class_appearance.md
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

HERE = Path(__file__).resolve().parent
GAP = HERE.parent / "gap_check_2026-12-19" / "gap_check.json"
ABBR = ["Powder", "Printed", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
REF = {"IS": 0, "PS": 0, "RS": 0, "RH": 0, "SE": 1, "SP": 0, "OM": 1, "DB": 0}      # 견줄 정상 클래스
MIN_PX = 200


def main():
    gap = json.loads(GAP.read_text())["data"]["hbnu"]["layers"]
    rows = []
    for s in data_samples("hbnu"):
        i0, i1, gt = load_sample_native(s)
        rec = {"key": s.key, "group": s.group, "split": gap[s.key]["split"], "px": {}, "med0": {}, "med1": {}}
        for c in range(10):
            m = gt == c
            n = int(m.sum())
            rec["px"][ABBR[c]] = n
            if n >= MIN_PX:
                rec["med0"][ABBR[c]] = float(np.median(i0[m])); rec["med1"][ABBR[c]] = float(np.median(i1[m]))
        cm = np.array(gap[s.key]["cm"])
        rec["recall"] = {ABBR[c]: float(cm[c, c] / cm[c].sum()) for c in range(2, 10) if cm[c].sum() >= MIN_PX}
        rec["called_ref"] = {ABBR[c]: float(cm[c, REF[ABBR[c]]] / cm[c].sum()) for c in range(2, 10) if cm[c].sum() >= MIN_PX}
        rows.append(rec)

    out = {"n_layers": len(rows), "classes": {}}
    md = ["# 결함 클래스가 그 공정의 정상에 견줘 어떻게 보이는가 — HBNU 199 레이어 (2026-12-20)", "",
          "레이어마다 `클래스의 밝기 중앙값 − 같은 레이어의 기준 정상 클래스의 밝기 중앙값` (0 – 255 단계). 공정마다 그 레이어들의 평균을 낸 뒤 공정들의 분포를 적는다.",
          "학습 · 검증은 기준선 J 의 fold 0. 스크립트 `class_appearance.py`.", "",
          "| 클래스 − 기준 | 사진 | 학습 공정: 중앙값 (10 – 90%) · 부호가 + 인 공정 | 검증 공정: 중앙값 (10 – 90%) · 부호가 + 인 공정 |", "|---|---|---|---|"]
    for a, ref in REF.items():
        per = {"fit": defaultdict(lambda: {"d0": [], "d1": []}), "val": defaultdict(lambda: {"d0": [], "d1": []})}
        for r in rows:
            if a in r["med0"] and ABBR[ref] in r["med0"]:
                g = per[r["split"]][r["group"]]
                g["d0"].append(r["med0"][a] - r["med0"][ABBR[ref]]); g["d1"].append(r["med1"][a] - r["med1"][ABBR[ref]])
        rec = {}
        for sp in ("fit", "val"):
            rec[sp] = {g: {"d0": float(np.mean(v["d0"])), "d1": float(np.mean(v["d1"])), "n_layers": len(v["d0"])} for g, v in per[sp].items()}
        out["classes"][a] = {"ref": ABBR[ref], **rec}
        for j, photo in ((0, "용융 직후"), (1, "도포 직후")):
            cells = []
            for sp in ("fit", "val"):
                v = np.array([x[f"d{j}"] for x in rec[sp].values()])
                cells.append("–" if len(v) == 0 else f"{np.median(v):+.0f} ({np.percentile(v, 10):+.0f} – {np.percentile(v, 90):+.0f}) · {int((v > 0).sum())} / {len(v)}")
            md.append(f"| {a} − {ABBR[ref]} | {photo} | {cells[0]} | {cells[1]} |")

    # OM 을 따로: 검증 레이어마다의 밝기 차와 J 의 재현율
    md += ["", "## OM — 검증 레이어마다 (기준선 J 가 그 OM 화소를 무엇이라 했는가)", "",
           "| 레이어 | OM 화소 | OM − Printed (용융 직후 · 도포 직후) | Printed 의 밝기 (용융 직후) | J 의 재현율 | Printed 라 한 몫 |", "|---|---|---|---|---|---|"]
    om_rows = [r for r in rows if r["split"] == "val" and "OM" in r["med0"] and "Printed" in r["med0"]]
    for r in sorted(om_rows, key=lambda r: -r["px"]["OM"]):
        md.append(f"| {r['key']} | {r['px']['OM']:,} | {r['med0']['OM'] - r['med0']['Printed']:+.0f} · {r['med1']['OM'] - r['med1']['Printed']:+.0f} | "
                  f"{r['med0']['Printed']:.0f} | {r['recall'].get('OM', float('nan')):.2f} | {r['called_ref'].get('OM', float('nan')):.2f} |")
    fit_om = [r for r in rows if r["split"] == "fit" and "OM" in r["med0"] and "Printed" in r["med0"]]
    d0f = np.array([r["med0"]["OM"] - r["med0"]["Printed"] for r in fit_om]); d0v = np.array([r["med0"]["OM"] - r["med0"]["Printed"] for r in om_rows])
    md += ["", f"학습 레이어 {len(fit_om)} 장의 OM − Printed (용융 직후): 중앙값 {np.median(d0f):+.0f}, 음수 (OM 이 더 어둡다) 인 레이어 {int((d0f < 0).sum())} 장 · 양수 {int((d0f > 0).sum())} 장. "
               f"검증 레이어 {len(om_rows)} 장: 중앙값 {np.median(d0v):+.0f}, 음수 {int((d0v < 0).sum())} · 양수 {int((d0v > 0).sum())}.", ""]
    out["om_val_layers"] = [{"key": r["key"], "om_px": r["px"]["OM"], "d0": r["med0"]["OM"] - r["med0"]["Printed"], "d1": r["med1"]["OM"] - r["med1"]["Printed"],
                             "recall": r["recall"].get("OM"), "called_printed": r["called_ref"].get("OM")} for r in om_rows]
    out["om_fit_d0"] = d0f.tolist()
    out["layers"] = rows
    (HERE / "class_appearance.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (HERE / "class_appearance.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
