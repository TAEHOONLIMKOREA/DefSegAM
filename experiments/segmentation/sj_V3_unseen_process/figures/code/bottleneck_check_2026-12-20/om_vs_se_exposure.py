"""sj_V3 — OM 이라 칠한 화소가 **도포 직후 사진에서 드러나 있는가** (= 분류 체계의 SE 의 모습인가) (2026-12-20, CPU — 사진 · 라벨 · 저장해 둔 혼동 행렬).

om_sheet_val.png: PR-2-1367 · 1369 의 OM 정답은 부품 한쪽 모서리의 띠이고, 그 띠는 도포 직후 사진에서 밝게 드러나 있으며, 기준선 J 는 그 자리를 SE 라 한다.
숫자로 센다 — 레이어마다:

    드러남 = 도포 직후 사진의 밝기 − 그 레이어의 Powder 화소의 중앙값 (도포 직후)
    "드러난 화소" = 드러남 > max(15, 3 × Powder 화소의 흩어짐 (1.4826 × MAD))
    클래스마다 드러난 화소의 몫: OM · SE · Printed

SE 는 정의대로면 드러나 있어야 하고 (몫이 높다) OM 은 분말에 덮여 있어야 한다 (몫이 낮다 — Printed 와 비슷). OM 의 몫이 SE 만큼 높은 공정은 "SE 의 모습을 OM 으로 칠한" 공정이다.
거기에 기준선 J 가 그 레이어의 OM 화소를 무엇이라 했는지 (gap_check.json) 를 붙인다.

  cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/om_vs_se_exposure.py
내는 것 (이 폴더): om_vs_se_exposure.json · om_vs_se_exposure.md
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

HERE = Path(__file__).resolve().parent
GAP = HERE.parent / "gap_check_2026-12-19" / "gap_check.json"
POW, PRT, SE, SP, OM = 0, 1, 6, 7, 8
MIN_PX = 200


def main():
    gap = json.loads(GAP.read_text())["data"]["hbnu"]["layers"]
    rows = []
    for s in data_samples("hbnu"):
        i0, i1, gt = load_sample_native(s)
        if (gt == POW).sum() < 1000:
            continue
        x1 = i1.astype(np.float32)
        p = x1[gt == POW]
        med = float(np.median(p)); mad = float(np.median(np.abs(p - med))) * 1.4826
        thr = max(15.0, 3.0 * mad)
        exposed = (x1 - med) > thr
        rec = {"key": s.key, "group": s.group, "split": gap[s.key]["split"], "powder_med": med, "thr": thr, "px": {}, "exposed": {}}
        for name, c in (("OM", OM), ("SE", SE), ("Printed", PRT)):
            m = gt == c
            n = int(m.sum()); rec["px"][name] = n
            if n >= MIN_PX:
                rec["exposed"][name] = float(exposed[m].mean())
        cm = np.array(gap[s.key]["cm"])
        if cm[OM].sum() >= MIN_PX:
            rec["j_om_as"] = {k: float(cm[OM, c] / cm[OM].sum()) for k, c in (("OM", OM), ("SE", SE), ("Printed", PRT), ("SP", SP), ("Powder", POW))}
        rows.append(rec)

    def pooled(rs, name):
        num = sum(r["exposed"][name] * r["px"][name] for r in rs if name in r["exposed"])
        den = sum(r["px"][name] for r in rs if name in r["exposed"])
        return num / den if den else None

    f2 = lambda v: "—" if v is None else f"{v:.2f}"
    out = {"rows": rows, "splits": {}}
    md = ["# OM 이라 칠한 화소가 도포 직후 사진에서 드러나 있는가 — HBNU 199 레이어 (2026-12-20)", "",
          "드러난 화소 = 도포 직후 사진에서 그 레이어의 분말 중앙값보다 max(15, 3 × 분말의 흩어짐) 넘게 밝은 화소. 스크립트 `om_vs_se_exposure.py`.", "",
          "## 클래스마다 드러난 화소의 몫 (화소를 합쳐서)", "", "| | OM | SE | Printed |", "|---|---|---|---|"]
    for sp, title in (("fit", "학습 레이어 156 장"), ("val", "검증 레이어 43 장 (본 적 없는 공정)")):
        rs = [r for r in rows if r["split"] == sp]
        v = {n: pooled(rs, n) for n in ("OM", "SE", "Printed")}
        out["splits"][sp] = v
        md.append(f"| {title} | {f2(v['OM'])} | {f2(v['SE'])} | {f2(v['Printed'])} |")

    md += ["", "## OM 이 있는 공정마다 — OM 화소 가운데 드러난 몫 (레이어들을 합쳐서)", "",
           "드러난 몫이 0.3 이상인 공정을 \"SE 의 모습을 OM 으로 칠한 공정\" 으로 센다 (문턱 0.3 은 여기서 정한 값).", ""]
    proc = defaultdict(list)
    for r in rows:
        if "OM" in r["exposed"]:
            proc[(r["split"], r["group"])].append(r)
    summ = {}
    for sp in ("fit", "val"):
        ps = [(g, rs) for (s2, g), rs in proc.items() if s2 == sp]
        hi = [(g, rs) for g, rs in ps if pooled(rs, "OM") >= 0.3]
        om_px = sum(r["px"]["OM"] for _, rs in ps for r in rs)
        hi_px = sum(r["px"]["OM"] for _, rs in hi for r in rs)
        summ[sp] = {"n_proc": len(ps), "n_proc_exposed": len(hi), "om_px": om_px, "om_px_in_exposed_proc": hi_px,
                    "n_layers": sum(len(rs) for _, rs in ps), "n_layers_exposed": sum(len(rs) for _, rs in hi)}
    out["process_summary"] = summ
    md += ["| | OM 이 있는 공정 (레이어) | 그 가운데 드러난 몫 ≥ 0.3 인 공정 (레이어) | OM 화소 가운데 그런 공정의 몫 |", "|---|---|---|---|"]
    for sp, title in (("fit", "학습"), ("val", "검증 (본 적 없는 공정)")):
        s_ = summ[sp]
        md.append(f"| {title} | {s_['n_proc']} ({s_['n_layers']}) | {s_['n_proc_exposed']} ({s_['n_layers_exposed']}) | {s_['om_px_in_exposed_proc'] / max(1, s_['om_px']):.0%} |")

    md += ["", "## 검증 레이어마다 — 기준선 J 가 OM 화소를 무엇이라 했는가", "",
           "| 레이어 | OM 화소 | OM 가운데 드러난 몫 | 그 레이어의 SE 가운데 드러난 몫 | J: OM | J: SE | J: Printed | J: SP | J: Powder |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted([r for r in rows if r["split"] == "val" and "OM" in r["exposed"]], key=lambda r: -r["exposed"]["OM"]):
        j = r.get("j_om_as", {})
        md.append(f"| {r['key']} | {r['px']['OM']:,} | {r['exposed']['OM']:.2f} | {f2(r['exposed'].get('SE'))} | " + " | ".join(f2(j.get(k)) for k in ("OM", "SE", "Printed", "SP", "Powder")) + " |")
    # 드러난 OM 레이어와 아닌 레이어에서 J 가 SE 라 한 몫
    val = [r for r in rows if r["split"] == "val" and "j_om_as" in r]
    for name, sel in (("드러난 몫 ≥ 0.3", [r for r in val if r["exposed"]["OM"] >= 0.3]), ("드러난 몫 < 0.3", [r for r in val if r["exposed"]["OM"] < 0.3])):
        n = sum(r["px"]["OM"] for r in sel)
        agg = {k: sum(r["j_om_as"][k] * r["px"]["OM"] for r in sel) / max(1, n) for k in ("OM", "SE", "Printed", "SP", "Powder")}
        out.setdefault("val_by_exposure", {})[name] = {"n_layers": len(sel), "om_px": n, "j_om_as": agg}
        md.append(f"| **{name} — {len(sel)} 장을 합쳐** | {n:,} | | | " + " | ".join(f"**{agg[k]:.2f}**" for k in ("OM", "SE", "Printed", "SP", "Powder")) + " |")
    (HERE / "om_vs_se_exposure.json").write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "om_vs_se_exposure.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
