"""sj_V3 — OM (Over Melting) 은 **부품 단위의 속성인가** (2026-12-20, CPU — 사진과 라벨만 읽는다).

rule_checks.md: "부품의 중앙값보다 어두운 화소 = OM" 은 학습 레이어에서도 IoU 0.03 이다 — 화소 단위로는 OM 과 Printed 의 밝기가 겹친다.
그런데 class_appearance.md: 레이어 단위로는 OM 이 Printed 보다 어둡다 (검증 18 장 전부). 그 사이를 본다 — 부품 하나하나를 단위로:

    부품 = 정답이 Printed · OM · SE 인 화소의 연결 덩어리 (500 화소 이상)
    부품마다: OM 의 몫 (OM 화소 / 부품 화소) · 용융 직후 사진의 밝기 평균 · 결 (9 화소 상자 안 표준편차의 평균)
    그 레이어의 부품들 가운데서의 상대값: 밝기 − 부품들의 밝기 중앙값

물음 ① OM 은 부품을 통째로 덮는가 (몫이 0 아니면 1 에 몰리는가) ② "OM 이 대부분인 부품" 을 그 레이어의 다른 부품에 견준 밝기 · 결로 가릴 수 있는가 (AUROC — 0.5 = 못 가림 · 1 = 완전히 가림).
학습 · 검증은 기준선 J 의 fold 0.

  cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/bottleneck_check_2026-12-20/om_part_level.py
내는 것 (이 폴더): om_part_level.json · om_part_level.md
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples

HERE = Path(__file__).resolve().parent
GAP = HERE.parent / "gap_check_2026-12-19" / "gap_check.json"
PRT, SE, OM = 1, 6, 8
MIN_PART, MIN_OM = 500, 200


def auroc(score, y):
    """score 가 클수록 y = 1 이라는 뜻일 때의 AUROC (순위로)."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    r = ndi.rank_filter  # noqa: F841 — (쓰지 않는다)
    order = score.argsort(kind="mergesort")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):                       # 같은 값은 평균 순위
        m = score == v
        ranks[m] = ranks[m].mean()
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def local_std(x, k=9):
    m = ndi.uniform_filter(x, k); m2 = ndi.uniform_filter(x * x, k)
    return np.sqrt(np.clip(m2 - m * m, 0, None))


def main():
    gap = json.loads(GAP.read_text())["data"]["hbnu"]["layers"]
    layers = []
    for s in data_samples("hbnu"):
        i0, i1, gt = load_sample_native(s)
        if int((gt == OM).sum()) < MIN_OM:
            continue
        region = (gt == PRT) | (gt == OM) | (gt == SE)
        lab, n = ndi.label(region)
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        area = ndi.sum(region, lab, idx)
        keep = area >= MIN_PART
        x0 = i0.astype(np.float32)
        sd0 = local_std(x0)
        parts = {"area": area[keep], "om": ndi.sum(gt == OM, lab, idx)[keep] / area[keep],
                 "b0": ndi.mean(x0, lab, idx)[keep], "b1": ndi.mean(i1.astype(np.float32), lab, idx)[keep], "tex": ndi.mean(sd0, lab, idx)[keep]}
        if keep.sum() == 0:
            continue
        om_px = float((gt == OM).sum())
        in_parts = float((parts["om"] * parts["area"]).sum())
        layers.append({"key": s.key, "group": s.group, "split": gap[s.key]["split"], "om_px": om_px, "n_parts": int(keep.sum()),
                       "parts": {k: v.tolist() for k, v in parts.items()}, "om_px_in_parts": in_parts})
    out = {"n_layers": len(layers), "splits": {}}
    md = ["# OM 은 부품 단위의 속성인가 — HBNU 의 OM 이 있는 레이어 (2026-12-20)", "",
          "부품 = 정답이 Printed · OM · SE 인 화소의 연결 덩어리 (500 화소 이상). 학습 · 검증은 기준선 J 의 fold 0. 스크립트 `om_part_level.py`.", "",
          "| | 학습 레이어 | 검증 레이어 (본 적 없는 공정) |", "|---|---|---|"]
    rows = {}
    for sp in ("fit", "val"):
        L = [l for l in layers if l["split"] == sp]
        frac = np.concatenate([np.array(l["parts"]["om"]) for l in L])
        area = np.concatenate([np.array(l["parts"]["area"]) for l in L])
        ompx = frac * area
        tot = ompx.sum()
        share_whole = float(ompx[frac >= 0.8].sum() / tot)
        share_half = float(ompx[(frac >= 0.2) & (frac < 0.8)].sum() / tot)
        share_small = float(ompx[frac < 0.2].sum() / tot)
        # 레이어 안의 상대값으로 "OM 이 대부분인 부품 (몫 ≥ 0.5)" 을 가린다 — OM 부품과 아닌 부품이 둘 다 있는 레이어만
        rel_b0, rel_b1, rel_tex, y, n_mixed = [], [], [], [], 0
        per_layer_auc = []
        for l in L:
            f = np.array(l["parts"]["om"]); yy = f >= 0.5
            if yy.sum() == 0 or (~yy).sum() == 0:
                continue
            n_mixed += 1
            b0, b1, tx = (np.array(l["parts"][k]) for k in ("b0", "b1", "tex"))
            rel_b0 += list(b0 - np.median(b0)); rel_b1 += list(b1 - np.median(b1)); rel_tex += list(tx - np.median(tx)); y += list(yy)
            per_layer_auc.append(auroc(-(b0), yy))
        rec = {"n_layers": len(L), "n_processes": len({l["group"] for l in L}), "n_parts": int(len(frac)),
               "parts_with_om": int((frac > 0.02).sum()), "parts_om_major": int((frac >= 0.5).sum()),
               "om_px_share": {"whole(>=0.8)": share_whole, "partial(0.2-0.8)": share_half, "small(<0.2)": share_small},
               "layers_all_parts_om_major": int(sum(1 for l in L if (np.array(l["parts"]["om"]) >= 0.5).all())),
               "layers_mixed": n_mixed,
               "auroc_darker_melt": auroc(-np.array(rel_b0), y) if y else None, "auroc_darker_recoat": auroc(-np.array(rel_b1), y) if y else None,
               "auroc_texture": auroc(np.array(rel_tex), y) if y else None,
               "per_layer_auroc_darker_median": float(np.median([a for a in per_layer_auc if a is not None])) if per_layer_auc else None}
        out["splits"][sp] = rec
        rows[sp] = rec
    f2 = lambda v: "—" if v is None else f"{v:.2f}"
    a, b = rows["fit"], rows["val"]
    for name, fn in (("레이어 · 공정", lambda r: f"{r['n_layers']} 장 · {r['n_processes']} 공정"),
                     ("부품 수 (OM 이 조금이라도 있는 부품 · OM 이 절반 이상인 부품)", lambda r: f"{r['n_parts']} ({r['parts_with_om']} · {r['parts_om_major']})"),
                     ("OM 화소가 든 부품의 종류 — 통째로 OM (몫 ≥ 0.8) · 일부 (0.2 – 0.8) · 조금 (< 0.2)",
                      lambda r: " · ".join(f"{r['om_px_share'][k]:.0%}" for k in ("whole(>=0.8)", "partial(0.2-0.8)", "small(<0.2)"))),
                     ("모든 부품이 OM 인 레이어 · OM 부품과 정상 부품이 섞인 레이어", lambda r: f"{r['layers_all_parts_om_major']} · {r['layers_mixed']}"),
                     ("섞인 레이어에서 OM 부품을 가리는 AUROC — 다른 부품보다 어둡다 (용융 직후)", lambda r: f2(r["auroc_darker_melt"])),
                     ("〃 — 다른 부품보다 어둡다 (도포 직후)", lambda r: f2(r["auroc_darker_recoat"])),
                     ("〃 — 다른 부품보다 결이 거칠다 (용융 직후)", lambda r: f2(r["auroc_texture"])),
                     ("〃 — 레이어마다 따로 잰 AUROC (어둡다 · 용융 직후) 의 중앙값", lambda r: f2(r["per_layer_auroc_darker_median"]))):
        md.append(f"| {name} | {fn(a)} | {fn(b)} |")
    md += ["", "## 검증 레이어마다", "", "| 레이어 | 부품 수 | OM 이 절반 이상인 부품 | OM 화소 가운데 통째로 OM 인 부품의 몫 | OM 부품의 밝기 − 정상 부품의 밝기 (용융 직후) |", "|---|---|---|---|---|"]
    for l in sorted([l for l in layers if l["split"] == "val"], key=lambda l: -l["om_px"]):
        f = np.array(l["parts"]["om"]); ar = np.array(l["parts"]["area"]); b0 = np.array(l["parts"]["b0"])
        maj = f >= 0.5
        whole = float((f * ar)[f >= 0.8].sum() / max(1.0, (f * ar).sum()))
        d = f"{b0[maj].mean() - b0[~maj].mean():+.0f}" if maj.any() and (~maj).any() else "—"
        md.append(f"| {l['key']} | {l['n_parts']} | {int(maj.sum())} | {whole:.0%} | {d} |")
    (HERE / "om_part_level.json").write_text(json.dumps({**out, "layers": layers}, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "om_part_level.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
