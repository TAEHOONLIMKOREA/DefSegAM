"""sj_V3 — 정식 실행들을 **같은 레이어에서 짝지어** 기준선 J 와 견준다 (2026-12-20, 추론만).

실행마다 fold 의 `last.pt` 로 본 적 없는 레이어를 원본 해상도로 다시 추론해 레이어별 혼동 행렬을 저장하고 (τ 를 옮긴 것도 — `tau_any_check` 와 같은 정의),
묶음마다 지표 묶음 (결함 mIoU · IS/PS 합침 · 아무 결함 IoU 의 τ = 0 과 τ 를 고른 값 · 클래스별 IoU) 과 **기준선 J 와의 차이의 공정 bootstrap** (2,000 번 — 같은 공정을 두 실행에서 함께 뽑는다) 을 낸다.

    묶음: hbnu43 (fold 0 의 HBNU 검증) · legacy22 (기존 GT 검증) · seenproc23 · unseenproc6 (D 의 나눔 — `splits/joint_f0_calib_v1.json`)
    실행이 학습에서 본 레이어는 그 실행의 채점에서 빠진다 (D 는 hbnu43 가운데 옮긴 14 장을 봤다 — hbnu43 의 값이 없다).

  cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/round_results_2026-12-20/paired_results.py [--runs J B D …]
내는 것 (이 폴더): layers_<이름>.json (실행마다의 레이어별 혼동 행렬 — 있으면 다시 추론하지 않는다) · paired_results.{json,md}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gap_check_2026-12-19"))
from gap_check import C, logits_whole  # noqa: E402
from robust_metrics import scores  # noqa: E402

from DefSeg_AM.experiments.segmentation.sj_V1_soma import config_sjv1 as sj1cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.sj_V1_soma.inference.evaluate import load_model  # noqa: E402
from DefSeg_AM.experiments.segmentation.sj_V3_unseen_process import config_sjv3 as cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v6_diva.data.data_gt_v6 import load_sample_native  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg  # noqa: E402
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples  # noqa: E402

PRE = "vitb14_reg_dpt_dual_sz1036_10cls_"
RUNS = {  # 이름: (표에 적는 말, run, fold)
    "J": ("기준선 J (ViT-B 얼림)", f"{PRE}v9-J-s42-J", "f0"),
    "B": ("B — ViT-L 얼림", "vitl14_dpt_dual_sz1036_10cls_sjV3-J-frozen-s42", "f0"),
    "D": ("D — 그 공정의 앞 레이어 14 장을 학습에 더함 (ViT-B)", f"{PRE}sjV3-J-calib-s42", "f0_calib"),
    "F": ("F — J 에서 이어 그 14 장을 넣고 짧게 추가 학습 (ViT-B)", f"{PRE}sjV3-J-calibft-s42", "f0_calib"),
}
TAUS = (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
ABBR = ["Powder", "Printed", "IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
N_BOOT = 2000


@torch.no_grad()
def infer_run(name, dev):
    out_file = HERE / f"layers_{name}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    label, run, fold = RUNS[name]
    cfg.register_calib_fold()
    sj1cfg.install()
    model, _ = load_model(v6cfg.run_ckpt_dir(run, fold) / "last.pt", dev)
    rj = json.loads((v6cfg.run_fig_dir(run, fold) / "run.json").read_text())
    seen = set(rj.get("train_samples") or [])
    logw = torch.log(torch.tensor(rj["class_weights"], device=dev).clamp(min=1e-6))[:, None, None]
    layers = {}
    t0 = time.time()
    for data in ("hbnu", "legacy"):
        by = {s.key: s for s in data_samples(data)}
        for k in json.loads(v9cfg.cv_list_file(data, 0).read_text())["val"]:
            if k in seen:
                continue
            i0, i1, gt_np = load_sample_native(by[k])
            z = logits_whole(model, i0, i1, v6cfg.IMG_SIZE, dev)
            gt = torch.from_numpy(gt_np.astype(np.int64)).to(dev)
            ok = gt >= 0
            layers[k] = {"data": data, "group": by[k].group,
                         "cm": {f"{t:g}": torch.bincount(gt[ok] * C + (z - t * logw).argmax(0)[ok], minlength=C * C).reshape(C, C).cpu().tolist() for t in TAUS}}
    rec = {"name": name, "label": label, "run": run, "fold": fold, "n_seen_skipped": len(seen & set(json.loads(v9cfg.cv_list_file('hbnu', 0).read_text())["val"])), "layers": layers}
    out_file.write_text(json.dumps(rec, ensure_ascii=False))
    print(f"[{name}] {len(layers)} 장 추론 ({time.time() - t0:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    return rec


def per_class(cm):
    cm = cm.astype(np.float64)
    return {ABBR[c]: (float(cm[c, c] / (cm[c].sum() + cm[:, c].sum() - cm[c, c])) if cm[c].sum() > 0 else None) for c in range(2, C)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["J", "B", "D"])
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.25)
    recs = {n: infer_run(n, dev) for n in args.runs}
    sp = json.loads(cfg.CALIB_SPLIT.read_text())
    hb = json.loads(v9cfg.cv_list_file("hbnu", 0).read_text())["val"]
    lg = json.loads(v9cfg.cv_list_file("legacy", 0).read_text())["val"]
    sets = {"hbnu43": hb, "legacy22": lg, "seenproc23": sp["subsets"]["hbnu-seenproc"], "unseenproc6": sp["subsets"]["hbnu-unseenproc"]}
    titles = {"hbnu43": "HBNU 검증 43 장 (15 공정 — 전부 본 적 없는 공정)", "legacy22": "기존 GT 검증 22 장 (8 소스)",
              "seenproc23": "D 의 나눔 — 앞 레이어에 라벨을 준 9 공정의 남은 23 장", "unseenproc6": "D 의 나눔 — 대조: 라벨을 주지 않은 6 공정의 6 장"}

    def cm_of(rec, keys, t="0"):
        return sum(np.array(rec["layers"][k]["cm"][t], dtype=np.int64) for k in keys)

    out = {"taus": list(TAUS), "sets": {}}
    L = ["# 정식 실행들을 같은 레이어에서 기준선 J 와 견준 것 (2026-12-20)", "",
         "실행마다 fold 의 `last.pt` (EMA) 로 원본 해상도에서 다시 추론했다. 결함 mIoU = 정답 화소가 있는 결함 클래스의 IoU 평균 (채점 스크립트와 같은 값). 스크립트 `paired_results.py`.",
         "**차이의 90% 구간** = 공정을 다시 뽑아 (bootstrap 2,000 번, 두 실행에서 같은 공정을) 잰 `실행 − J` 의 5 – 95%. 구간이 0 을 포함하면 이 검증 묶음으로는 가릴 수 없다.", ""]
    for sname, keys in sets.items():
        rows = {}
        for n, rec in recs.items():
            if not all(k in rec["layers"] for k in keys):
                continue
            by_t = {t: scores(cm_of(rec, keys, f"{t:g}")) for t in TAUS}
            z = by_t[0.0]
            ta = max(TAUS, key=lambda t: by_t[t]["any_iou"])
            rows[n] = {**z, "per_class": per_class(cm_of(rec, keys)), "any_best": by_t[ta]["any_iou"], "any_best_tau": ta,
                       "merged_best": max(v["merged_miou"] for v in by_t.values())}
        groups = sorted({recs["J"]["layers"][k]["group"] for k in keys})
        gk = {g: [k for k in keys if recs["J"]["layers"][k]["group"] == g] for g in groups}
        rng = np.random.default_rng(0)
        draws = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
        for n in rows:
            if n == "J":
                continue
            gcm = {m: {g: cm_of(recs[m], gk[g]) for g in groups} for m in (n, "J")}
            diff = {"defect_miou": [], "merged_miou": []}
            for d in draws:
                a = scores(sum(gcm[n][groups[i]] for i in d)); b = scores(sum(gcm["J"][groups[i]] for i in d))
                for key in diff:
                    diff[key].append(a[key] - b[key])
            wins = sum(1 for g in groups if gcm["J"][g][2:].sum() > 0 and scores(gcm[n][g])["defect_miou"] > scores(gcm["J"][g])["defect_miou"])
            n_def = sum(1 for g in groups if gcm["J"][g][2:].sum() > 0)
            rows[n]["vs_J"] = {k: {"diff": rows[n][k] - rows["J"][k], "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)), "p_gt0": float(np.mean(np.array(v) > 0))} for k, v in diff.items()}
            rows[n]["vs_J"]["groups_better"] = [wins, n_def]
        out["sets"][sname] = rows
        L += [f"## {titles[sname]}", "",
              "| 실행 | 결함 mIoU | J 와의 차이 (90% 구간) · 오른 공정 | IS · PS 합침 | J 와의 차이 (90% 구간) | 아무 결함 IoU: τ = 0 (정밀도 · 재현율) | τ 를 고른 값 | " + " | ".join(ABBR[2:]) + " |",
              "|---|---|---|---|---|---|---|" + "---|" * 8]
        for n, r in rows.items():
            v = r.get("vs_J")
            d1 = "—" if v is None else f"{v['defect_miou']['diff']:+.3f} ({v['defect_miou']['p05']:+.3f} – {v['defect_miou']['p95']:+.3f}) · {v['groups_better'][0]} / {v['groups_better'][1]}"
            d2 = "—" if v is None else f"{v['merged_miou']['diff']:+.3f} ({v['merged_miou']['p05']:+.3f} – {v['merged_miou']['p95']:+.3f})"
            L.append(f"| {recs[n]['label']} | **{r['defect_miou']:.3f}** | {d1} | {r['merged_miou']:.3f} | {d2} | {r['any_iou']:.3f} ({r['any_precision']:.2f} · {r['any_recall']:.2f}) | {r['any_best']:.3f} (τ {r['any_best_tau']:+g}) | "
                     + " | ".join("—" if r["per_class"][a] is None else f"{r['per_class'][a]:.2f}" for a in ABBR[2:]) + " |")
        L.append("")
    (HERE / "paired_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "paired_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
