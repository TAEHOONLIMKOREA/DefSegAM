"""그려 넣기 세트의 점검 (PLAN_v9 §3.8 의 관문 I2 · I3) — 사람 GT 로 배운 기준선 모델이 세트를 어떻게 읽는가.

    I2  넣은 결함을 그 클래스로 읽는 비율 (화소 단위) — 그린 결함이 그 결함처럼 보이는가
    I3  빈 그리기 (결함 없이 다시 그린 자리) 를 결함이라 부르는 비율 — 같은 자리를 그리기 전의 사진에서 부르던 비율과 견준다.
        다시 그린 자리의 매끈한 자국이 결함처럼 읽히는가를 본다

기준선 모델은 v6 의 `inlayer` 실행 (`cv/inlayer/last.pt`) 이다 — 생성 모델이 보지 않은 22 레이어를 뺀 사람 GT 로 배운 것.
**세트의 장을 고르거나 버리는 데 쓰지 않는다** — 세트 전체가 쓸 만한지를 클래스 · 빌드 단위로 보는 값이다.

    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.check_insert_set                    # ins_v1, 빌드마다 30 장
    python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.check_insert_set --set ins_v1_quick --per-build 2

결과: experiments/segmentation/v9_staged/figures/checks/<세트>/insert_check.{json, md}. 기준 (제안값) 에 못 미치면 경고만 한다 (멈추지 않는다).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ...v6_diva import config_v6 as v6cfg
from ...v6_diva.inference.evaluate import load_model, predict_pair
from .. import config_v9 as cfg

I2_MIN = 0.60            # 넣은 결함을 그 클래스로 읽는 비율의 기준 (클래스마다)
I3_MAX_RISE = 0.01       # 빈 그리기를 결함이라 부르는 비율이 그리기 전보다 이만큼 넘게 오르면 경고


def _touched(root: Path, sid: str) -> np.ndarray:
    z = np.load(root / "touched" / f"{sid}.npz")
    h, w = (int(v) for v in z["shape"])
    return np.unpackbits(z["touched"])[:h * w].reshape(h, w).astype(bool)


def main() -> None:
    ap = argparse.ArgumentParser(description="그려 넣기 세트의 점검 I2 · I3")
    ap.add_argument("--set", default=cfg.INSERT_SET)
    ap.add_argument("--per-build", type=int, default=30, help="빌드마다 볼 장 수 (결함을 넣은 장에서 고르게)")
    ap.add_argument("--ckpt", type=Path, default=v6cfg.run_ckpt_dir(v6cfg.default_run_name(v6cfg.DINO_BACKBONE, v6cfg.IMG_SIZE), "inlayer") / "last.pt")
    ap.add_argument("--img-size", type=int, default=v6cfg.IMG_SIZE)
    args = ap.parse_args()

    root = cfg.INSERT_SETS_DIR / args.set
    if not (root / "manifest.json").is_file():
        raise SystemExit(f"FATAL: 그려 넣기 세트 {root} 없음")
    if not args.ckpt.is_file():
        raise SystemExit(f"FATAL: 기준선 모델 {args.ckpt} 없음")
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.ckpt, dev)
    AB = v6cfg.CLASS_ABBRS_V6
    names = list(man["classes"])
    idx_of = {n: AB.index(n) for n in names}

    stat = {}                                          # 빌드 → 수치
    for b in man["builds"]:
        ls = [m for m in man["layers"] if m["build"] == b and m["defects"]]
        pick = [ls[int(i)] for i in np.linspace(0, len(ls) - 1, min(args.per_build, len(ls))).round().astype(int)] if ls else []
        v0 = np.load(cfg.CANVAS_DIR / b / "visible_0.npy", mmap_mode="r")
        v1 = np.load(cfg.CANVAS_DIR / b / "visible_1.npy", mmap_mode="r")
        hit = {n: 0 for n in names}; tot = {n: 0 for n in names}
        as_other = {n: 0 for n in names}                # 다른 결함 클래스로 읽은 화소
        blank_px = blank_def_after = blank_def_before = 0
        for m in pick:
            sid = m["id"]
            g0 = np.array(Image.open(root / "visible" / "0" / f"{sid}.png"))
            g1 = np.array(Image.open(root / "visible" / "1" / f"{sid}.png"))
            ann = np.load(root / "annotations" / f"{sid}.npy")
            pred = predict_pair(model, g0, g1, args.img_size, dev, resolutions=("native",))["native"].cpu().numpy()
            for n in names:
                sel = ann == idx_of[n]
                tot[n] += int(sel.sum())
                hit[n] += int((pred[sel] == idx_of[n]).sum())
                as_other[n] += int(((pred[sel] >= 2) & (pred[sel] != idx_of[n])).sum())
            blank = np.zeros(ann.shape, dtype=bool)
            for d in m["defects"]:
                if d["cls"] == "blank":
                    blank[d["y"]:d["y"] + d["h"], d["x"]:d["x"] + d["w"]] = True
            blank &= (ann == 0) | (ann == 1)             # 빈 그리기의 안쪽 (정상 라벨이 적힌 화소)
            if blank.any():
                before = predict_pair(model, np.array(v0[m["row"]]), np.array(v1[m["row"]]), args.img_size, dev,
                                      resolutions=("native",))["native"].cpu().numpy()
                blank_px += int(blank.sum())
                blank_def_after += int((pred[blank] >= 2).sum())
                blank_def_before += int((before[blank] >= 2).sum())
        stat[b] = {
            "layers": len(pick),
            "recognized": {n: (hit[n] / tot[n] if tot[n] else None) for n in names},
            "read_as_other_defect": {n: (as_other[n] / tot[n] if tot[n] else None) for n in names},
            "inserted_px": tot,
            "blank_px": blank_px,
            "blank_called_defect_after": (blank_def_after / blank_px if blank_px else None),
            "blank_called_defect_before": (blank_def_before / blank_px if blank_px else None),
        }
    allb = {"recognized": {}, "blank_called_defect_after": None, "blank_called_defect_before": None}
    for n in names:
        t = sum(stat[b]["inserted_px"][n] for b in stat)
        h = sum((stat[b]["recognized"][n] or 0) * stat[b]["inserted_px"][n] for b in stat)
        allb["recognized"][n] = h / t if t else None
    bp = sum(stat[b]["blank_px"] for b in stat)
    if bp:
        allb["blank_called_defect_after"] = sum((stat[b]["blank_called_defect_after"] or 0) * stat[b]["blank_px"] for b in stat) / bp
        allb["blank_called_defect_before"] = sum((stat[b]["blank_called_defect_before"] or 0) * stat[b]["blank_px"] for b in stat) / bp

    warn = []
    for b, d in stat.items():
        for n in names:
            r = d["recognized"][n]
            if r is not None and r < I2_MIN:
                warn.append(f"I2: {b} 의 {n} 를 그 클래스로 읽는 비율 {r:.2f} < {I2_MIN}")
        a, bf = d["blank_called_defect_after"], d["blank_called_defect_before"]
        if a is not None and a - bf > I3_MAX_RISE:
            warn.append(f"I3: {b} 의 빈 그리기를 결함이라 부르는 비율 {100 * a:.2f}% (그리기 전 {100 * bf:.2f}%)")

    out = v6cfg.experiment_figure_dir("v9_staged") / "checks" / args.set
    out.mkdir(parents=True, exist_ok=True)
    doc = {"set": man["name"], "set_created": man["created"], "n_layers_in_set": man["n_layers"], "model": str(args.ckpt),
           "per_build": stat, "all": allb, "criteria": {"I2_min": I2_MIN, "I3_max_rise": I3_MAX_RISE}, "warnings": warn}
    (out / "insert_check.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    f = lambda v, p=False: "–" if v is None else (f"{100 * v:.2f}%" if p else f"{v:.2f}")
    md = [f"# 그려 넣기 세트 `{man['name']}` 의 점검 (I2 · I3)", "",
          f"기준선 모델: `{args.ckpt}` · 빌드마다 {args.per_build} 장 (결함을 넣은 장)", "",
          "| 빌드 | 장 | " + " | ".join(f"{n} 를 {n} 로" for n in names) + " | 빈 그리기를 결함으로 (그린 뒤) | (그리기 전) |",
          "|---|---:|" + "---:|" * (len(names) + 2)]
    for b, d in stat.items():
        md.append(f"| {b} | {d['layers']} | " + " | ".join(f(d["recognized"][n]) for n in names)
                  + f" | {f(d['blank_called_defect_after'], True)} | {f(d['blank_called_defect_before'], True)} |")
    md.append("| **전체** | | " + " | ".join(f(allb["recognized"][n]) for n in names)
              + f" | {f(allb['blank_called_defect_after'], True)} | {f(allb['blank_called_defect_before'], True)} |")
    md += ["", f"기준 (제안값): 그 클래스로 읽는 비율 {I2_MIN} 이상 · 빈 그리기의 결함 비율이 그리기 전보다 {100 * I3_MAX_RISE:.0f}%p 넘게 오르지 않을 것.", ""]
    md += ["경고 없음."] if not warn else ["경고:"] + [f"- {w}" for w in warn]
    (out / "insert_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"[check_insert_set] → {out}")


if __name__ == "__main__":
    main()
