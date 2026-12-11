"""HBNU 데이터셋의 교차검증 fold — 공정 (process_code) 단위 K-fold.

    cd <DefSeg_AM 의 부모 폴더>
    DefSeg_AM/venv/bin/python -m DefSeg_AM.experiments.segmentation.v9_staged.data.split_hbnu            # fold 파일을 만든다 (있으면 멈춘다)
    DefSeg_AM/venv/bin/python -m DefSeg_AM.experiments.segmentation.v9_staged.data.split_hbnu --check    # 있는 fold 파일이 지금의 데이터셋과 맞는지 본다

왜 공정 단위인가: 같은 공정의 이웃한 층은 거의 같은 그림이다. 레이어 단위로 나누면 검증 점수가 부푼다 (PLAN_v9 §4.2).
떼어 두는 시험 몫은 없다 (2026-11-27 사용자 결정) — 모든 레이어가 fold 하나에서 한 번 검증에 쓰이고 나머지 fold 에서는 학습에 쓰인다.

만드는 법 (결정적 — 같은 데이터셋 · 같은 seed 면 같은 파일이 나온다):
  seed 를 고정한 무작위 배정을 `--trials` 번 해 보고, 아래 조건을 채우는 것 가운데 fold 사이의 치우침이 가장 작은 것을 고른다.
  조건 1  공정이 K 개 이상인 결함 클래스는 모든 fold 의 검증 몫에 들어 있다.
  조건 2  공정이 K 개보다 적은 결함 클래스 (지금은 RH) 는 fold 마다 공정이 많아야 하나다 — 한 fold 에 몰리지 않는다.
  조건 3  레이어가 적은 장비 (`mc_id` 의 공정이 K 개 이하 — 지금은 41) 의 공정도 fold 마다 많아야 하나다.
  치우침  레이어 수, 결함 클래스마다의 레이어 수 · 화소 수가 fold 에 고르게 (1/K 씩) 나뉘었는가의 제곱 오차 합.

읽는 것은 변환한 데이터셋의 `conversion.json` 뿐이다 (사진 · 라벨을 열지 않는다).
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from ...v6_diva import config_v6 as v6cfg
from .. import config_v9 as cfg

N = v6cfg.N_CLASSES_V6
ABBR = v6cfg.CLASS_ABBRS_V6
DEFECTS = list(v6cfg.DEFECT_IDS_V6)
W_LAYERS = 24.0        # 치우침에서 레이어 수의 고름에 주는 무게 (결함 클래스 8 개의 항이 각각 1 + 0.5 다 — 그 합의 두 배)


def _load(root: Path) -> tuple[dict, list[dict]]:
    conv = json.loads((root / "conversion.json").read_text(encoding="utf-8"))
    return conv, conv["layers"]


def _tables(layers: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """공정마다: 레이어 수, 클래스가 있는 레이어 수 (P, N), 화소 수 (P, N), 장비."""
    procs = sorted({d["process_code"] for d in layers}, key=lambda p: tuple(int(x) for x in p.split("-")[1:]))
    idx = {p: i for i, p in enumerate(procs)}
    n = np.zeros(len(procs), np.int64)
    lw = np.zeros((len(procs), N), np.int64)
    px = np.zeros((len(procs), N), np.int64)
    for d in layers:
        i = idx[d["process_code"]]
        n[i] += 1
        a = np.array(d["px"], np.int64)
        lw[i] += a > 0
        px[i] += a
    mc = [p.split("-")[1] for p in procs]
    return procs, n, lw, px, mc


def make_folds(layers: list[dict], k: int, seed: int, trials: int) -> tuple[np.ndarray, dict]:
    procs, n, lw, px, mc = _tables(layers)
    P = len(procs)
    has = lw > 0                                              # (P, N) 그 공정에 그 클래스가 있는가
    n_proc_c = has.sum(0)
    full = [c for c in DEFECTS if n_proc_c[c] >= k]           # 조건 1 의 클래스
    rare = [c for c in DEFECTS if 0 < n_proc_c[c] < k]        # 조건 2 의 클래스
    mcs = sorted(set(mc))
    small_mc = [m for m in mcs if sum(1 for x in mc if x == m) <= k]      # 조건 3 의 장비
    mc_mask = {m: np.array([x == m for x in mc]) for m in small_mc}

    tot_n, tot_lw, tot_px = n.sum(), lw.sum(0).astype(np.float64), px.sum(0).astype(np.float64)
    rng = np.random.default_rng(seed)
    best, best_cost, n_ok = None, np.inf, 0
    onehot = np.eye(k, dtype=np.int64)
    for _ in range(trials):
        a = rng.integers(0, k, size=P)
        A = onehot[a]                                         # (P, k)
        ok = True
        for c in full:
            if (A[has[:, c]].sum(0) == 0).any():
                ok = False
                break
        if ok:
            for c in rare:
                if (A[has[:, c]].sum(0) > 1).any():
                    ok = False
                    break
        if ok:
            for m in small_mc:
                if (A[mc_mask[m]].sum(0) > 1).any():
                    ok = False
                    break
        if not ok:
            continue
        n_ok += 1
        fn = A.T @ n                                          # (k,)
        flw = A.T @ lw                                        # (k, N)
        fpx = A.T @ px
        cost = float(((fn / tot_n - 1 / k) ** 2).sum()) * W_LAYERS
        for c in DEFECTS:
            if tot_lw[c] > 0:
                cost += float(((flw[:, c] / tot_lw[c] - 1 / k) ** 2).sum())
                cost += 0.5 * float(((fpx[:, c] / tot_px[c] - 1 / k) ** 2).sum())
        if cost < best_cost:
            best, best_cost = a.copy(), cost
    if best is None:
        raise SystemExit(f"FATAL: {trials} 번의 배정 가운데 조건을 채운 것이 없다 — --trials 를 늘리거나 조건을 본다")
    # fold 번호를 정해진 순서로: 레이어가 많은 fold 부터 0, 1, … (같으면 첫 공정의 이름순)
    order = sorted(range(k), key=lambda f: (-int(n[best == f].sum()), min(i for i in range(P) if best[i] == f)))
    remap = {old: new for new, old in enumerate(order)}
    best = np.array([remap[int(f)] for f in best])
    info = {"procs": procs, "feasible": n_ok, "cost": best_cost, "full_classes": [ABBR[c] for c in full],
            "rare_classes": [ABBR[c] for c in rare], "small_machines": small_mc}
    return best, info


def build_doc(conv: dict, layers: list[dict], assign: np.ndarray, info: dict, k: int, seed: int, trials: int) -> dict:
    procs = info["procs"]
    fold_of = {p: int(assign[i]) for i, p in enumerate(procs)}
    folds = {}
    for f in range(k):
        ls = sorted((d for d in layers if fold_of[d["process_code"]] == f), key=lambda d: d["id"])
        folds[str(f)] = {
            "processes": [p for p in procs if fold_of[p] == f],
            "layers": len(ls),
            "layers_with_class": {ABBR[c]: sum(1 for d in ls if d["px"][c] > 0) for c in DEFECTS},
            "px": {ABBR[c]: int(sum(d["px"][c] for d in ls)) for c in DEFECTS},
            "flagged": [f"{d['process_code']}/{int(d['layer']):07d}: {' '.join(d['flags'])}" for d in ls if d["flags"]],
            "val": [f"{d['process_code']}/{int(d['layer']):07d}" for d in ls],
        }
    return {
        "name": f"hbnu_cv{k}_v1", "created": date.today().isoformat(),
        "dataset": "Data/HBNU/" + cfg.HBNU_PBF_ROOT.name, "source_conversion_created_at": conv["created_at"],
        "unit": "process_code", "k": k, "seed": seed, "trials": trials, "feasible_trials": info["feasible"],
        "rule": ("seed 를 고정한 무작위 배정 가운데 조건 셋을 채우고 fold 사이의 치우침 (레이어 수 · 결함 클래스별 레이어 수 · 화소 수) 이 가장 작은 것. "
                 f"조건 1: {' · '.join(info['full_classes'])} 가 모든 fold 에 있다. "
                 f"조건 2: {' · '.join(info['rare_classes']) or '(해당 없음)'} 의 공정은 fold 마다 많아야 하나. "
                 f"조건 3: 장비 {' · '.join(info['small_machines']) or '(해당 없음)'} 의 공정은 fold 마다 많아야 하나"),
        "usage": "fold f 의 `val` 이 검증, 나머지 fold 의 레이어 전부가 학습이다. 떼어 두는 시험 몫은 없다",
        "key_format": "<process_code>/<layer:07d>  (변환한 데이터셋 index.csv 의 process_code · layer — v6 의 표본 이름과 같다)",
        "totals": {"layers": len(layers), "processes": len(procs)},
        "folds": folds,
    }


def check(doc: dict, conv: dict, layers: list[dict]) -> list[str]:
    """fold 파일이 지금의 데이터셋과 맞는가 → 문제 목록 (비어 있으면 맞다)."""
    bad = []
    keys = {f"{d['process_code']}/{int(d['layer']):07d}": d["process_code"] for d in layers}
    seen: dict[str, str] = {}
    proc_fold: dict[str, str] = {}
    for f, fd in doc["folds"].items():
        for key in fd["val"]:
            if key in seen:
                bad.append(f"{key} 가 fold {seen[key]} 와 {f} 에 다 있다")
            seen[key] = f
            p = key.split("/")[0]
            if proc_fold.setdefault(p, f) != f:
                bad.append(f"공정 {p} 가 fold {proc_fold[p]} 와 {f} 에 걸쳐 있다")
        if len(fd["val"]) != fd["layers"]:
            bad.append(f"fold {f}: layers={fd['layers']} 인데 val 목록은 {len(fd['val'])} 개")
    missing = sorted(set(keys) - set(seen))
    extra = sorted(set(seen) - set(keys))
    if missing:
        bad.append(f"데이터셋의 레이어 {len(missing)} 개가 어느 fold 에도 없다: {missing[:5]}")
    if extra:
        bad.append(f"fold 파일의 레이어 {len(extra)} 개가 데이터셋에 없다: {extra[:5]}")
    if doc.get("source_conversion_created_at") != conv["created_at"]:
        bad.append(f"데이터셋을 다시 변환했다 (fold 파일 {doc.get('source_conversion_created_at')} · 지금 {conv['created_at']}) — 레이어가 같으면 무해하다")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description="HBNU 데이터셋의 공정 단위 K-fold 를 만들거나 확인한다")
    ap.add_argument("--root", type=Path, default=cfg.HBNU_PBF_ROOT)
    ap.add_argument("--k", type=int, default=cfg.CV_K)
    ap.add_argument("--seed", type=int, default=cfg.HBNU_CV_SEED)
    ap.add_argument("--trials", type=int, default=cfg.HBNU_CV_TRIALS)
    ap.add_argument("--out", type=Path, default=None, help="기본: experiments/segmentation/v9_staged/splits/hbnu_cv<K>_v1.json")
    ap.add_argument("--check", action="store_true", help="만들지 않고, 있는 fold 파일이 데이터셋과 맞는지 본다")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = args.out or (cfg.SPLIT_DIR / f"hbnu_cv{args.k}_v1.json")
    conv, layers = _load(args.root)
    if args.check:
        if not out.is_file():
            raise SystemExit(f"FATAL: {out} 없음")
        doc = json.loads(out.read_text(encoding="utf-8"))
        bad = check(doc, conv, layers)
        hard = [b for b in bad if "무해" not in b]
        for b in bad:
            print(("  !! " if b in hard else "  (알림) ") + b)
        print(f"[split_hbnu] {out.name}: fold {doc['k']} 개 · 레이어 {sum(fd['layers'] for fd in doc['folds'].values())} — " + ("맞다" if not hard else "맞지 않는다"))
        raise SystemExit(1 if hard else 0)

    if out.exists() and not args.overwrite:
        raise SystemExit(f"FATAL: {out} 가 이미 있다 — fold 가 바뀌면 지난 실행과 견줄 수 없다. 정말 다시 만들려면 --overwrite")
    assign, info = make_folds(layers, args.k, args.seed, args.trials)
    doc = build_doc(conv, layers, assign, info, args.k, args.seed, args.trials)
    bad = [b for b in check(doc, conv, layers)]
    if bad:
        raise SystemExit("FATAL: 만든 fold 가 점검을 넘지 못했다: " + "; ".join(bad))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[split_hbnu] {out} — 조건을 채운 배정 {info['feasible']:,} / {args.trials:,} 가운데 고름")
    print(f"    {'fold':<5}{'공정':>4}{'레이어':>6}  " + "  ".join(f"{ABBR[c]:>4}" for c in DEFECTS) + "   (클래스가 있는 레이어 수)")
    for f, fd in doc["folds"].items():
        print(f"    {f:<5}{len(fd['processes']):>5}{fd['layers']:>7}  " + "  ".join(f"{fd['layers_with_class'][ABBR[c]]:>4}" for c in DEFECTS)
              + ("   꼬리표: " + "; ".join(fd["flagged"]) if fd["flagged"] else ""))


if __name__ == "__main__":
    main()
