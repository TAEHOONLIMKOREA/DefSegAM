"""sj_V3 (D) — 공정 보정의 측정용 분할을 만든다: `splits/joint_f0_calib_v1.json` (CPU, 몇 초).

기준선 J 의 fold 0 은 HBNU 를 **공정 단위** 로 뗀다 — 검증 43 레이어 (15 공정) 의 공정은 학습에 한 장도 없다.
이 분할은 그 검증 공정 가운데 레이어가 둘 이상인 공정에서 **층 번호가 가장 앞선 한두 장을 학습으로 옮긴다**:

    레이어 2 – 3 장인 공정 → 한 장,   4 장 이상인 공정 → 두 장,   한 장뿐인 공정 → 옮기지 않는다 (본 적 없는 공정으로 남는다)

"앞선 층" 인 까닭: 새 공정이 시작되면 라벨을 붙일 수 있는 것은 이미 찍힌 앞쪽 층이다 — 그 한두 장을 넣었을 때 **뒤의 층** 이 얼마나 나아지는가를 본다
(무작위로 고르면 뒤의 층을 미리 본 값이 된다). 값 (한두 장 · 앞선 층) 은 Claude 가 정했다 (확인 전 — `config_sjv3.CALIB_*`).

남은 검증 레이어는 셋으로 나뉜다 (`subsets`):
    hbnu-seenproc     옮긴 공정의 남은 레이어 — 이 분할로 학습한 모델은 그 공정을 한두 장 봤고, 기준선 J 는 본 적이 없다 (**같은 레이어에서 견준다**)
    hbnu-unseenproc   옮기지 않은 공정의 레이어 — 두 모델 모두 본 적 없는 공정이다 (대조: 여기서는 차이가 없어야 한다)
    legacy            기존 GT 의 fold 0 검증 몫 22 레이어 — 그대로 (대조)
기존 GT 쪽과 HBNU 의 학습 공정은 fold 0 그대로다. 학습 레이어는 기준선 J 의 259 장 + 옮긴 것이다.

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B -m DefSeg_AM.experiments.segmentation.sj_V3_unseen_process.data.calib_split [--overwrite]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime

import numpy as np

from ...v6_diva import config_v6 as v6cfg
from ...v9_staged import config_v9 as v9cfg
from ...v9_staged.data.stage_data import data_samples
from .. import config_sjv3 as cfg


def build() -> dict:
    k0 = cfg.CALIB_BASE_FOLD
    hbnu_val = json.loads(v9cfg.cv_list_file("hbnu", k0).read_text(encoding="utf-8"))["val"]
    legacy_val = json.loads(v9cfg.cv_list_file("legacy", k0).read_text(encoding="utf-8"))["val"]
    by_key = {s.key: s for s in data_samples("hbnu")}
    missing = [k for k in hbnu_val if k not in by_key]
    if missing:
        raise SystemExit(f"FATAL: fold {k0} 의 HBNU 검증 목록의 표본이 데이터셋에 없다: {missing[:5]}")

    by_proc: dict[str, list] = defaultdict(list)
    for k in hbnu_val:
        by_proc[by_key[k].group].append(by_key[k])
    abbr = list(v6cfg.CLASS_ABBRS_V6)
    moved, seen, unseen, table = [], [], [], []
    for proc in sorted(by_proc):
        layers = sorted(by_proc[proc], key=lambda s: (int(s.layer), s.key))        # 층 번호가 앞선 것부터
        n = len(layers)
        k = 0 if n < cfg.CALIB_MIN_LAYERS else (cfg.CALIB_K_MANY if n >= cfg.CALIB_MANY_MIN else cfg.CALIB_K_FEW)
        mv, rest = layers[:k], layers[k:]
        moved += [s.key for s in mv]
        (seen if k else unseen).extend(s.key for s in rest)

        def px(s) -> dict:
            lab = np.load(s.ann_path)
            cnt = np.bincount(lab[lab >= 0].ravel(), minlength=v6cfg.N_CLASSES_V6)
            return {abbr[c]: int(cnt[c]) for c in v6cfg.DEFECT_IDS_V6 if cnt[c] > 0}
        table.append({"process": proc, "n_val_layers": n, "n_moved": k,
                      "moved": [{"key": s.key, "layer": int(s.layer), "defect_px": px(s)} for s in mv],
                      "kept": [{"key": s.key, "layer": int(s.layer), "defect_px": px(s)} for s in rest]})

    val = list(legacy_val) + seen + unseen
    assert len(set(val)) == len(val) and not (set(val) & set(moved))
    assert sorted(moved + seen + unseen) == sorted(hbnu_val)
    return {
        "name": f"sj_V3/{cfg.CALIB_SPLIT.name}",
        "data": "joint",
        "base": f"v9 의 fold {k0} (cv5_v1/joint_f{k0}.json — HBNU 검증 {len(hbnu_val)} · 기존 GT 검증 {len(legacy_val)} 레이어)",
        "rule": (f"HBNU 검증 공정 가운데 레이어가 {cfg.CALIB_MIN_LAYERS} 장 이상인 공정에서 층 번호가 가장 앞선 레이어를 학습으로 옮긴다 — "
                 f"{cfg.CALIB_MIN_LAYERS} – {cfg.CALIB_MANY_MIN - 1} 장인 공정은 {cfg.CALIB_K_FEW} 장, {cfg.CALIB_MANY_MIN} 장 이상은 {cfg.CALIB_K_MANY} 장"),
        "note": "이 목록의 표본이 검증, 그 데이터의 나머지가 학습이다 (옮긴 레이어는 학습에 들어간다). 만든 것: sj_V3_unseen_process/data/calib_split.py",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_val": len(val), "n_moved": len(moved),
        "n_processes": {"moved_from": sum(1 for t in table if t["n_moved"]), "left_unseen": sum(1 for t in table if not t["n_moved"])},
        "val": val,
        "moved_to_train": moved,
        "subsets": {"hbnu-seenproc": seen, "hbnu-unseenproc": unseen, "legacy": list(legacy_val)},
        "processes": table,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 분할 파일을 다시 쓴다 (목록이 바뀌면 지난 실행과 견줄 수 없다)")
    args = ap.parse_args()
    doc = build()
    if cfg.CALIB_SPLIT.is_file():
        old = json.loads(cfg.CALIB_SPLIT.read_text(encoding="utf-8"))
        same = all(old.get(k) == doc[k] for k in ("val", "moved_to_train", "subsets"))
        if not args.overwrite:
            print(f"[sjV3] 분할 파일이 이미 있다: {cfg.CALIB_SPLIT}  (지금의 규칙으로 다시 만든 것과 {'같다' if same else '**다르다**'}) — 다시 쓰려면 --overwrite")
            raise SystemExit(0 if same else 1)
    cfg.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.CALIB_SPLIT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    s = doc["subsets"]
    print(f"[sjV3] 분할: {cfg.CALIB_SPLIT}")
    print(f"       {doc['rule']}")
    print(f"       학습으로 옮긴 것 {doc['n_moved']} 장 ({doc['n_processes']['moved_from']} 공정) · 검증 {doc['n_val']} 장 = "
          f"옮긴 공정의 남은 레이어 {len(s['hbnu-seenproc'])} + 본 적 없는 공정 {len(s['hbnu-unseenproc'])} ({doc['n_processes']['left_unseen']} 공정) + 기존 GT {len(s['legacy'])}")
    for t in doc["processes"]:
        mv = ", ".join(f"{m['layer']} ({' '.join(f'{a}:{v}' for a, v in m['defect_px'].items()) or '결함 없음'})" for m in t["moved"]) or "–"
        kp = ", ".join(str(m["layer"]) for m in t["kept"])
        print(f"       {t['process']:<11} 레이어 {t['n_val_layers']}  옮김: {mv}  |  남김: {kp}")


if __name__ == "__main__":
    main()
