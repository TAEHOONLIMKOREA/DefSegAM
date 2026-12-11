"""교차검증 fold 의 검증 목록을 만든다 (PLAN_v9 §4.2 · §4.3) — fold 마다 데이터별로 한 파일.

    splits/cv5_v1/legacy_f<k>.json   기존 GT 의 fold k 검증 레이어 — v6 의 `LEGACY_CV_FOLDS[k]` (inlayer · inlayer_k0 – k3) 가 떼는 것
    splits/cv5_v1/hbnu_f<k>.json     HBNU 의 fold k 검증 레이어 — `splits/hbnu_cv5_v1.json` 의 fold k (공정 단위)
    splits/cv5_v1/joint_f<k>.json    둘을 합친 것 — 섞어 학습하는 구성 (J) 이 뗀다

**새로 정하는 것이 없다.** 이미 고정해 둔 두 fold 정의를 v6 의 로더가 읽는 형식 ({"val": [표본 이름, …]}) 으로 옮겨 적을 뿐이다.
v9 의 학습 · 채점은 이 파일을 읽는다 (`config_v9.register_cv_fold`). 표본 이름은 `<그룹>/<층 번호 7자리>` — 그룹이 기존 GT 는 소스, HBNU 는 공정이라
두 데이터의 이름이 겹치지 않는다.

기존 GT 의 fold 1 – 4 는 v6 의 규칙 ("소스마다 이름순으로 다섯 장마다 한 장" + 클래스 보정) 을 **v6 의 함수로** 계산한다 (1036² 의 화소 수 기준 — 학습이 쓰는 값과 같다).
그래서 파일로 고정해 두면 v6 의 fold 이름으로 돌린 실행과 같은 레이어를 뗀다. fold 0 은 v6 의 `inlayer` 목록 그대로다.

사용 (CWD = DefSeg_AM 의 부모 폴더, CPU 20초):
    python -m DefSeg_AM.experiments.segmentation.v9_staged.data.fold_lists              # 만든다 (이미 있으면 멈춘다 — --overwrite)
    python -m DefSeg_AM.experiments.segmentation.v9_staged.data.fold_lists --check      # 파일이 지금의 데이터셋 · fold 정의와 맞는지 본다
"""
from __future__ import annotations

import argparse
import json

from ...v6_diva import config_v6 as v6cfg
from ...v6_diva.data.data_gt_v6 import enumerate_samples_v6, load_split_list, split_by_fold
from ...v6_diva.inference.evaluate import label_pix
from .. import config_v9 as cfg


def build() -> dict[tuple[str, int], list[str]]:
    """(데이터, fold) → 검증 표본 이름 (정렬). 두 데이터가 저마다 전부를 한 번씩 나누는지 확인한다."""
    legacy = enumerate_samples_v6(v6cfg.LEGACY_PBF_ROOT)
    pix = label_pix(legacy, v6cfg.IMG_SIZE)
    hb_doc = json.loads((cfg.SPLIT_DIR / cfg.HBNU_CV_FILE).read_text(encoding="utf-8"))
    hbnu_keys = {s.key for s in enumerate_samples_v6(cfg.HBNU_PBF_ROOT, domain=v6cfg.DOMAIN_DIVA)}
    legacy_keys = {s.key for s in legacy}
    if legacy_keys & hbnu_keys:
        raise SystemExit(f"FATAL: 두 데이터의 표본 이름이 겹친다: {sorted(legacy_keys & hbnu_keys)[:5]}")

    out: dict[tuple[str, int], list[str]] = {}
    for f in range(cfg.CV_K):
        _, val_idx = split_by_fold(legacy, pix, v6cfg.CV_FOLDS[cfg.LEGACY_CV_FOLDS[f]])
        out[("legacy", f)] = sorted(legacy[i].key for i in val_idx)
        out[("hbnu", f)] = sorted(hb_doc["folds"][str(f)]["val"])
        out[("joint", f)] = sorted(out[("legacy", f)] + out[("hbnu", f)])
    for data, keys in (("legacy", legacy_keys), ("hbnu", hbnu_keys)):
        seen = [k for f in range(cfg.CV_K) for k in out[(data, f)]]
        if len(seen) != len(set(seen)) or set(seen) != keys:
            raise SystemExit(f"FATAL: {data} 의 다섯 fold 가 데이터셋을 꼭 한 번씩 나누지 않는다 "
                             f"(목록 {len(seen)} · 서로 다른 것 {len(set(seen))} · 데이터셋 {len(keys)})")
    inl = sorted(load_split_list(v6cfg.CV_FOLDS["inlayer"][1])["val"])
    if out[("legacy", 0)] != inl:
        raise SystemExit("FATAL: fold 0 의 기존 GT 검증 몫이 v6 의 inlayer 목록과 다르다")
    return out


def _doc(data: str, f: int, keys: list[str]) -> dict:
    src = {"legacy": f"v6 의 fold `{cfg.LEGACY_CV_FOLDS[f]}` (config_v6.CV_FOLDS)", "hbnu": f"splits/{cfg.HBNU_CV_FILE} 의 fold {f}",
           "joint": f"legacy_f{f} + hbnu_f{f}"}[data]
    return {"name": f"cv5_v1/{data}_f{f}", "fold": f, "data": data, "source": src, "n_val": len(keys),
            "note": "v9 교차검증의 검증 목록 — 이 목록의 표본이 검증, 그 데이터의 나머지가 학습이다. 만든 것: experiments/segmentation/v9_staged/data/fold_lists.py", "val": keys}


def main():
    ap = argparse.ArgumentParser(description="v9 교차검증 fold 의 검증 목록 (fold 마다 legacy · hbnu · joint)")
    ap.add_argument("--check", action="store_true", help="쓰지 않고, 있는 파일이 지금의 데이터셋 · fold 정의와 같은지 본다")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    lists = build()
    bad = []
    for (data, f), keys in sorted(lists.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        path = cfg.cv_list_file(data, f)
        if args.check:
            if not path.is_file():
                bad.append(f"{path.name}: 없음")
            elif json.loads(path.read_text(encoding="utf-8")).get("val") != keys:
                bad.append(f"{path.name}: 지금 계산한 목록과 다르다")
            continue
        if path.is_file() and not args.overwrite:
            raise SystemExit(f"FATAL: {path} 가 이미 있다 — fold 는 고정이다 (지난 실행과 견줄 수 없게 된다). 다시 만들려면 --overwrite")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_doc(data, f, keys), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("| fold | 기존 GT 검증 | HBNU 검증 | 합 (J 가 떼는 것) |\n|---|---:|---:|---:|")
    for f in range(cfg.CV_K):
        print(f"| {f} | {len(lists[('legacy', f)])} | {len(lists[('hbnu', f)])} | {len(lists[('joint', f)])} |")
    if args.check:
        if bad:
            raise SystemExit("FATAL: fold 목록이 맞지 않는다 —\n  " + "\n  ".join(bad))
        print(f"[fold_lists] 확인: {cfg.CV_LIST_DIR} 의 {len(lists)} 파일이 데이터셋 · fold 정의와 같다")
    else:
        print(f"[fold_lists] → {cfg.CV_LIST_DIR}  ({len(lists)} 파일)")


if __name__ == "__main__":
    main()
