"""단계마다의 학습 데이터 — v6 · v7 의 코드가 읽는 데이터셋의 자리를 이 프로세스 안에서만 바꾼다 (v8 과 같은 방식).

    S1  그려 넣기 세트 + DSCNN 라벨   cache/v9_s1/<세트>__<rest>/        (`data/dscnn_rest.py` 가 만든다)
    S2  기존 사람 GT                  Data/ORNL/DSCNN_Dataset_pbf-2026.11/ (v6 의 데이터셋 그대로 — 125 레이어)
    S3  HBNU 사람 GT                  Data/HBNU/HBNU_Dataset_pbf-2026.11/  (`data/convert_diva.py` 가 만든다 — 199 레이어)
    J   두 사람 GT 를 섞은 것          위의 두 폴더를 함께 읽는다 (새 폴더를 만들지 않는다)

세 폴더 모두 v6 의 로더가 그대로 읽는 구성이다. v6 의 로더는 자리를 `config_v6.LEGACY_PBF_ROOT` 에서 읽으므로 그 값을 바꿔 놓으면
v6 · v7 의 학습 · 채점 코드를 고치지 않고 다른 데이터셋으로 돌릴 수 있다.

J 는 폴더가 둘이라 자리를 바꾸는 것으로는 안 된다. v7 의 학습이 표본을 나열하는 함수를 "두 폴더의 표본을 이어 붙여 돌려주는 것" 으로 바꾼다
(`install_joint`). HBNU 의 표본은 도메인을 `diva` 로 적는다 — v6 의 sampler 가 이미 갖고 있는 두 도메인 규칙이 그대로 걸린다
(도메인 안에서는 v6 의 식, 도메인 사이의 몫은 HBNU = min(0.7, HBNU 표본 수 / 전체)). 표본 이름 (`<그룹>/<층>`) 은 그룹이 달라 겹치지 않는다.
"""
from __future__ import annotations

import json
from pathlib import Path

from ...v6_diva import config_v6 as v6cfg
from .. import config_v9 as cfg

_LEGACY_ROOT = v6cfg.LEGACY_PBF_ROOT          # 바꾸기 전의 값 (기존 사람 GT)


def _legacy_info() -> tuple[Path, dict]:
    root = _LEGACY_ROOT
    if not (root / "index.csv").is_file():
        raise SystemExit(f"FATAL: 기존 사람 GT {root} 없음 — v6 의 convert phase 로 만든다")
    conv = json.loads((root / "conversion.json").read_text(encoding="utf-8")) if (root / "conversion.json").is_file() else {}
    return root, {"kind": "legacy human GT (Peregrine annotations → pbf-2026.11)", "created_at": conv.get("created_at")}


def _hbnu_info() -> tuple[Path, dict]:
    root = cfg.HBNU_PBF_ROOT
    if not (root / "conversion.json").is_file():
        raise SystemExit(f"FATAL: HBNU 데이터셋 {root} 없음 — `python -m DefSeg_AM.experiments.segmentation.v9_staged.data.convert_diva` 로 만든다")
    conv = json.loads((root / "conversion.json").read_text(encoding="utf-8"))
    return root, {"kind": "HBNU human GT (DIVA export → pbf-2026.11)", "created_at": conv.get("created_at"),
                  "n_layers": conv["totals"]["layers"], "source_exports": conv.get("source_exports")}


def stage_root(stage: str, set_name: str = cfg.INSERT_SET, rest: str = "dscnn") -> tuple[Path, dict]:
    """단계 → (데이터셋 폴더, 기록). 없으면 만드는 법을 알려 주고 멈춘다. J 는 기존 GT 의 폴더를 돌려준다 (HBNU 는 `install_joint` 가 붙인다)."""
    if stage == "S1":
        root = cfg.s1_root(set_name, rest)
        rec = root / cfg.S1_RECORD
        if not rec.is_file():
            raise SystemExit(f"FATAL: S1 의 데이터셋 {root} 없음 — 그려 넣기 세트를 만든 뒤 (gen_photo/only_ornl_gt 의 insert phase) "
                             f"`DEFSEG_V9_PHASE=s1data` 로 만든다 (python -m DefSeg_AM.experiments.segmentation.v9_staged.data.dscnn_rest)")
        doc = json.loads(rec.read_text(encoding="utf-8"))
        if not (root / "visible" / "0").is_dir():
            raise SystemExit(f"FATAL: {root}/visible 의 링크가 깨졌다 — 그려 넣기 세트 {doc['insert_set']['name']} 가 지워졌거나 옮겨졌다")
        info = {"kind": "generated-insert + rest labels", "insert_set": doc["insert_set"]["name"], "rest": doc["rest"],
                "n_layers": doc["totals"]["layers"], "created_at": doc["created_at"], "px_frac": doc["totals"]["px_frac"]}
        return root, info
    if stage == "S2":
        return _legacy_info()
    if stage == "S3":
        return _hbnu_info()
    if stage == "J":
        (lr, li), (hr, hi) = _legacy_info(), _hbnu_info()
        return lr, {"kind": "legacy + HBNU human GT, mixed (two domains)", "roots": {"legacy": str(lr), "hbnu": str(hr)},
                    "legacy": li, "hbnu": hi}
    raise SystemExit(f"FATAL: 단계는 {cfg.STAGES} 가운데 하나다: {stage!r}")


def use_root(root: Path) -> None:
    """v6 · v7 의 코드가 이 폴더를 사람 GT 데이터셋으로 읽게 한다 (이 프로세스 안에서만)."""
    v6cfg.LEGACY_PBF_ROOT = Path(root)


def data_samples(data: str) -> list:
    """legacy | hbnu | joint → v6 의 표본 목록. HBNU 의 표본은 도메인이 `diva` 다."""
    from ...v6_diva.data.data_gt_v6 import enumerate_samples_v6

    if data == "legacy":
        return enumerate_samples_v6(_legacy_info()[0], domain=v6cfg.DOMAIN_LEGACY)
    if data == "hbnu":
        return enumerate_samples_v6(_hbnu_info()[0], domain=v6cfg.DOMAIN_DIVA)
    if data == "joint":
        both = data_samples("legacy") + data_samples("hbnu")
        keys = [s.key for s in both]
        if len(set(keys)) != len(keys):
            raise SystemExit("FATAL: 기존 GT 와 HBNU 의 표본 이름이 겹친다")
        return both
    raise ValueError(f"데이터는 legacy · hbnu · joint 가운데 하나다: {data!r}")


def install_joint(v7_train) -> int:
    """v7 의 학습이 두 사람 GT 를 함께 읽게 한다 (구성 J) → 표본 수."""
    both = data_samples("joint")
    v7_train.enumerate_samples_v6 = lambda *a, **k: list(both)
    return len(both)
