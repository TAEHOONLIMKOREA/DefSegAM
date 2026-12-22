"""sj_V2 비교 표 — sj_V1 의 `scripts/compare_runs.py` 를 그대로 부른다 (sj 의 모든 실행 + 기준선을 한 표로). 결과만 이 폴더의 `figures/compare/` 에 쓴다.

사용 (CWD = DefSeg_AM 의 부모 폴더, GPU 불필요):
    python -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.scripts.compare_runs [--img-size 1036] [--cv-fold 0]
"""
from ...sj_V1_soma.scripts import compare_runs as base
from .. import config_sjv2 as cfg

if __name__ == "__main__":
    base.main(cfg.FIGURE_DIR)
