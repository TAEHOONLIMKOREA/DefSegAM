# code/ — 이 그림 폴더를 만든 스크립트

그림이 아니다. 위 폴더의 그림 둘과 `per_layer.json` · `per_layer_counts.{md,json}` 을 만든 스크립트 하나가 있다.

| 파일 | 무엇 |
|---|---|
| `formal_panels.py` | 기준선 J 와 정식 조건의 SoMA 의 `last.pt` 를 읽어 fold 0 의 검증 레이어 65 장을 원본 해상도로 예측하고 (학습이 아니다 — GPU 한 대 1분), 레이어마다의 결함 mIoU 와 그림 둘을 위 폴더에 쓴다. 모델은 sj_V1 의 `inference/evaluate.py::load_model` 로 읽는다 (SoMA 가 없는 ckpt 는 v6 의 방식으로 읽힌다) |

인자: `--soma-run` · `--j-run` (run 이름) · `--device` · `--limit N` (앞의 N 장만 — 시험용) · `--out <폴더>` (기본은 위 폴더).
2026-12-19 19:37 에 `../../code/formal_check_2026-12-19/after_run.sh` 가 불렀다.
