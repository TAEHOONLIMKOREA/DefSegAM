# figures — v1 (12 클래스 · 2 단계 학습)

실행은 하나다. 1 단계 모델 (DSCNN 예측으로 학습) 과 2 단계 모델 (사람 GT 로 이어 학습) 을 두 데이터에서 채점했다 (2026-06-15).
2 단계로 가면 사람 GT 에서의 정확도가 0.54 → 0.69 로 오르지만 결함 IoU 는 0.11 에 그친다.

| 채점 폴더 | 모델 | 어디서 잰 것인가 | 화소 정확도 | Powder IoU | Printed IoU | 결함 IoU |
|---|---|---|---:|---:|---:|---:|
| `stage1_model_on_stage1_data/confusion/` | 1 단계 | ORNL Build 1 (검증) — 정답은 DSCNN 예측 | 0.978 | 0.977 | 0.928 | 0.133 (6) |
| `stage1_model_on_stage1_data/confusion_train/` | 1 단계 | ORNL Build 2 – 5 (학습한 빌드) | 0.954 | 0.950 | 0.910 | 0.506 (10) |
| `stage2_model_on_stage1_data/confusion/` | 2 단계 | ORNL Build 1 — 정답은 DSCNN 예측 | 0.984 | 0.984 | 0.919 | 0.129 (6) |
| `stage1_model_on_stage2_data/confusion/` | 1 단계 | 사람 GT (검증) | 0.543 | 0.670 | 0.046 | 0.011 (5) |
| `stage2_model_on_stage2_data/confusion/` | 2 단계 | 사람 GT (검증) | 0.687 | 0.713 | 0.060 | 0.106 (5) |

`결함 IoU` = 정답 화소가 있는 결함 클래스의 IoU 평균 (괄호 = 그런 클래스의 수) — 이 표를 만들며 `per_class_metrics.csv` 에서 계산했다. 클래스의 수가 버전마다 달라 버전끼리 그대로 견줄 수는 없다.

| 폴더 | 무엇 |
|---|---|
| [`vits14_dpt_dual_sz1036_1gpu_nanfix/`](vits14_dpt_dual_sz1036_1gpu_nanfix/README.md) | v1 의 하나뿐인 실행 — 채점 다섯 · Build 1 의 예측 그림 · 클래스 혼동 분석 글 |
