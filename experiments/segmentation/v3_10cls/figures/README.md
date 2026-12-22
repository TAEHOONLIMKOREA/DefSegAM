# figures — v3 (10 클래스 · 사람 GT 전부 학습 · 후처리)

실행은 하나다 (2026-06-16). 세 채점 모두 정답이 DSCNN 예측이라, 값은 "DSCNN 과 얼마나 같은가" 다 — 2 단계 (사람 GT 로 이어 학습) 를 거쳐도 거의 그대로다.

| 채점 폴더 | 모델 | 어디서 잰 것인가 | 화소 정확도 | Powder IoU | Printed IoU | 결함 IoU |
|---|---|---|---:|---:|---:|---:|
| `v3/stage1/confusion/` | 1 단계 | ORNL Build 1 (검증) — 정답은 DSCNN 예측 | 0.973 | 0.972 | 0.914 | 0.136 (5) |
| `v3/stage1/confusion_train/` | 1 단계 | ORNL Build 2 – 5 (학습한 빌드) | 0.935 | 0.929 | 0.899 | 0.436 (8) |
| `v3/stage2/confusion/` | 2 단계 | ORNL Build 1 — 정답은 DSCNN 예측 | 0.975 | 0.974 | 0.913 | 0.143 (5) |

`결함 IoU` = 정답 화소가 있는 결함 클래스의 IoU 평균 (괄호 = 그런 클래스의 수) — 이 표를 만들며 `per_class_metrics.csv` 에서 계산했다. 클래스의 수가 버전마다 달라 버전끼리 그대로 견줄 수는 없다.

| 폴더 | 무엇 |
|---|---|
| [`vits14_dpt_dual_sz1036_10cls_v3/`](vits14_dpt_dual_sz1036_10cls_v3/README.md) | v3 의 하나뿐인 실행 — 채점 셋 · Build 1 의 예측 그림 12 장 |
