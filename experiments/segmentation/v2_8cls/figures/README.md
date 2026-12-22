# figures — v2 (8 클래스 · 소스 하나씩 떼는 교차검증)

실행은 하나다 (2026-06-15). 1 단계 모델의 채점 둘과, 2 단계의 여덟 fold 가운데 fold 5 (소스 Maraging 을 뗀 것) 의 채점이 남아 있다.
본 적 없는 소스에서는 정확도 0.80 · 결함은 거의 맞히지 못한다.

| 채점 폴더 | 모델 | 어디서 잰 것인가 | 화소 정확도 | Powder IoU | Printed IoU | 결함 IoU |
|---|---|---|---:|---:|---:|---:|
| `v2/stage1/confusion/` | 1 단계 | ORNL Build 1 (검증) — 정답은 DSCNN 예측 | 0.973 | 0.972 | 0.916 | 0.171 (4) |
| `v2/stage1/confusion_train/` | 1 단계 | ORNL Build 2 – 5 (학습한 빌드) | 0.926 | 0.919 | 0.894 | 0.555 (6) |
| `v2/stage2_fold5_v2022_Maraging/confusion/` | 2 단계 · fold 5 | 떼어 둔 소스 `v2022_Maraging` 의 사람 GT — 본 적 없는 소스 | 0.803 | 0.826 | 0.146 | 0.045 (3) |

`결함 IoU` = 정답 화소가 있는 결함 클래스의 IoU 평균 (괄호 = 그런 클래스의 수) — 이 표를 만들며 `per_class_metrics.csv` 에서 계산했다. 클래스의 수가 버전마다 달라 버전끼리 그대로 견줄 수는 없다.

| 폴더 | 무엇 |
|---|---|
| [`vits14_dpt_dual_sz1036_8cls_v2/`](vits14_dpt_dual_sz1036_8cls_v2/README.md) | v2 의 하나뿐인 실행 — 채점 셋 |
