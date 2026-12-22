# vits14_dpt_dual_sz1036_8cls_v2 — v2 의 실행 (8 클래스, ViT-S/14)

v2 의 하나뿐인 실행이다 (2026-06-15). v1 의 12 클래스에서 Recoater 계열을 합치고 세 종류를 빼 8 클래스로 줄였고,
2 단계를 **소스 하나씩 떼는 8-fold 교차검증** 으로 돌렸다 (떼어 둔 소스의 사람 GT 에서 채점).

## 결과

| 채점 폴더 | 모델 | 어디서 잰 것인가 | 화소 정확도 | Powder IoU | Printed IoU | 결함 IoU |
|---|---|---|---:|---:|---:|---:|
| `v2/stage1/confusion/` | 1 단계 | ORNL Build 1 (검증) — 정답은 DSCNN 예측 | 0.973 | 0.972 | 0.916 | 0.171 (4) |
| `v2/stage1/confusion_train/` | 1 단계 | ORNL Build 2 – 5 (학습한 빌드) | 0.926 | 0.919 | 0.894 | 0.555 (6) |
| `v2/stage2_fold5_v2022_Maraging/confusion/` | 2 단계 · fold 5 | 떼어 둔 소스 `v2022_Maraging` 의 사람 GT — 본 적 없는 소스 | 0.803 | 0.826 | 0.146 | 0.045 (3) |

`결함 IoU` = 정답 화소가 있는 결함 클래스의 IoU 평균 (괄호 = 그런 클래스의 수) — 이 표를 만들며 `per_class_metrics.csv` 에서 계산했다. 클래스의 수가 버전마다 달라 버전끼리 그대로 견줄 수는 없다.

## 들어 있는 것 (`v2/`)

| 폴더 | 무엇 |
|---|---|
| `stage1/confusion/` | 1 단계 모델 (DSCNN 예측으로 학습) 을 검증 빌드 Build 1 에서 채점 |
| `stage1/confusion_train/` | 같은 것을 학습 빌드에서 잰 것 |
| `stage2_fold5_v2022_Maraging/confusion/` | 2 단계의 fold 5 — 소스 `v2022_Maraging` 을 떼고 학습한 모델을 그 소스에서 채점 |

`confusion*/` 안: `per_class_metrics.csv` (클래스별 IoU) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png`.

## 알아 둘 것

- 여덟 fold 가운데 여기 남은 채점은 fold 5 하나다. fold 전체의 수치는 [../../RESULTS_v1_vs_v2.md](../../RESULTS_v1_vs_v2.md) 에 있다.
- **가중치는 2026-11-18 에 지웠다** — 다시 만들 수 없다.
- 실험의 요약은 [../../SUMMARY.md](../../SUMMARY.md). 위로: [../README.md](../README.md)
