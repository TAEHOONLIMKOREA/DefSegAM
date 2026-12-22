# vits14_dpt_dual_sz1036_10cls_v3 — v3 의 실행

v3 의 하나뿐인 실행이다 (2026-06-16). 10 클래스로 되돌리고, 교차검증 없이 여덟 소스의 사람 GT 를 전부 학습했다 (GPU 4대).

- **1 단계**: ORNL 빌드 2 – 5 의 사진을 DSCNN 예측을 정답 삼아 학습 (Build 1 은 비교용으로 뺀다)
- **2 단계**: 1 단계 모델에서 이어 사람 GT 여덟 소스 전부로 학습

## 결과

| 채점 폴더 | 모델 | 어디서 잰 것인가 | 화소 정확도 | Powder IoU | Printed IoU | 결함 IoU |
|---|---|---|---:|---:|---:|---:|
| `v3/stage1/confusion/` | 1 단계 | ORNL Build 1 (검증) — 정답은 DSCNN 예측 | 0.973 | 0.972 | 0.914 | 0.136 (5) |
| `v3/stage1/confusion_train/` | 1 단계 | ORNL Build 2 – 5 (학습한 빌드) | 0.935 | 0.929 | 0.899 | 0.436 (8) |
| `v3/stage2/confusion/` | 2 단계 | ORNL Build 1 — 정답은 DSCNN 예측 | 0.975 | 0.974 | 0.913 | 0.143 (5) |

`결함 IoU` = 정답 화소가 있는 결함 클래스의 IoU 평균 (괄호 = 그런 클래스의 수) — 이 표를 만들며 `per_class_metrics.csv` 에서 계산했다. 클래스의 수가 버전마다 달라 버전끼리 그대로 견줄 수는 없다.

## 들어 있는 것 (`v3/`)

| 폴더 | 무엇 |
|---|---|
| `stage1/confusion/` | 1 단계 모델을 Build 1 에서 채점 — 혼동 행렬과 클래스별 IoU |
| `stage1/confusion_train/` | 같은 것을 학습 빌드 (2 – 5) 에서 잰 것 |
| `stage2/confusion/` | 2 단계 모델을 Build 1 에서 채점 |
| `stage2_tta_pp/inference/2021-07-13_TCR_Phase_1_Build_1/` | 2 단계 모델의 예측 그림 12 장 (`layerNNNN.png`). `tta_pp` = 뒤집어 여러 번 예측해 평균 (TTA) + 휴리스틱 후처리 |

`confusion*/` 안: `per_class_metrics.csv` (클래스별 IoU) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png`.

## 알아 둘 것

- Build 1 의 "정답" 은 사람이 칠한 것이 아니라 DSCNN 예측이다. 이 모델은 사람 GT 를 전부 학습해서, 사람 GT 에서의 점수는 성능이 아니다.
- **가중치는 2026-11-18 에 지웠다** — 다시 만들 수 없다.
- [../../RESULTS_v1_vs_v2_vs_v3.md](../../RESULTS_v1_vs_v2_vs_v3.md) (v1 · v2 와 견준 수치) · 실험의 요약은 [../../SUMMARY.md](../../SUMMARY.md). 다른 버전과 나란히 놓은 그림은 [../../../figures/](../../../figures/README.md). 위로: [../README.md](../README.md)
