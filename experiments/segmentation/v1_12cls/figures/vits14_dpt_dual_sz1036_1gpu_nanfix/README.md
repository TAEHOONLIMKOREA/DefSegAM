# vits14_dpt_dual_sz1036_1gpu_nanfix — v1 의 실행 (12 클래스, ViT-S/14, GPU 1대)

v1 의 하나뿐인 실행이다 (2026-06-15). 이름에 `_v1` 이 없다 — 버전 이름을 붙이기 전의 것이고, `nanfix` 는 학습 중의 NaN 문제를 고친 뒤의 실행이라는 뜻이다.

- **1 단계**: ORNL 빌드 2 – 5 의 사진을 ORNL 이 배포한 DSCNN 예측을 정답 삼아 학습 (Build 1 은 검증)
- **2 단계**: 1 단계 모델에서 이어 사람 GT 로 학습

## 결과

| 채점 폴더 | 모델 | 어디서 잰 것인가 | 화소 정확도 | Powder IoU | Printed IoU | 결함 IoU |
|---|---|---|---:|---:|---:|---:|
| `stage1_model_on_stage1_data/confusion/` | 1 단계 | ORNL Build 1 (검증) — 정답은 DSCNN 예측 | 0.978 | 0.977 | 0.928 | 0.133 (6) |
| `stage1_model_on_stage1_data/confusion_train/` | 1 단계 | ORNL Build 2 – 5 (학습한 빌드) | 0.954 | 0.950 | 0.910 | 0.506 (10) |
| `stage2_model_on_stage1_data/confusion/` | 2 단계 | ORNL Build 1 — 정답은 DSCNN 예측 | 0.984 | 0.984 | 0.919 | 0.129 (6) |
| `stage1_model_on_stage2_data/confusion/` | 1 단계 | 사람 GT (검증) | 0.543 | 0.670 | 0.046 | 0.011 (5) |
| `stage2_model_on_stage2_data/confusion/` | 2 단계 | 사람 GT (검증) | 0.687 | 0.713 | 0.060 | 0.106 (5) |

`결함 IoU` = 정답 화소가 있는 결함 클래스의 IoU 평균 (괄호 = 그런 클래스의 수) — 이 표를 만들며 `per_class_metrics.csv` 에서 계산했다. 클래스의 수가 버전마다 달라 버전끼리 그대로 견줄 수는 없다.

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `CLASS_CONFUSION_ANALYSIS.md` | 분석 글 — "클래스를 줄이면 성능이 오르는가, 어떤 결함이 서로 헷갈리는가". **먼저 읽을 것** |
| `stage<모델>_model_on_stage<데이터>_data/` | 어느 단계의 모델을 어느 단계의 데이터에서 채점했는가 — 네 조합 |
| `…/confusion/` | 검증 데이터에서 잰 혼동 행렬과 클래스별 IoU |
| `…/confusion_train/` | 같은 것을 학습 데이터에서 잰 것 (1 단계 모델 · 1 단계 데이터에만) |
| `…/inference/2021-07-13_TCR_Phase_1_Build_1/` | Build 1 의 레이어 11 장에 예측을 그린 그림 (`layerNNNN.png`) |

`confusion*/` 안: `per_class_metrics.csv` (클래스별 IoU) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png`.

## 알아 둘 것

- 1 단계 데이터의 "정답" 은 사람이 칠한 것이 아니라 DSCNN 예측이다.
- **가중치는 2026-11-18 에 지웠다** — 이 그림과 표는 다시 만들 수 없다.
- 실험의 요약은 [../../SUMMARY.md](../../SUMMARY.md), 학습 중 만난 문제는 [../../DEBUG_HISTORY.md](../../DEBUG_HISTORY.md). 위로: [../README.md](../README.md)
