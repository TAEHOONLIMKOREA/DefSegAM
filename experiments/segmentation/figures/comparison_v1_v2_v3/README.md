# comparison_v1_v2_v3 — 옛 버전 v1 · v2 · v3 를 Build 1 에서 견준 것

v3 를 만들었을 때의 비교 기록이다 (2026-06-16, `scripts/compare_v1_v2_v3`). 세 버전은 클래스 수가 달라 (12 · 8 · 10) 예측을 **공통 8 클래스** 로 줄여 견줬다.

**기준은 사람 GT 가 아니라 ORNL 이 배포한 DSCNN 예측이다** (그림의 "GT" 열이 그것이다) — Build 1 은 세 버전 모두 학습에서 뺀 빌드다.

| 폴더 · 파일 | 무엇 |
|---|---|
| `2021-07-13_TCR_Phase_1_Build_1/comparison_metrics.json` | 버전 · 단계마다 공통 8 클래스의 mIoU · 클래스별 IoU · 혼동 행렬 (200 레이어) · 클래스를 줄인 대응표 |
| `2021-07-13_TCR_Phase_1_Build_1/comparison/` | 레이어 8 장 (`layerNNNN.png`) — 사진 두 장 · DSCNN 예측 · v1 · v2 · v3 의 Stage 1 · Stage 2 예측 |

## 지금의 결과 (공통 8 클래스의 mIoU — DSCNN 예측 기준)

| 버전 | Stage 1 뒤 (DSCNN 예측으로 학습) | Stage 2 뒤 (사람 GT 로 이어 학습) |
|---|---:|---:|
| v1 | 0.511 | 0.535 |
| v2 | 0.506 | 0.525 |
| v3 | 0.503 | 0.513 |

## 알아 둘 것

- 여섯 값이 0.50 – 0.54 에 모여 있다 — 버전 사이의 차이가 작다.
- v2 의 Stage 2 는 8-fold 가운데 하나 (그림의 제목에 `fold5`) 의 모델이다.
- 공통 클래스에 대응이 없는 것 (Incomplete Spreading · Misprint · Under Melting) 은 채점에서 뺐다.
- v1 – v3 의 가중치는 2026-11-18 에 지웠다 — 다시 만들 수 없다. 해석은 `experiments/segmentation/v3_10cls/RESULTS_v1_vs_v2_vs_v3.md`. 위로: [../README.md](../README.md)
