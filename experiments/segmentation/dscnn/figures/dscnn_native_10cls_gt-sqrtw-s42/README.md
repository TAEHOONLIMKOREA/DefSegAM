# dscnn_native_10cls_gt-sqrtw-s42 — DSCNN 재구현, v6 의 클래스 가중치 · 100 epoch (풀런)

DSCNN 재구현의 100 epoch 풀런이다 (2026-11-23, 155,000 step · 136분, GPU 한 대). 클래스 가중치는 **v6 의 것 (`sqrt_inv`)**. 논문의 가중치 대신 v6 의 것을 써서 v6 와 조건을 맞춘 쪽이다 — 검증 점수는 epoch 13 쯤부터 오르지 않았다.

- 학습 데이터: **사람 GT 만** (기존 GT 의 `inlayer` 학습 레이어 — 검증 22 레이어를 뺀 103 레이어). DSCNN 예측 · 생성 데이터 없음
- 모델: Scime et al. 2020 의 DSCNN 을 다시 만든 것 (가중치가 공개되지 않아 무작위 초기값에서 학습). 원본 해상도의 타일로 학습한다
- 클래스 · 검증 레이어 · 채점은 v6 와 같다

## 결과

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `cv/inlayer/eval_native_best/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도 · 검증 점수가 가장 높았던 가중치) | 22 | 0.439 | 0.531 |
| `cv/inlayer/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 22 | 0.398 | 0.500 |
| `cv/inlayer/eval_resized_best/` | 검증 레이어 — 본 적 없는 레이어 (1036² · 검증 점수가 가장 높았던 가중치) | 22 | 0.464 | 0.551 |
| `cv/inlayer/eval_resized_last/` | 검증 레이어 — 본 적 없는 레이어 (1036²) | 22 | 0.448 | 0.540 |
| `cv/inlayer/val-f0-hbnu_native_last/` | HBNU 의 검증 레이어 — 배운 적 없는 장비 (원본 해상도, 2026-12-17) | 43 | 0.077 | 0.220 |
| `cv/inlayer/val-f0-hbnu_resized_last/` | HBNU 의 검증 레이어 — 배운 적 없는 장비 (1036²) | 43 | 0.077 | 0.220 |

## 들어 있는 것 (`cv/inlayer/`)

| 폴더 · 파일 | 무엇 |
|---|---|
| `run.json` · `curve.csv` · `result.json` | 설정 (클래스 가중치의 값 · 타일 크기까지) · 학습 곡선 · 끝났을 때의 값 |
| `eval_{native,resized}_last/` | 검증 22 레이어에서의 채점 — 마지막 가중치 (`native` = 원본 해상도, `resized` = 1036²) |
| `eval_{native,resized}_best/` | 같은 채점 — 검증 점수가 가장 높았던 가중치 |
| `gt_val22_last/` | 검증 22 레이어에서 사람 GT · 이 모델 · v4 · v5 · v6 · v7 을 나란히 놓은 비교 — `summary.md` (표) · `pages/` (그림) |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- 다른 버전과 달리 run 폴더 안쪽에 `v6/` 가 끼지 않는다.
- `best` 는 검증 레이어의 점수로 고른 가중치라 그 값은 조금 낙관적이다 — 견줄 때는 `last` 를 쓴다.
- 논문에서 옮긴 것과 여기서 정한 것 · 결과 표는 [../../docker/README.md](../../docker/README.md), 요약은 [../../SUMMARY.md](../../SUMMARY.md). 위로: [../README.md](../README.md)
