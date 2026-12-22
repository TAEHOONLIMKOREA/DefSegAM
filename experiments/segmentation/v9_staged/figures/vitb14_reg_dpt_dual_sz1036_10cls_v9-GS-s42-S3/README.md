# vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S3 — 구성 GS 의 3 단계 (끝): S2 모델에서 출발해 HBNU 사람 GT 를 학습 — `full` 이 배포용 모델

- 학습 데이터: **HBNU 사람 GT**
- 출발: `…v9-GS-s42-S2` 의 같은 갈래 (`full` 은 `full/last.pt`, fold 0 은 `cv/f0/last.pt`)
- `v6/full/` = HBNU 199 레이어 전부 (2026-11-28, 10,000 step · 115분) — **`checkpoints/…v9-GS-s42-S3/full/last.pt` 가 배포용 모델**
- `v6/cv/f0/` = fold 0 — 검증 43 레이어 (공정 단위로 뗀 것) 를 뺀 156 레이어 (2026-11-30, 10,000 step · 123분)

**배포용 모델의 HBNU 0.824 는 성능이 아니다** — 학습한 레이어에서 잰 값이다. 같은 구성의 본 적 없는 레이어 점수는 fold 0 의 0.181 이다. 기존 GT 는 S3 을 거치며 거의 잊는다 (S2 뒤 0.809 → 0.153).

## 결과 (결함 mIoU · mIoU)

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/f0/val-f0-hbnu_native_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 43 | 0.181 | 0.324 |
| `v6/cv/f0/val-f0-hbnu_resized_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (1036²) | 43 | 0.180 | 0.324 |
| `v6/cv/f0/val-f0-legacy_native_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 22 | 0.139 | 0.233 |
| `v6/cv/f0/val-f0-legacy_resized_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (1036²) | 22 | 0.134 | 0.242 |
| `v6/full/fit-hbnu_native_last/` | HBNU 전부 — **학습한 레이어 (성능 아님)** (원본 해상도) | 199 | 0.824 | 0.854 |
| `v6/full/fit-hbnu_resized_last/` | HBNU 전부 — **학습한 레이어 (성능 아님)** (1036²) | 199 | 0.825 | 0.854 |
| `v6/full/fit-legacy_native_last/` | 기존 GT 전부 — **학습한 레이어 (성능 아님)** (원본 해상도) | 125 | 0.153 | 0.249 |
| `v6/full/fit-legacy_resized_last/` | 기존 GT 전부 — **학습한 레이어 (성능 아님)** (1036²) | 125 | 0.153 | 0.264 |

채점 폴더의 이름은 `<어디서>_{native,resized}_last` 다 (`native` = 원본 해상도, `resized` = 1036²).
`val-f0-…` · `unseen-…` · `nogt-…` 은 본 적 없는 레이어 — 성능으로 읽어도 된다. `fit-…` 은 학습한 레이어 — 외운 정도다.

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `v6/{full, cv/f0}/run.json` · `curve.csv` · `result.json` | 설정 · 학습 곡선 · 끝났을 때의 값 |
| `v6/{full, cv/f0}/stage.json` | 어느 단계인가 · 어느 데이터로 · 어느 가중치에서 출발했는가 (출발 가중치는 이 파일이 정본) |
| `v6/cv/f0/val-f0-{hbnu,legacy}_*` | fold 0 의 검증 레이어에서의 채점 — **성능으로 읽는 값** |
| `v6/full/fit-{hbnu,legacy}_*` | 배포용 모델을 학습한 레이어에서 — 성능 아님 |
| `v6/full/hbnu_showcase_last/` | 배포용 모델의 예측을 클래스마다 한 레이어씩 골라 모은 그림 — `overview.png` · `pages/` · `selection.md` (고른 까닭) · `per_layer.csv` · `preds/` (199 레이어의 예측). 학습한 레이어라 성능이 아니다 |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- 안쪽의 `v6/` 는 v9 가 v6 · v7 의 학습 · 채점 코드를 불러 써서 끼는 것이다 — 내용은 이 실행의 결과다.
- fold 0 의 학습 중 HBNU 검증 점수는 1,000 step 쯤에 0.18 에 닿은 뒤 오르지 않았다 (`v6/cv/f0/curve.csv`).
- 구성끼리 견준 표는 [../compare/README.md](../compare/README.md), 읽는 법은 [../../docker/README.md](../../docker/README.md), 계획은 [../../PLAN_v9.md](../../PLAN_v9.md). 위로: [../README.md](../README.md)
