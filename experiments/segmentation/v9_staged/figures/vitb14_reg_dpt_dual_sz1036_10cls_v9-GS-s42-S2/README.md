# vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S2 — 구성 GS 의 2 단계: S1 모델에서 출발해 기존 사람 GT 를 학습

- 학습 데이터: **기존 (ORNL) 사람 GT** — 생성 데이터는 이 단계에서 쓰지 않는다 (출발 가중치가 S1 의 것일 뿐)
- 출발: `…v9-GS-s42-S1` 의 `full/last.pt`
- `v6/full/` = 기존 GT 125 레이어 전부 (2026-11-28, 10,000 step · 114분) — 배포용 모델로 가는 중간 단계
- `v6/cv/f0/` = fold 0 — 검증 22 레이어를 뺀 103 레이어 (2026-11-30, 10,000 step · 118분)

## 결과 (결함 mIoU · mIoU)

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/f0/val-f0-hbnu_native_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 43 | 0.093 | 0.249 |
| `v6/cv/f0/val-f0-hbnu_resized_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (1036²) | 43 | 0.092 | 0.248 |
| `v6/cv/f0/val-f0-legacy_native_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 22 | 0.461 | 0.554 |
| `v6/cv/f0/val-f0-legacy_resized_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (1036²) | 22 | 0.544 | 0.620 |
| `v6/full/fit-legacy_native_last/` | 기존 GT 전부 — **학습한 레이어 (성능 아님)** (원본 해상도) | 125 | 0.809 | 0.840 |
| `v6/full/fit-legacy_resized_last/` | 기존 GT 전부 — **학습한 레이어 (성능 아님)** (1036²) | 125 | 0.829 | 0.856 |
| `v6/full/unseen-hbnu_native_last/` | HBNU 전부 — 이 모델은 HBNU 를 배운 적이 없다 (원본 해상도) | 199 | 0.101 | 0.255 |
| `v6/full/unseen-hbnu_resized_last/` | HBNU 전부 — 이 모델은 HBNU 를 배운 적이 없다 (1036²) | 199 | 0.101 | 0.255 |

채점 폴더의 이름은 `<어디서>_{native,resized}_last` 다 (`native` = 원본 해상도, `resized` = 1036²).
`val-f0-…` · `unseen-…` · `nogt-…` 은 본 적 없는 레이어 — 성능으로 읽어도 된다. `fit-…` 은 학습한 레이어 — 외운 정도다.

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `v6/{full, cv/f0}/run.json` · `curve.csv` · `result.json` | 설정 · 학습 곡선 · 끝났을 때의 값 |
| `v6/{full, cv/f0}/stage.json` | 어느 단계인가 · 어느 데이터로 · 어느 가중치에서 출발했는가 (출발 가중치는 이 파일이 정본) |
| `v6/cv/f0/val-f0-{hbnu,legacy}_*` | fold 0 의 검증 레이어에서의 채점 — **성능으로 읽는 값** |
| `v6/full/fit-legacy_*` | 전부 학습한 모델을 학습한 125 레이어에서 — 성능 아님 |
| `v6/full/unseen-hbnu_*` | 전부 학습한 모델을 HBNU 199 레이어에서 (HBNU 를 본 적 없다) |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- 안쪽의 `v6/` 는 v9 가 v6 · v7 의 학습 · 채점 코드를 불러 써서 끼는 것이다 — 내용은 이 실행의 결과다.
- 같은 단계를 S1 없이 한 것이 `…v9-S-s42-S2` (= v6 의 `inlayer` 모델) 다 — fold 0 의 기존 GT 에서 0.461 대 0.467 로 차이가 없다.
- 구성끼리 견준 표는 [../compare/README.md](../compare/README.md), 읽는 법은 [../../docker/README.md](../../docker/README.md), 계획은 [../../PLAN_v9.md](../../PLAN_v9.md). 위로: [../README.md](../README.md)
