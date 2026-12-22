# vitb14_reg_dpt_dual_sz1036_10cls_v9-S-s42-S3 — 구성 S 의 2 단계 (끝): 기존 GT 모델에서 출발해 HBNU 사람 GT 를 학습

- 학습 데이터: **HBNU 사람 GT** — fold 0 의 검증 43 레이어를 뺀 156 레이어 (2026-11-30, 10,000 step · 123분)
- 출발: `…v9-S-s42-S2` 의 `cv/f0/last.pt` (= v6 의 `inlayer` 모델)
- 생성 데이터는 어느 단계에서도 쓰지 않는다 — GS 에서 생성 단계만 뺀 비교 상대다

## 결과 (결함 mIoU · mIoU)

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/f0/val-f0-hbnu_native_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 43 | 0.179 | 0.323 |
| `v6/cv/f0/val-f0-hbnu_resized_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (1036²) | 43 | 0.178 | 0.322 |
| `v6/cv/f0/val-f0-legacy_native_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 22 | 0.092 | 0.192 |
| `v6/cv/f0/val-f0-legacy_resized_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (1036²) | 22 | 0.104 | 0.214 |

채점 폴더의 이름은 `<어디서>_{native,resized}_last` 다 (`native` = 원본 해상도, `resized` = 1036²).
`val-f0-…` · `unseen-…` · `nogt-…` 은 본 적 없는 레이어 — 성능으로 읽어도 된다. `fit-…` 은 학습한 레이어 — 외운 정도다.

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `v6/cv/f0/run.json` · `curve.csv` · `result.json` | 설정 · 학습 곡선 · 끝났을 때의 값 |
| `v6/cv/f0/stage.json` | 어느 단계인가 · 어느 데이터로 · 어느 가중치에서 출발했는가 (출발 가중치는 이 파일이 정본) |
| `v6/cv/f0/val-f0-{hbnu,legacy}_*` | fold 0 의 검증 레이어에서의 채점 — **성능으로 읽는 값** |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- 안쪽의 `v6/` 는 v9 가 v6 · v7 의 학습 · 채점 코드를 불러 써서 끼는 것이다 — 내용은 이 실행의 결과다.
- HBNU 를 배우며 기존 GT 를 잊는다: 기존 GT 검증 22 레이어에서 S2 뒤 0.467 → S3 뒤 0.092.
- GS 의 끝 (`…v9-GS-s42-S3`) 과 HBNU 에서 0.179 대 0.181 — 생성 단계의 효과는 보이지 않는다.
- 구성끼리 견준 표는 [../compare/README.md](../compare/README.md), 읽는 법은 [../../docker/README.md](../../docker/README.md), 계획은 [../../PLAN_v9.md](../../PLAN_v9.md). 위로: [../README.md](../README.md)
