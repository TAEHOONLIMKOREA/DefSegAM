# vitb14_reg_dpt_dual_sz1036_10cls_v9-S-s42-S2 — 구성 S 의 1 단계: 기존 사람 GT 만 (v6 의 `inlayer` 모델을 그대로 쓴다)

구성 S (S2 → S3, 생성 단계 없음) 의 첫 단계다. **이 단계는 학습하지 않았다** — fold 0 에서는 v6 의 `inlayer` 실행과 같은 학습 (같은 데이터 · 같은 검증 22 레이어 · 무작위 초기값) 이라, `last.pt` 를 그 모델로 가는 링크로 걸었다.

- 학습 데이터 (v6 의 실행이 배운 것): **기존 (ORNL) 사람 GT** 103 레이어
- 그래서 학습 기록 (`run.json` · `curve.csv`) 이 없고 `stage.json` 과 채점만 있다 — 학습 기록은 `experiments/segmentation/v6_diva/figures/…_10cls_v6/v6/cv/inlayer/` 에 있다

## 결과 (결함 mIoU · mIoU)

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/f0/val-f0-hbnu_native_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 43 | 0.101 | 0.258 |
| `v6/cv/f0/val-f0-hbnu_resized_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (1036²) | 43 | 0.100 | 0.257 |
| `v6/cv/f0/val-f0-legacy_native_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 22 | 0.467 | 0.558 |
| `v6/cv/f0/val-f0-legacy_resized_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (1036²) | 22 | 0.533 | 0.610 |

채점 폴더의 이름은 `<어디서>_{native,resized}_last` 다 (`native` = 원본 해상도, `resized` = 1036²).
`val-f0-…` · `unseen-…` · `nogt-…` 은 본 적 없는 레이어 — 성능으로 읽어도 된다. `fit-…` 은 학습한 레이어 — 외운 정도다.

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `v6/cv/f0/stage.json` | 어느 모델로 링크했는가 (`reused_from`) |
| `v6/cv/f0/val-f0-{hbnu,legacy}_*` | fold 0 의 검증 레이어에서의 채점 (2026-11-29) |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- 안쪽의 `v6/` 는 v9 가 v6 · v7 의 학습 · 채점 코드를 불러 써서 끼는 것이다 — 내용은 이 실행의 결과다.
- 기존 GT 의 값 0.467 은 v6 의 `inlayer` 점수 그대로다. HBNU 의 0.101 은 "HBNU 를 본 적 없는 모델이 다른 장비의 데이터에서 내는 값" 이다.
- 구성끼리 견준 표는 [../compare/README.md](../compare/README.md), 읽는 법은 [../../docker/README.md](../../docker/README.md), 계획은 [../../PLAN_v9.md](../../PLAN_v9.md). 위로: [../README.md](../README.md)
