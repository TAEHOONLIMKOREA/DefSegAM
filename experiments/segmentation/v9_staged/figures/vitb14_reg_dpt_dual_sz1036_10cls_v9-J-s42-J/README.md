# vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J — 구성 J: 두 사람 GT 를 섞어 한 번에 학습

- 학습 데이터: **기존 (ORNL) 사람 GT 103 레이어 + HBNU 사람 GT 156 레이어를 한 풀에 섞어** (fold 0 의 검증 22 + 43 레이어를 뺀 것). 생성 데이터 없음
- 출발: 무작위 초기값 (decoder). 단계가 하나다 (2026-11-30, 10,000 step · 127분)

**fold 0 에서 세 구성 가운데 가장 높다** — HBNU 0.218 (S 0.179 · GS 0.181), 그리고 기존 GT 도 지킨다 (0.471 — v6 의 0.467 과 같다).

## 결과 (결함 mIoU · mIoU)

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/f0/val-f0-hbnu_native_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 43 | 0.218 | 0.354 |
| `v6/cv/f0/val-f0-hbnu_resized_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (1036²) | 43 | 0.216 | 0.353 |
| `v6/cv/f0/val-f0-legacy_native_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 22 | 0.471 | 0.557 |
| `v6/cv/f0/val-f0-legacy_resized_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (1036²) | 22 | 0.534 | 0.606 |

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
- 이 구성으로 전부 학습한 모델 (`full/`) 은 아직 없다 — 지금의 배포용 모델은 GS 의 것이다.
- fold 하나 · seed 하나의 값이다. 세 구성 가운데 가장 높은 것을 고른 점수라 조금 낙관적이다.
- 구성끼리 견준 표는 [../compare/README.md](../compare/README.md), 읽는 법은 [../../docker/README.md](../../docker/README.md), 계획은 [../../PLAN_v9.md](../../PLAN_v9.md). 위로: [../README.md](../README.md)
