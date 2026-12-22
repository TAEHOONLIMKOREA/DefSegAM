# vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S1 — 구성 GS 의 1 단계: 생성 세트로 학습한 모델

세 단계 (S1 → S2 → S3) 의 첫 단계다 (2026-11-28, 10,000 step · 114분).

- 학습 데이터: **그려 넣기 세트 `ins_v1` 2,523 장** — ORNL 빌드 B2 – B5 의 진짜 사진에 SE · DB · RH 를 그려 넣은 것. 넣지 않은 화소의 라벨은 **ORNL 이 배포한 DSCNN 예측** 이다. 사람 GT 는 하나도 보지 않았다
- 출발: 무작위 초기값 (decoder)
- fold 와 무관하게 한 번만 학습한다 (HBNU 도 기존 GT 도 쓰지 않으므로) — 그래서 `v6/full/` 하나뿐이고, fold 0 의 실행들도 이 모델에서 출발한다

## 결과 (결함 mIoU · mIoU)

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/full/nogt-legacy_native_last/` | 기존 GT 전부 — 이 모델은 사람 GT 를 배운 적이 없다 (원본 해상도) | 125 | 0.048 | 0.149 |
| `v6/full/nogt-legacy_resized_last/` | 기존 GT 전부 — 이 모델은 사람 GT 를 배운 적이 없다 (1036²) | 125 | 0.065 | 0.182 |
| `v6/full/unseen-hbnu_native_last/` | HBNU 전부 — 이 모델은 HBNU 를 배운 적이 없다 (원본 해상도) | 199 | 0.060 | 0.217 |
| `v6/full/unseen-hbnu_resized_last/` | HBNU 전부 — 이 모델은 HBNU 를 배운 적이 없다 (1036²) | 199 | 0.060 | 0.216 |
| `v6/full/val-f0-hbnu_native_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 43 | 0.051 | 0.212 |
| `v6/full/val-f0-hbnu_resized_last/` | fold 0 의 HBNU 검증 레이어 — **본 적 없는 레이어** (1036²) | 43 | 0.050 | 0.211 |
| `v6/full/val-f0-legacy_native_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (원본 해상도) | 22 | 0.039 | 0.127 |
| `v6/full/val-f0-legacy_resized_last/` | fold 0 의 기존 GT 검증 레이어 — **본 적 없는 레이어** (1036²) | 22 | 0.060 | 0.163 |

채점 폴더의 이름은 `<어디서>_{native,resized}_last` 다 (`native` = 원본 해상도, `resized` = 1036²).
`val-f0-…` · `unseen-…` · `nogt-…` 은 본 적 없는 레이어 — 성능으로 읽어도 된다. `fit-…` 은 학습한 레이어 — 외운 정도다.

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `v6/full/run.json` · `curve.csv` · `result.json` | 설정 · 학습 곡선 · 끝났을 때의 값 |
| `v6/full/stage.json` | 어느 단계인가 · 어느 데이터로 · 어느 가중치에서 출발했는가 (출발 가중치는 이 파일이 정본) |
| `v6/full/val-f0-{hbnu,legacy}_*` | fold 0 의 검증 레이어에서의 채점 — fold 0 의 다른 모델들과 같은 줄에서 견주려고 쟀다 |
| `v6/full/unseen-hbnu_*` · `nogt-legacy_*` | 두 사람 GT 전부에서의 채점 (이 모델은 둘 다 본 적이 없다) |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- 안쪽의 `v6/` 는 v9 가 v6 · v7 의 학습 · 채점 코드를 불러 써서 끼는 것이다 — 내용은 이 실행의 결과다.
- 사람 GT 를 보지 않은 모델이라 점수가 낮은 것이 당연하다 — 볼 것은 "이 모델에서 출발하면 다음 단계가 나아지는가" 이고, 그 답은 "보이지 않는다" 였다 (GS 대 S).
- **DSCNN 예측을 학습 라벨로 쓰는 것은 이 단계뿐이다** (사용자의 결정 — v5 – v8 은 쓰지 않는다).
- 구성끼리 견준 표는 [../compare/README.md](../compare/README.md), 읽는 법은 [../../docker/README.md](../../docker/README.md), 계획은 [../../PLAN_v9.md](../../PLAN_v9.md). 위로: [../README.md](../README.md)
