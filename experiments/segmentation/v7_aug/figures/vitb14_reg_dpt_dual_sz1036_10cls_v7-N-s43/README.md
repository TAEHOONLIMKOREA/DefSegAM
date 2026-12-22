# vitb14_reg_dpt_dual_sz1036_10cls_v7-N-s43 — v7 의 기준선 실행 (꼬리표 N, seed 43)

생성 데이터 없이 seed 만 바꿔 돌린 기준선이다 (2026-11-19) — seed 에 따라 점수가 얼마나 흔들리는지 재려고 돌렸다.

- 학습 데이터: **사람 GT 만** (기존 GT) — 생성 데이터 없음
- 그 밖의 설정은 v6 와 같다 (10 클래스, 10,000 step, GPU 4대). 걸린 시간: `inlayer` 10,000 step · 119분 · `loso_L21` 10,000 step · 118분
- fold: `inlayer` · `loso_L21`

## 결과

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/inlayer/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 22 | 0.463 | 0.555 |
| `v6/cv/inlayer/eval_resized_last/` | 검증 레이어 — 본 적 없는 레이어 (1036²) | 22 | 0.539 | 0.615 |
| `v6/cv/loso_L21/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 20 | 0.165 | 0.337 |
| `v6/cv/loso_L21/eval_resized_last/` | 검증 레이어 — 본 적 없는 레이어 (1036²) | 20 | 0.166 | 0.339 |

fold 를 합쳐 기준선과 견준 표와 판정은 [../compare/README.md](../compare/README.md).

## 들어 있는 것 (`v6/cv/`)

| 폴더 · 파일 | 무엇 |
|---|---|
| `summary.{md,csv,json}` · `curves.png` | 이 실행의 fold 요약 |
| `<fold>/run.json` · `curve.csv` · `class_curves.png` · `result.json` | 설정 · 학습 곡선 · 끝났을 때의 값 |
| `<fold>/eval_{native,resized}_last/` | 검증 레이어에서의 채점 (`native` = 원본 해상도, `resized` = 1036²) |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- 안쪽의 `v6/` 는 v7 이 v6 의 학습 · 채점 코드를 불러 써서 끼는 것이다 — 내용은 이 실행의 결과다.
- 계획과 해석은 [../../PLAN_v7.md](../../PLAN_v7.md), 실행법은 [../../docker/README.md](../../docker/README.md). 위로: [../README.md](../README.md)
