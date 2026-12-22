# vitb14_reg_dpt_dual_sz1036_10cls_v6 — v6 의 실행

v6 의 하나뿐인 실행이다 (2026-11-17 – 18, HBNU 채점은 2026-11-29).

- 학습: 사람 GT (기존 GT 125 레이어) 만 — 무작위 초기값에서 한 번에 (10,000 step · 119분), EMA
- 클래스: DIVA 레이블 체계 `pbf-2026.11` — 정상 2 (Powder · Printed) + 결함 8 (IS · PS · RS · RH · SE · SP · OM · DB)
- `cv/inlayer` = 검증 22 레이어를 떼고 103 레이어로 학습한 것 (첫 실험 P0), `full` = 125 레이어 전부로 학습한 것

## 결과

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/inlayer/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 22 | 0.467 | 0.558 |
| `v6/cv/inlayer/eval_resized_last/` | 검증 레이어 — 본 적 없는 레이어 (1036²) | 22 | 0.533 | 0.610 |
| `v6/cv/inlayer/ref_copy_resized/` | 기준선: 복사 (모델 없음) (1036²) | 22 | 0.264 | 0.341 |
| `v6/cv/inlayer/ref_v4_native/` | 기준선: v4 의 예측 (원본 해상도) | 22 | 0.031 | 0.148 |
| `v6/cv/inlayer/ref_v4_resized/` | 기준선: v4 의 예측 (1036²) | 22 | 0.051 | 0.180 |
| `v6/cv/inlayer/ref_v5_native/` | 기준선: v5 의 예측 (원본 해상도) | 22 | 0.262 | 0.393 |
| `v6/cv/inlayer/ref_v5_resized/` | 기준선: v5 의 예측 (1036²) | 22 | 0.315 | 0.432 |
| `v6/cv/inlayer/ref_v5soot_native/` | 기준선: v5 (Soot → Spatter) 의 예측 (원본 해상도) | 22 | 0.333 | 0.451 |
| `v6/cv/inlayer/ref_v5soot_resized/` | 기준선: v5 (Soot → Spatter) 의 예측 (1036²) | 22 | 0.404 | 0.507 |
| `v6/full/trainfit_native_last/` | 학습한 125 레이어 — **성능 아님** (원본 해상도) | 125 | 0.788 | 0.822 |
| `v6/full/trainfit_resized_last/` | 학습한 125 레이어 — **성능 아님** (1036²) | 125 | 0.806 | 0.837 |
| `v6/full/unseen-hbnu_native_last/` | HBNU 전부 — 이 모델은 HBNU 를 배운 적이 없다 (원본 해상도) | 199 | 0.106 | 0.260 |
| `v6/full/unseen-hbnu_resized_last/` | HBNU 전부 — 이 모델은 HBNU 를 배운 적이 없다 (1036²) | 199 | 0.106 | 0.260 |

결과를 읽는 법은 [../../RESULTS_v6.md](../../RESULTS_v6.md) — 수치의 해석은 그 문서가 정본이다.

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `dataset_checks/` | 변환한 데이터셋 (`Data/ORNL/DSCNN_Dataset_pbf-2026.11`) 의 점검 그림. `peregrine_…_preview_*.png` = 소스마다 한 레이어의 미리보기, `old_is_layers*` · `old_is_decisions_*` = 기존 Incomplete Spreading 주석 45 레이어와 그 판정 (IS / PS / 미레이블), `review_sheet_*.png` = 사람이 확인할 검토 시트 |
| `v6/cv/summary.{md,csv,json}` · `curves.png` | fold 요약 — **먼저 볼 것** |
| `v6/cv/inlayer/` | `run.json` (설정) · `curve.csv` · `class_curves.png` · `result.json` · `p0_key_layers.png` |
| `v6/cv/inlayer/eval_{native,resized}_last/` | **v6 모델의 채점** — `native` = 원본 해상도, `resized` = 1036² |
| `v6/cv/inlayer/ref_copy_resized/` | 복사 기준선 — 검증 레이어마다 같은 소스의 학습 레이어 가운데 사진이 가장 비슷한 것을 골라, 그 레이어의 정답을 그대로 예측으로 낸 것 (모델 없이 얻는 점수) |
| `v6/cv/inlayer/ref_{v4,v5,v5soot}_{native,resized}/` | 기준선 — v4 · v5 · v5-soot2sp 의 예측을 새 클래스 번호로 옮겨 같은 레이어에서 채점한 것 |
| `v6/full/` | 전부 학습한 실행 (`full/last.pt`) 의 설정 · 곡선 |
| `v6/full/trainfit_{native,resized}_last/` | 전부 학습한 모델을 **학습한 레이어에서** 채점 — 외운 정도이지 성능이 아니다 |
| `v6/full/ornl_random100_last/` | ORNL 다섯 빌드의 무작위 100 레이어에서 DSCNN · v4 · v5 · v6 를 나란히 그린 것. `overview.png` · `pages/` 20 쪽 · `summary.{md,png,json}` · `preds/` (원본 해상도 예측 100 개). 사람 GT 가 없어 점수가 아니라 모델끼리의 비교다 |
| `v6/full/unseen-hbnu_{native,resized}_last/` | 전부 학습한 모델을 HBNU 사람 GT 199 레이어에서 채점 — v9 와 견주는 값 |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- v7 · v8 · v9 의 run 폴더 안에도 `v6/` 가 있다 — 그 실험들이 v6 의 학습 · 채점 코드를 불러 쓰기 때문이고, 내용은 각 실험의 것이다.
- v7 의 기준선 (꼬리표 N) 가운데 seed 42 의 `inlayer` 가 바로 이 실행의 `cv/inlayer` 다.
- 실행법은 [../../docker/README.md](../../docker/README.md), 요약은 [../../SUMMARY.md](../../SUMMARY.md). 위로: [../README.md](../README.md)
