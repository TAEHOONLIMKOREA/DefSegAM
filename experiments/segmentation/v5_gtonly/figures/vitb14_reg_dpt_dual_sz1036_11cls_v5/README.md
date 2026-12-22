# vitb14_reg_dpt_dual_sz1036_11cls_v5 — v5 의 기본 실행

v5 의 기본 실행이다 (2026-11-17). Soot 주석을 미레이블로 둔다.

- 학습: 사람 GT (기존 GT) 만 — 1 단계 없이 무작위 초기값에서 한 번에, 10,000 step, EMA
- 클래스: v4 와 같은 11 클래스
- 검증: 사람 GT 를 떼어 둔 fold — `inlayer` (소스마다 몇 레이어씩 뗀 22 레이어), `loso_L21` (소스 L21 을 통째로 뗀 20 레이어)

## 결과

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v5/cv/inlayer/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 22 | 0.407 | 0.502 |
| `v5/cv/inlayer/ref_v4/` | 기준선: v4 의 예측 | 22 | 0.032 | 0.139 |
| `v5/cv/loso_L21/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 20 | 0.178 | 0.379 |
| `v5/cv/loso_L21/ref_v4/` | 기준선: v4 의 예측 | 20 | 0.217 | 0.413 |

`ref_v4` 는 같은 레이어에서 v4 모델을 채점한 것이다 (v4 는 이 레이어를 학습에서 봤다).

## 들어 있는 것 (`v5/`)

| 폴더 · 파일 | 무엇 |
|---|---|
| `cv/summary.{md,csv,json}` · `cv/curves.png` | fold 들의 요약 — **먼저 볼 것** |
| `cv/<fold>/run.json` · `curve.csv` · `result.json` | 그 fold 의 설정 · 학습 곡선 · 끝났을 때의 값 |
| `cv/<fold>/eval_native_last/` | 그 fold 의 모델을 검증 레이어에서 채점 (원본 해상도, 마지막 가중치) |
| `cv/<fold>/ref_v4/` | 같은 검증 레이어에서 v4 모델을 채점한 것 |
| `full/` | 125 레이어 전부로 학습한 실행의 설정 · 곡선 |
| `full/build1_vs_dscnn/` | 전부 학습한 모델을 Build 1 에서 DSCNN 예측과 견준 혼동 행렬 — 참고용 (DSCNN 예측은 사람 GT 가 아니다) |
| `full/inference_last_tta_pp/2021-07-13_TCR_Phase_1_Build_1/` | 전부 학습한 모델의 예측 그림 12 장 |
| `annotation_checks/` | 소스 Maraging 의 Recoater Hopping 주석을 들여다본 그림 둘 |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- **전부 학습한 가중치는 2026-11-23 에 지웠다** (fold 의 가중치는 있다) — `full/` 아래의 그림과 표는 다시 만들 수 없다.
- Soot 를 Spatter 로 배운 실행은 옆의 [`…-soot2sp`](../vitb14_reg_dpt_dual_sz1036_11cls_v5-soot2sp/README.md) 다. 다른 버전과 견줄 때 v5 의 열로 쓰는 것은 그쪽이다.
- 실험의 요약은 [../../SUMMARY.md](../../SUMMARY.md), 실행법은 [../../docker/README.md](../../docker/README.md). 위로: [../README.md](../README.md)
