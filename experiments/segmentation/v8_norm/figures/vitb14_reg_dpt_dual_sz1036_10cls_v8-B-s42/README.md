# vitb14_reg_dpt_dual_sz1036_10cls_v8-B-s42 — v8 의 밝기 맞춤 실행 (꼬리표 B, seed 42)

소스마다 사진의 밝기를 115 로 옮긴 **보정 세트 `b115`** 로 학습하고, 같은 보정을 건 사진으로 채점한 실행이다 (2026-11-26).

- 학습 데이터: **사람 GT 만** (기존 GT) — 생성 데이터 없음. 달라진 것은 입력 사진의 밝기뿐
- 그 밖의 설정은 v6 · v7 의 기준선과 같다. 걸린 시간: `inlayer` 10,000 step · 119분 · `loso_L21` 10,000 step · 118분

## 결과

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/inlayer/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 22 | 0.477 | 0.566 |
| `v6/cv/inlayer/eval_resized_last/` | 검증 레이어 — 본 적 없는 레이어 (1036²) | 22 | 0.541 | 0.617 |
| `v6/cv/loso_L21/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 20 | 0.161 | 0.334 |
| `v6/cv/loso_L21/eval_resized_last/` | 검증 레이어 — 본 적 없는 레이어 (1036²) | 20 | 0.163 | 0.335 |

| | `inlayer` 결함 mIoU (원본 해상도) | `loso_L21` 결함 mIoU |
|---|---:|---:|
| 기준선 — 보정 없음 (v7 의 N, seed 셋의 평균) | 0.467 | 0.169 |
| **B — 밝기 맞춤** (seed 42) | 0.477 (+0.011) | 0.161 (−0.008) |
| 판정 | 문턱 (+0.02) 아래 · 부작용 — DB IoU −0.087 | 문턱 안 (차이 없음) |

## 들어 있는 것 (`v6/cv/`)

| 폴더 · 파일 | 무엇 |
|---|---|
| `summary.{md,csv,json}` · `curves.png` | 이 실행의 fold 요약 |
| `<fold>/run.json` · `curve.csv` · `class_curves.png` · `result.json` | 설정 · 학습 곡선 · 끝났을 때의 값 |
| `<fold>/norm_set.json` | 어느 보정 세트로 학습했는가 |
| `<fold>/eval_{native,resized}_last/` | 검증 레이어에서의 채점 (`native` = 원본 해상도, `resized` = 1036²) |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- `inlayer` 에서 Over Melting 이 오르고 (0.181 → 0.348) Debris 가 내렸다 (0.466 → 0.379 — 소스 BJ21 에서 PS 와 헷갈린다). 1036² 에서는 차이가 없다.
- **이 모델에는 같은 보정을 건 사진을 넣어야 한다.** v8 의 채점은 이것을 확인하지만, 사진을 직접 읽는 다른 스크립트는 보정을 걸지 않는다.
- 안쪽의 `v6/` 는 v8 이 v6 · v7 의 코드를 불러 써서 끼는 것이다.
- 해석은 [../../PLAN_v8.md](../../PLAN_v8.md) §9.5, 실행법은 [../../docker/README.md](../../docker/README.md). 위로: [../README.md](../README.md)
