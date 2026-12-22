# vitb14_reg_dpt_dual_sz1036_10cls_v7-W-s42 — v7 의 생성 세트를 섞은 실행 (꼬리표 W, seed 42)

**생성 레이어를 학습에 섞은** v7 의 주 실험이다 (2026-11-19). 결과: 판정 값 T 는 두 fold 모두 기준선과 같고, `inlayer` 에서 RS 가 오르고 DB 가 내렸으며, `loso_L21` 에서 Spatter 가 0.196 → 0.064 로 내려갔다 (부작용 판정).

- 학습 데이터: 사람 GT (기존 GT) + **생성 세트 `w600_v1`** (생성 모델 `fill_w256` 이 라벨 맵으로 그린 레이어 600 장 — RS · RH · SE · DB 를 겨냥)
- 그 밖의 설정은 v6 와 같다 (10 클래스, 10,000 step, GPU 4대). 걸린 시간: `inlayer` 10,000 step · 118분 · `loso_L21` 10,000 step · 119분
- fold: `inlayer` · `loso_L21`

## 결과

| 채점 폴더 | 어디서 잰 것인가 | 레이어 | 결함 mIoU | mIoU |
|---|---|---:|---:|---:|
| `v6/cv/inlayer/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 22 | 0.479 | 0.567 |
| `v6/cv/inlayer/eval_resized_last/` | 검증 레이어 — 본 적 없는 레이어 (1036²) | 22 | 0.546 | 0.620 |
| `v6/cv/loso_L21/eval_native_last/` | 검증 레이어 — 본 적 없는 레이어 (원본 해상도) | 20 | 0.143 | 0.322 |
| `v6/cv/loso_L21/eval_resized_last/` | 검증 레이어 — 본 적 없는 레이어 (1036²) | 20 | 0.144 | 0.324 |

fold 를 합쳐 기준선과 견준 표와 판정은 [../compare/README.md](../compare/README.md).

## 들어 있는 것 (`v6/cv/`)

| 폴더 · 파일 | 무엇 |
|---|---|
| `summary.{md,csv,json}` · `curves.png` | 이 실행의 fold 요약 |
| `<fold>/run.json` · `curve.csv` · `class_curves.png` · `result.json` | 설정 · 학습 곡선 · 끝났을 때의 값 |
| `<fold>/eval_{native,resized}_last/` | 검증 레이어에서의 채점 (`native` = 원본 해상도, `resized` = 1036²) |
| `<fold>/domain_curve.csv` | 사람 GT 와 생성 레이어의 손실을 따로 적은 곡선 |
| `inlayer/gt_val22_last/` | 검증 22 레이어에서 사람 GT 와 v4 · v5 · v6 · v7 을 나란히 놓은 비교 (`summary.md`) |
| `inlayer/ornl_random20_last/` | ORNL 빌드의 무작위 레이어에서 DSCNN · v4 · v5 · v6 · v7 을 나란히 (사람 GT 가 없다 — 참고용) |
| `inlayer/ornl_random20_last_dscnn_reimpl_sqrtw/` | 위에 DSCNN 재구현의 열을 더한 것 (`dscnn` 실험이 만들었다) |

채점 폴더 안: `metrics.json` (mIoU 등) · `per_class_metrics.csv` (클래스별 IoU · 정밀도 · 재현율) · `confusion_matrix.csv` · `confusion_counts.npy` · `confusion_row_normalized.png` (혼동 행렬).

## 알아 둘 것

- 안쪽의 `v6/` 는 v7 이 v6 의 학습 · 채점 코드를 불러 써서 끼는 것이다 — 내용은 이 실행의 결과다.
- 생성 세트 `w600_v1` 은 2026-11-27 에 지웠다 — 이 실행을 그대로 다시 돌릴 수 없다. 세트의 점검 기록은 `experiments/generators/gen_photo/only_ornl_gt/figures/sets/` 에 있다.
- 계획과 해석은 [../../PLAN_v7.md](../../PLAN_v7.md), 실행법은 [../../docker/README.md](../../docker/README.md). 위로: [../README.md](../README.md)
