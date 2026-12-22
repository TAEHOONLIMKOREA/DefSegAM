# `vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-tv0.7-s43`

밤사이 실행 (2026-12-19 04:52 – , 사용자의 요청으로 Claude 가 띄운 일곱 가운데 하나) — **얼린 백본 · CE + Tversky 를 seed 43 으로**.

- **학습 데이터**: 사람 GT 만 — 기존 GT 103 + HBNU 156 장 (fold 0 의 학습 몫). 생성 데이터와 DSCNN 예측은 쓰지 않았다.
- **백본**: 얼림 (DINOv2 ViT-B/14 reg, 전부 얼림)
- **손실**: CE + Tversky (FP 0.3 · FN 0.7)
- **조건**: GPU 한 대 × 4 장 × 10,000 step ("동시 방식"), seed 43, 126분 (1.47 step/s). **기준선 J (GPU 4대 × 4 장) 의 0.218 · 0.471 과 바로 견줄 수 없다** — 한 step 에 사진을 1/4 만 본다. 같은 조건의 대조군 (`vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-s42`) 과 견준다.

## 채점 — fold 0 의 본 적 없는 레이어, `last.pt` (EMA 사본)

| 데이터 | 결함 mIoU (원본 해상도) | Δ 대조군 | 결함 mIoU (1036²) | 정밀도 | 재현율 | F2 | 객체 재현율 · 아무 결함 | 헛짚은 객체 / 장 | 칠한 결함 화소 ÷ 정답 |
|---|---|---|---|---|---|---|---|---|---|
| HBNU 43 장 | 0.206 | +0.026 | 0.205 | 0.388 | 0.382 | 0.342 | 0.430 · 0.793 | 49.3 | 1.24 |
| 기존 GT 22 장 | 0.375 | -0.052 | 0.464 | 0.518 | 0.627 | 0.554 | 0.556 · 0.718 | 80.5 | 1.13 |

클래스별 IoU (원본 해상도):

| 데이터 | IS | PS | RS | RH | SE | SP | OM | DB |
|---|---|---|---|---|---|---|---|---|
| HBNU 43 장 | 0.405 | 0.450 | 0.145 | 0.001 | 0.386 | 0.217 | 0.041 | 0.000 |
| 기존 GT 22 장 | 0.266 | 0.928 | 0.195 | 0.294 | 0.450 | 0.480 | 0.191 | 0.197 |

학습 중 검증 (1036², 두 데이터를 합친 65 장, EMA) 의 마지막 값: 결함 mIoU 0.344 — 위의 데이터별 · 원본 해상도 채점과 다른 값이다 (판정에는 위의 표를 쓴다).

## 들어 있는 파일

- `v6/cv/f0/run.json` — 설정 · 학습 / 검증 목록 · 클래스 가중치, `curve.csv` — 250 step 마다의 학습 중 검증, `result.json` — 끝난 실행의 요약
- `v6/cv/f0/val-f0-{hbnu,legacy}_{native,resized}_last/` — 채점 (`metrics.json` · `per_class_metrics.csv` · 혼동 행렬)
- 재현율 보고서는 `../recall_report/vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-tv0.7-s43__f0/` (τ 를 옮긴 정밀도 · 재현율 · F2 · 객체 재현율 · 헛짚은 객체)
- 가중치: `checkpoints/vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-tv0.7-s43/cv/f0/{last, best, last_raw}.pt` — **sj 의 채점 스크립트로만 읽는다** (`sj_V1_soma.inference.evaluate`)

## 알아 둘 것

- fold 하나 · seed 하나다. 같은 대조군을 seed 만 바꿔 다시 돌리면 결함 mIoU 가 HBNU 에서 0.027 · 기존 GT 에서 0.010 움직였다 — 그 안쪽의 차이는 효과로 읽지 않는다.
- HBNU 의 결함 mIoU 는 IS 와 PS 가 서로 바뀌는 정도에 크게 끌린다 (실행마다 다르다) — 두 클래스를 합쳐 센 값은 `../code/overnight_check_2026-12-19/breakdown.md` 에 있다.
- 일곱 실행을 함께 읽은 것: `../code/overnight_check_2026-12-19/summary.md` 와 논의 페이지의 "결과".
- 이 표의 값은 채점 파일에서 옮겨 적은 것이다 (정본은 `metrics.json` · `recall_report.json`). 이 파일은 `../code/overnight_check_2026-12-19/write_run_readmes.py` 가 쓴다.
