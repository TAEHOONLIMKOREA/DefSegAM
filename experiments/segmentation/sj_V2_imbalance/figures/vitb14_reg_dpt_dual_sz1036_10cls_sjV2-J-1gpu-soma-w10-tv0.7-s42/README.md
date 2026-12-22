# `vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-soma-w10-tv0.7-s42`

밤사이 실행 (2026-12-19 04:52 – , 사용자의 요청으로 Claude 가 띄운 일곱 가운데 하나) — **SoMA · CE + Tversky**.

- **학습 데이터**: 사람 GT 만 — 기존 GT 103 + HBNU 156 장 (fold 0 의 학습 몫). 생성 데이터와 DSCNN 예측은 쓰지 않았다.
- **백본**: SoMA (block 3–11 · rank 16 · fp32 · AWD 없음) — 더 학습한 가중치 2,052,864 개, lr 0.0001415 (decoder 의 0.5 배), weight decay 0.0001 고정
- **손실**: CE + Tversky (FP 0.3 · FN 0.7)
- **조건**: GPU 한 대 × 4 장 × 10,000 step ("동시 방식"), seed 42, 340분 (0.51 step/s). **기준선 J (GPU 4대 × 4 장) 의 0.218 · 0.471 과 바로 견줄 수 없다** — 한 step 에 사진을 1/4 만 본다. 같은 조건의 대조군 (`vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-s42`) 과 견준다.

## 채점 — fold 0 의 본 적 없는 레이어, `last.pt` (EMA 사본)

| 데이터 | 결함 mIoU (원본 해상도) | Δ 대조군 | 결함 mIoU (1036²) | 정밀도 | 재현율 | F2 | 객체 재현율 · 아무 결함 | 헛짚은 객체 / 장 | 칠한 결함 화소 ÷ 정답 |
|---|---|---|---|---|---|---|---|---|---|
| HBNU 43 장 | 0.151 | -0.028 | 0.150 | 0.416 | 0.323 | 0.276 | 0.383 · 0.793 | 36.7 | 1.09 |
| 기존 GT 22 장 | 0.488 | +0.061 | 0.535 | 0.656 | 0.696 | 0.658 | 0.575 · 0.728 | 68.2 | 1.11 |

클래스별 IoU (원본 해상도):

| 데이터 | IS | PS | RS | RH | SE | SP | OM | DB |
|---|---|---|---|---|---|---|---|---|
| HBNU 43 장 | 0.358 | 0.063 | 0.151 | 0.017 | 0.366 | 0.202 | 0.051 | 0.000 |
| 기존 GT 22 장 | 0.409 | 0.963 | 0.279 | 0.306 | 0.530 | 0.499 | 0.480 | 0.436 |

학습 중 검증 (1036², 두 데이터를 합친 65 장, EMA) 의 마지막 값: 결함 mIoU 0.356 — 위의 데이터별 · 원본 해상도 채점과 다른 값이다 (판정에는 위의 표를 쓴다).
백본이 움직인 정도 (‖ΔW‖ / ‖W‖, SoMA 를 건 층의 평균 · 최대): 0.0426 · 0.0722.

## 들어 있는 파일

- `v6/cv/f0/run.json` — 설정 · 학습 / 검증 목록 · 클래스 가중치, `curve.csv` — 250 step 마다의 학습 중 검증, `result.json` — 끝난 실행의 요약, `soma_curve.csv` — 백본이 움직인 정도
- `v6/cv/f0/val-f0-{hbnu,legacy}_{native,resized}_last/` — 채점 (`metrics.json` · `per_class_metrics.csv` · 혼동 행렬)
- 재현율 보고서는 `../recall_report/vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-soma-w10-tv0.7-s42__f0/` (τ 를 옮긴 정밀도 · 재현율 · F2 · 객체 재현율 · 헛짚은 객체)
- 가중치: `checkpoints/vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-soma-w10-tv0.7-s42/cv/f0/{last, best, last_raw}.pt` — **sj 의 채점 스크립트로만 읽는다** (`sj_V1_soma.inference.evaluate`)

## 알아 둘 것

- fold 하나 · seed 하나다. 같은 대조군을 seed 만 바꿔 다시 돌리면 결함 mIoU 가 HBNU 에서 0.027 · 기존 GT 에서 0.010 움직였다 — 그 안쪽의 차이는 효과로 읽지 않는다.
- HBNU 의 결함 mIoU 는 IS 와 PS 가 서로 바뀌는 정도에 크게 끌린다 (실행마다 다르다) — 두 클래스를 합쳐 센 값은 `../code/overnight_check_2026-12-19/breakdown.md` 에 있다.
- 일곱 실행을 함께 읽은 것: `../code/overnight_check_2026-12-19/summary.md` 와 논의 페이지의 "결과".
- 이 표의 값은 채점 파일에서 옮겨 적은 것이다 (정본은 `metrics.json` · `recall_report.json`). 이 파일은 `../code/overnight_check_2026-12-19/write_run_readmes.py` 가 쓴다.
