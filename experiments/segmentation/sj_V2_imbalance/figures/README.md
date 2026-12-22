# sj_V2 (클래스 불균형 — 손실) — 그림 · 결과

2026-12-19 밤에 실행 일곱을 띄웠다 (GPU 한 대 × 4 장 × 10,000 step 의 "동시 방식" — 기준선 J 의 0.218 · 0.471 과 바로 견줄 수 없고, 같은 조건의 대조군 `J-1gpu-frozen-w10` 과 견준다. 전부 사람 GT 만 학습).
**손실을 바꾼 것 (CE + Tversky · CE + Lovász) 은 기준선의 가중 CE 를 넘지 못했다** — CE + Tversky 는 두 seed 에서 HBNU 는 대조군과 같고 (0.179 → 0.179 · 0.206 → 0.206) 기존 GT 는 둘 다 내렸다 (−0.026 · −0.042 — DB · OM 두 클래스), CE + Lovász (seed 하나) 는 대조군의 seed 차이 (HBNU 0.027 · 기존 GT 0.010) 안이다. 공통으로 나온 것은 덜 칠한다는 것이다 — 헛짚은 객체가 레이어당 9 – 14 개 줄고 재현율이 0.01 – 0.07 내린다.
**SoMA 는 기존 GT 22 장에서 올랐고 (결함 mIoU 0.427 · 0.417 → 0.475 · 0.488 — 큰 몫은 소스 `v2021_LPBF` 의 IS / PS 를 가려낸 것이라 두 클래스를 합쳐 세거나 빼면 +0.02 – +0.07), 본 적 없는 HBNU 공정 43 장에서는 그대로다** (0.179 · 0.206 → 0.181 · 0.151 — 뒤의 0.151 은 PS 를 IS 라 부른 것이고, 두 클래스를 합쳐 세면 일곱 실행이 0.270 – 0.284 다).
**2026-12-19 저녁에 덧붙임 — 이 오름은 정식 조건 (GPU 4대 × 4 장) 에서 확인되지 않았다**: 같은 조건의 기준선 J 와 견주면 SoMA 는 기존 GT 0.471 → 0.458 · HBNU 0.218 → 0.222 로 같다 (`../../sj_V1_soma/README.md` 의 "정식 조건의 결과"). 동시 방식의 대조군이 덜 학습된 상태였던 것이다 — 아래의 SoMA 쪽 숫자는 그 대조군과 견준 기록이다.
자세한 것은 [code/overnight_check_2026-12-19/summary.md](code/overnight_check_2026-12-19/summary.md) · [breakdown.md](code/overnight_check_2026-12-19/breakdown.md) (IS ↔ PS · 소스마다 · 1036²), [../README.md](../README.md) 의 "밤사이 실행 — 결과", 논의 페이지 ([../../sj_discussion_page/](../../sj_discussion_page/)) 의 "결과".

아래 표의 값은 원본 해상도 · fold 0 의 본 적 없는 레이어 · `last.pt` 이고, 채점 파일에서 옮겨 적은 것이다 (정본은 `metrics.json` · `recall_report.json`. `code/overnight_check_2026-12-19/write_run_readmes.py` 가 다시 쓴다).

<!-- runs:begin -->
| run 폴더 | 무엇 | 백본 | 손실 | HBNU 43 장 — 결함 mIoU (Δ 대조군) · 재현율 · 헛짚은 객체 / 장 | 기존 GT 22 장 — 〃 |
|---|---|---|---|---|---|
| [`…sjV2-J-1gpu-frozen-w10-s42/`](vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-s42/) | 대조군 — 얼린 백본 · 가중 CE (기준선의 손실) | 얼림 | 가중 CE (가중치 상한 10) | 0.179 · R 0.39 · 헛짚음 62 | 0.427 · R 0.72 · 헛짚음 88 |
| [`…sjV2-J-1gpu-frozen-w10-tv0.7-s42/`](vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-tv0.7-s42/) | 얼린 백본 · CE + Tversky (밤에 고른 손실) | 얼림 | CE + Tversky (FP 0.3 · FN 0.7) | 0.179 (-0.001) · R 0.36 · 헛짚음 51 | 0.402 (-0.026) · R 0.66 · 헛짚음 76 |
| [`…sjV2-J-1gpu-soma-w10-s42/`](vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-soma-w10-s42/) | SoMA · 가중 CE | SoMA | 가중 CE (가중치 상한 10) | 0.181 (+0.002) · R 0.36 · 헛짚음 48 | 0.475 (+0.048) · R 0.73 · 헛짚음 76 |
| [`…sjV2-J-1gpu-soma-w10-tv0.7-s42/`](vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-soma-w10-tv0.7-s42/) | SoMA · CE + Tversky | SoMA | CE + Tversky (FP 0.3 · FN 0.7) | 0.151 (-0.028) · R 0.32 · 헛짚음 37 | 0.488 (+0.061) · R 0.70 · 헛짚음 68 |
| [`…sjV2-J-1gpu-frozen-w10-lov-s42/`](vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-lov-s42/) | 얼린 백본 · CE + Lovász (둘째 후보) | 얼림 | CE + Lovász (1 : 1) | 0.205 (+0.026) · R 0.38 · 헛짚음 53 | 0.424 (-0.003) · R 0.68 · 헛짚음 77 |
| [`…sjV2-J-1gpu-frozen-w10-s43/`](vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-s43/) | 대조군을 seed 43 으로 (흔들림의 크기) | 얼림 | 가중 CE (가중치 상한 10) | 0.206 (+0.027) · R 0.40 · 헛짚음 62 | 0.417 (-0.010) · R 0.70 · 헛짚음 95 |
| [`…sjV2-J-1gpu-frozen-w10-tv0.7-s43/`](vitb14_reg_dpt_dual_sz1036_10cls_sjV2-J-1gpu-frozen-w10-tv0.7-s43/) | 얼린 백본 · CE + Tversky 를 seed 43 으로 | 얼림 | CE + Tversky (FP 0.3 · FN 0.7) | 0.206 (+0.026) · R 0.38 · 헛짚음 49 | 0.375 (-0.052) · R 0.63 · 헛짚음 81 |
<!-- runs:end -->

| 그 밖의 폴더 | 무엇 |
|---|---|
| [recall_report/](recall_report/) | 재현율 보고서 — run 마다 τ 를 옮긴 정밀도 · 재현율 · F2 · 객체 재현율 · 헛짚은 객체 (`recall_report.{json,md}`). 기준선 J 의 것도 여기 있다 |
| `compare/sz1036/` | sj 의 모든 실행 + 기준선의 비교 표 (`compare.md` · `compare.json`) |
| [soma_vs_control_2026-12-19/](soma_vs_control_2026-12-19/) | 검증 레이어에서 정답 · 대조군 둘 · SoMA 둘의 예측을 나란히 그린 것 (학습이 아니라 예측만) — 기존 GT 에서 SoMA 가 가장 많이 오른 레이어, HBNU 에서 IS · PS 의 정답이 가장 넓은 레이어 |
| [code/](code/) | 점검 기록 (그림이 아니다) — 불균형 조사 · 손실 넷의 1,000 step 시험 · 밤사이 실행의 요약 · HBNU 의 IS / PS 라벨 세기 |

run 폴더의 구성: `v6/cv/f0/{run.json, curve.csv, result.json, val-f0-{hbnu,legacy}_{native,resized}_last/metrics.json}` (SoMA 실행에는 `soma_curve.csv` 도). 폴더마다 `README.md` 가 있다.

꼬리표 읽는 법: `J` = 기존 GT + HBNU 를 섞어 학습 · `1gpu` = 동시 방식 · `frozen` / `soma` = 백본 · `w10` = 클래스 가중치의 상한 10 · `tv0.7` = CE + Tversky (놓침의 무게 0.7) · `lov` = CE + Lovász · `s42` / `s43` = seed.
