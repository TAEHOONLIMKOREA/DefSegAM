# pretrain_dscnn_all_s512 — 1 단계 (DSCNN 예측의 모든 층)

> 수치는 2026-12-14 에 `held_check/step_030000/held_check.{md,json}` 에서 옮겨 적었다.

| | |
|---|---|
| 학습 자료 | **ORNL 빌드 B2 – B5 의 DSCNN 예측 (pseudo label) 13,982 층** — 사람이 칠한 것이 아니다. 부품 배치는 CAD. 사람 GT · 생성 데이터 · 사진은 쓰지 않는다 |
| 받은 결함 | RS · RH · SE · SP · OM · DB (실제로 있는 것은 Spatter — 모든 층, 판의 5.15% — 와 RS 1.48%. IS · PS · RH 는 0 층) |
| 설정 | 무작위 초기값에서 30,000 step · lr 1e-4 · GPU 2대 × batch 8 · EMA 0.9999 |
| 돈 때 | 2026-12-13 21:22 – 22:55 (93.5분, GPU 한 대에 19.2 GB) |
| 모델 | `checkpoints/gen_label_dscnn_pretrain_gt_finetune/pretrain_dscnn_all_s512/` — **맵을 만드는 데 쓰는 모델이 아니다** (2 단계의 출발 가중치) |

## 이 모델이 그리는 것 (뺀 사람 GT 65 장의 배치, guidance 2 — 사람 GT 를 본 적이 없다)

- **Spatter 를 DSCNN 처럼 그린다**: 판의 2.94% (진짜 0.18%) · 조각 174 개 · 큰 조각에 든 몫 0.85 · 양은 진짜의 4.4 배. 부품을 둘러싼 넓은 덩어리다 (`held_check/step_030000/spatter.png`).
- **스위치를 듣지 않는다**: Spatter 는 꺼도 모든 맵에 (1.00), RS 는 0.89 에 나온다 — DSCNN 예측에는 Spatter 가 거의 모든 층에 있어 "끈" 본보기가 없다.
- RS 는 진짜의 1.3 배, IS · PS · RH · SE · OM 은 0 (자료에 없거나 거의 없다 — 정상).
- 암기: 가장 닮은 학습 맵과의 겹침 평균 0.27 · 최대 0.49.

이 버릇이 2 단계에서 얼마나 남는가는 [`finetune_gt_s512`](../finetune_gt_s512/README.md) 의 "저장 시점마다" 에 있다.

## 들어 있는 것

`run.json` · `curve.csv` · `samples/step_NNNNNN.png` (13 줄 — 앞의 9 줄은 뺀 사람 GT 의 배치, 뒤의 4 줄은 DSCNN 의 학습 층) · `samples.csv` · `held_check/step_030000/`.
