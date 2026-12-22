# sanity — 풀런 전의 시험 실행 (3,040 step)

풀런 (100,000 step) 을 돌리기 전에 학습이 끝까지 도는지 · 손실이 내려가는지 · 표본 시트가 그려지는지를 본 짧은 실행이다 (2026-11-17). **그림의 질을 말해 주지 않는다** — 학습이 3% 진행된 모델이다.

| 파일 · 폴더 | 무엇 |
|---|---|
| `run.json` · `curve.csv` | 설정 · 손실 곡선 |
| `samples/step_00{1000,2000,3000,3040}.png` | 그때그때 그린 표본 시트 |
| `samples/sheet_step003040_seed7_g3.png` | `sample` phase 로 다시 그린 시트 (seed 7 · guidance 3) — 그 phase 가 도는지 본 것 |

풀런의 기록은 [../fill_w256/README.md](../fill_w256/README.md). 위로: [../README.md](../README.md)
