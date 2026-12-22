# 점검 기록 (그림이 아니다)

2026-12-19 에 한 번씩 돌린 스크립트와 그 결과. 저장소의 실행 경로가 아니다 — 다시 돌리려면 repo 의 부모 폴더에서
`PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=3 DefSeg_AM/venv/bin/python -B <스크립트>`.

| 폴더 | 무엇을 봤나 | 결과 |
|---|---|---|
| [equivalence_check_2026-12-19/](equivalence_check_2026-12-19/) | SoMA 를 건 모델의 처음 출력이 사전학습 모델과 같은가 · 얼린 block 에 gradient 가 없는가 · ckpt 왕복 · 메모리와 속도 | 같다 (특징 차이 ≤ 1e-4). fp32 는 gradient checkpointing 없이 32 GB 에 안 들어간다 |
| [precision_check_2026-12-19/](precision_check_2026-12-19/) | 백본을 bf16 으로 계산해도 SoMA 의 학습이 같은가 — 같은 배치의 gradient 비교, 300 step 시험 셋 | gradient 코사인 0.997 – 0.999 · 300 step 의 곡선이 fp32 와 같다 · 시간은 1/3 |
| [formal_check_2026-12-19/](formal_check_2026-12-19/) | 정식 조건 (GPU 4대 × 4 장) 의 SoMA + 가중 CE 를 같은 조건의 기준선 J 와 견준다 — 결함 mIoU · 클래스 · IS ↔ PS · 소스와 공정 · 재현율 · 칠한 양 (채점 결과만 읽는다). 실행이 끝난 뒤에 도는 `after_run.sh` 도 여기 있다 | **J 와 같다** — 결함 mIoU HBNU 0.218 → 0.222 · 기존 GT 0.471 → 0.458 (문턱 ±0.02 안). 덜 칠한다 (헛짚은 객체 52 → 39 · 73 → 66 개 / 장), 학습 시간 2.7 배 |

클래스 불균형의 조사 (클래스별 통계 · 기준선의 정밀도와 재현율 · logit 보정) 는 `sj_V2_imbalance/figures/code/imbalance_check_2026-12-19/` 에 있다.
