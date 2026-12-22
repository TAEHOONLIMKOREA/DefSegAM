# 점검 기록 (그림이 아니다)

| 폴더 | 무엇을 봤나 | 결과 |
|---|---|---|
| [imbalance_check_2026-12-19/](imbalance_check_2026-12-19/) | 두 사람 GT 의 클래스별 화소 · 레이어 · 객체 크기, 기준선 J 의 정밀도 · 재현율, 가중치의 치우침을 logit 에서 걷어 보기, 손실의 시간 | 작은 클래스는 놓치기보다 넉넉하게 칠한다. 치우침을 절반 걷으면 결함 mIoU 가 기존 GT +0.022 · HBNU +0.006 — 그 대신 재현율이 내려간다 (`../recall_report/` 에서 다시 쟀다) |
| [loss_pilot_check_2026-12-19/](loss_pilot_check_2026-12-19/) | 손실 넷 (가중 CE 상한 10 · 상한 3 · CE + Lovász · CE + Tversky) 의 1,000 step 시험 — GPU 한 대 × 4 장, 얼린 백본, 같은 seed | 학습 중 검증 0.249 · 0.250 · 0.256 · 0.260. Tversky 는 같은 재현율에서 CE 와 정밀도가 같고, Lovász 는 낮고, 상한 3 은 재현율을 잃는다. 차이는 전부 작다 — 방향만 본 것 |
| [overnight_check_2026-12-19/](overnight_check_2026-12-19/) | 밤사이 실행 일곱 (얼린 백본 · SoMA × 기준선의 손실 · CE + Tversky, 둘째 후보 CE + Lovász, seed 43 둘 — GPU 한 대 × 4 장 × 10,000 step) 의 채점을 한 표로, 차이가 어디서 오는가 (IS ↔ PS · 소스마다 · 1036²), run 폴더의 README 쓰기 | 손실은 대조군을 넘지 못했다 (CE + Tversky 는 두 seed 에서 HBNU 는 같고 기존 GT 는 −0.026 · −0.042, CE + Lovász 는 seed 의 흔들림 안 — 덜 칠할 뿐). SoMA 는 기존 GT 에서 +0.05 – +0.07 (IS · PS 를 합쳐 세거나 빼면 +0.02 – +0.07 — 큰 몫이 한 소스의 IS / PS), HBNU 에서는 그대로. HBNU 의 결함 mIoU 는 IS ↔ PS 의 뒤바뀜에 끌리고 정답 쪽도 갈린다 (`summary.md` · `breakdown.md` · `hbnu_is_ps_labels.md` · `per_layer_counts.md`) |
