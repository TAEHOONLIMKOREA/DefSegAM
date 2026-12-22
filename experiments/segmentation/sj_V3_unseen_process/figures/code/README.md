# sj_V3 의 `figures/code/` — 그림이 아닌 것 (점검 폴더)

| 폴더 | 들어 있는 것 |
|---|---|
| `gap_check_2026-12-19/` | `gap_check.py` (기준선 J 의 fit / 본 적 없는 레이어 · 넣는 방법 여섯) → `gap_check.{json,md}`, `gap_panels.py` → `gap_panels_{om,rs}.png`, `rs_width.py` → `rs_width.json`, `robust_metrics.py` → `robust_metrics.{md,json}` (지금까지의 실행을 세 지표로 다시 센 것), `tau_any_check.py` → `tau_any_check.{md,json}` (τ 를 옮겨 다시 센 것) |
| `backbone_probe_check_2026-12-19/` | `backbone_probe.py` (얼린 백본 다섯 구성 × 탐침 둘 × seed 둘) → `backbone_probe.{json,md}`, `probe_tau.py` → `probe_tau.{md,json}` (두 백본을 τ 를 옮겨 다시 센 것), `train_speed.py` → `train_speed.json` (학습 step 시간) |
| `bottleneck_check_2026-12-20/` | 본 적 없는 공정에서 점수를 잃는 곳 — 데이터의 특성과 싼 시험들 (그 폴더의 `README.md`): `error_budget` (오류를 이름 · 놓침 · 헛짚음으로) · `class_appearance` · `om_part_level` · `om_vs_se_exposure` · `om_sheet` (OM 을 사진으로) · `rule_checks` · `rs_row_prior` (학습 없는 규칙) · 탐침 넷 `feature_norm_probe` (표준화) · `nn_residual_probe` (AD 식 잔차 특징) · `process_curve_probe` (공정 수) · `calib_probe` (그 공정의 라벨 한두 장) |

모두 저장소의 코드 (sj_V1 의 모델 읽기 · sj_V2 의 재현율 채점 · v6 의 데이터 읽기 · v9 의 fold 목록) 를 임포트해 호스트에서 돈다 — 실행법은 각 스크립트의 머리말.
로그: `logs/sj_V3/`.
