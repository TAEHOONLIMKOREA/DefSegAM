# figures — 여러 버전을 한 그림에 놓은 비교

같은 레이어에서 모든 버전을 견준 것이다. 기존 GT 의 검증 22 레이어에서는 v6 계열 (v6 · v7 · v8) 이 0.47 – 0.48 로 가장 높고 DSCNN 재구현 · v5 는 0.33 이다. HBNU 에서는 HBNU 를 배운 적 없는 모델이 모두 0.07 – 0.10 이다.

| 모델 | 기존 GT 검증 22 레이어 — 결함 mIoU | HBNU 199 레이어 — 결함 mIoU | ORNL 무작위 20 레이어 — DSCNN (ORNL) 과의 화소 일치 |
|---|---:|---:|---:|
| DSCNN 재구현 (논문의 클래스 가중치) — 사람 GT 만 | 0.335 | 0.071 | 0.9521 |
| v4 (서빙 모델) — DSCNN 예측으로 먼저 학습 → 사람 GT | 0.031 † | 0.076 | 0.9520 |
| v5 (Soot → Spatter) — 사람 GT 만, 11 클래스 | 0.333 | 0.067 | 0.9570 |
| v6 — 사람 GT 만, 새 클래스 체계 | 0.467 | 0.101 | 0.9580 |
| v7-W — v6 + 생성 세트 `w600_v1` | 0.479 | 0.097 | 0.9534 |
| v8-B — v6 + 밝기 맞춤 | 0.477 | 0.099 | 0.9577 |
| v9-GS S3 (배포용) — 생성 세트 → 기존 GT 전부 → HBNU 전부 | 0.137 † | 0.824 † | 0.9314 |

원본 해상도 · 마지막 가중치. **† = 그 레이어를 학습에서 본 모델 — 성능이 아니다** (같은 줄에서 견주지 않는다). 맨 오른쪽 열은 사람 GT 가 없는 사진에서 ORNL 이 배포한 DSCNN 예측과 얼마나 같은가이지 점수가 아니다.
fold 로 학습한 모델 (DSCNN 재구현 · v5 – v8) 은 `inlayer` fold 의 것이다.

| 폴더 | 무엇 | 만든 때 |
|---|---|---|
| [`compare_gt_all/`](compare_gt_all/README.md) | **사람 GT 와 나란히** — 기존 GT 검증 22 레이어 · HBNU 199 레이어에서 DSCNN 재구현 · v4 – v9 (위 표의 앞 두 열) | 2026-11-29 |
| [`compare_ornl_all/`](compare_ornl_all/README.md) | ORNL 빌드의 무작위 20 레이어에서 DSCNN (ORNL) 옆에 모든 버전을 나란히 (위 표의 마지막 열) | 2026-11-29 |
| [`compare_v3_v4_multi_build/`](compare_v3_v4_multi_build/README.md) | 옛 버전 v1 · v3 · v4 를 ORNL 빌드 셋에서 — DSCNN 예측을 기준으로 삼은 값 | 2026-06-17 |
| [`comparison_v1_v2_v3/`](comparison_v1_v2_v3/README.md) | 옛 버전 v1 · v2 · v3 를 Build 1 에서 — DSCNN 예측을 기준으로 삼은 값 | 2026-06-16 |
| [`native_v1_v2_v3/`](native_v1_v2_v3/README.md) | v1 · v2 · v3 의 예측을 각자의 클래스 그대로 그린 그림 10 장 (수치 없음) | 2026-06-17 |
| [`dscnn_vs_defsegam/`](dscnn_vs_defsegam/README.md) | DSCNN (ORNL) 과 v4 를 다섯 빌드에서 나란히 — 논문 · 학위논문에 쓴 그림 (수치 없음) | 2026-07-13 |

어느 한 실험의 것이 아닌 비교가 여기 있다 — 저장소 루트의 `scripts/` 가 만든다. 실험 하나의 결과는 그 실험 폴더의 `figures/` 에 있다.
