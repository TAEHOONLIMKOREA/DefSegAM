# figures — v4 (11 클래스 · ViT-B/14 · 서빙 중인 모델)

실행은 하나다 (2026-06-17). 세 채점 모두 정답이 DSCNN 예측이라, 값은 "DSCNN 과 얼마나 같은가" 다 — 2 단계 (사람 GT 로 이어 학습) 를 거쳐도 거의 그대로다.

| 채점 폴더 | 모델 | 어디서 잰 것인가 | 화소 정확도 | Powder IoU | Printed IoU | 결함 IoU |
|---|---|---|---:|---:|---:|---:|
| `v4/stage1/confusion/` | 1 단계 | ORNL Build 1 (검증) — 정답은 DSCNN 예측 | 0.974 | 0.973 | 0.911 | 0.138 (5) |
| `v4/stage1/confusion_train/` | 1 단계 | ORNL Build 2 – 5 (학습한 빌드) | 0.940 | 0.935 | 0.880 | 0.484 (9) |
| `v4/stage2/confusion/` | 2 단계 | ORNL Build 1 — 정답은 DSCNN 예측 | 0.976 | 0.974 | 0.914 | 0.153 (5) |

`결함 IoU` = 정답 화소가 있는 결함 클래스의 IoU 평균 (괄호 = 그런 클래스의 수) — 이 표를 만들며 `per_class_metrics.csv` 에서 계산했다. 클래스의 수가 버전마다 달라 버전끼리 그대로 견줄 수는 없다.

| 폴더 | 무엇 |
|---|---|
| [`vitb14_reg_dpt_dual_sz1036_11cls_v4/`](vitb14_reg_dpt_dual_sz1036_11cls_v4/README.md) | v4 의 하나뿐인 실행 — 채점 셋 · Build 1 의 예측 그림 12 장 |
