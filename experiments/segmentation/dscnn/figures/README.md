# figures — DSCNN 재구현 (논문의 네트워크를 사람 GT 만으로 학습)

다시 만든 DSCNN 을 사람 GT 만으로 학습하면 검증 22 레이어에서 0.335 (논문의 클래스 가중치) · 0.398 (v6 의 가중치) 다 — 같은 레이어의 v6 는 0.467. 길게 학습해도 오르지 않았다 (v6 의 가중치: 10 epoch 0.410 → 100 epoch 0.398).

| run 폴더 | 클래스 가중치 | epoch | 결함 mIoU — 원본 해상도 / 1036² (마지막 가중치) | (검증 점수가 가장 높았던 가중치) |
|---|---|---:|---:|---:|
| [`dscnn_native_10cls_gt-s42/`](dscnn_native_10cls_gt-s42/README.md) | 논문의 것 (중앙값 빈도) | 100 (풀런) | 0.335 / 0.367 | 0.346 / 0.365 |
| [`dscnn_native_10cls_gt-sqrtw-s42/`](dscnn_native_10cls_gt-sqrtw-s42/README.md) | v6 의 것 (`sqrt_inv`) | 100 (풀런) | 0.398 / 0.448 | 0.439 / 0.464 |
| [`dscnn_native_10cls_gt-pilot10-mix-s42/`](dscnn_native_10cls_gt-pilot10-mix-s42/README.md) | 논문의 것 (중앙값 빈도) | 10 (시험 실행) | 0.235 / 0.249 | – / – |
| [`dscnn_native_10cls_gt-pilot10-mix-sqrtw-s42/`](dscnn_native_10cls_gt-pilot10-mix-sqrtw-s42/README.md) | v6 의 것 (`sqrt_inv`) | 10 (시험 실행) | 0.410 / 0.418 | – / – |
| 견줄 값 — v6 (`inlayer`, 같은 22 레이어) | | | 0.467 / 0.533 | |

HBNU 사람 GT 의 검증 43 레이어 (두 모델 다 배운 적 없는 장비, 원본 해상도, 2026-12-17) 에서는 논문의 가중치 0.101 · v6 의 가중치 0.077 · v6 0.102 다.

`inlayer` fold · seed 42. ORNL 이 배포한 DSCNN 예측이 아니라 **여기서 다시 만들어 학습한 DSCNN** 의 결과다 — 검증 레이어와 채점 방법은 v6 와 같다.
실행 이름은 `dscnn_native_10cls_gt[-<꼬리표>]-s<seed>` (`sqrtw` = v6 의 클래스 가중치, `pilot10-mix` = 풀런 전의 10 epoch 시험).
