# v1_12cls — 첫 버전: 12 클래스, 2 단계 학습

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | DefSeg-AM 의 첫 모델. 얼린 DINOv2 ViT-S/14 + 직접 짠 DPT decoder 로, 레이어의 사진 두 장 (녹인 직후 · 도포 직후) 에서 결함을 화소 단위로 가른다 |
| 시기 | 2026 년 6월 (결과 문서 2026-06-14) |
| 상태 | **끝났다. 가중치는 지웠다** (2026-11-18 — 코드와 결과만 남았다) |
| 클래스 | ORNL 의 12 개 — 정상 2 (Powder · Printed) + 결함 10 |
| 학습 | 2 단계. S1 으로 미리 학습한 decoder 를 S2 가 이어받는다. GPU 1 대 |

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ (S2) | 기존 GT 의 LPBF 6 소스 — 5 소스로 학습, `v2022_Maraging` 으로 검증 |
| DSCNN 예측 (의사 라벨) | ✔ (S1) | ORNL 빌드 B2 – B5 로 학습, B1 으로 검증 |
| 생성 데이터 | ✘ | |

## 만든 모델

| run 이름 | 내용 | 가중치 |
|---|---|---|
| `vits14_dpt_dual_sz1036_1gpu_nanfix` | S1 → S2 | 지웠다 |

## 결과

- S1 (ORNL B1, **DSCNN 예측과의 일치**): 화소 정확도 0.978, mIoU 0.246 (12 클래스).
- S2 (사람 GT, 본 적 없는 소스 Maraging): 화소 정확도 0.687, mIoU 0.111.
- v1 · v2 · v3 를 같은 8 클래스로 줄여 B1 의 200 레이어에서 견주면 (DSCNN 예측과의 일치) v1 이 0.535 로 가장 높다 (v2 0.525 · v3 0.513). 차이는 작다.
- 이 버전의 "B1 점수" 는 사람 정답이 아니라 DSCNN 의 예측과 얼마나 같은가다.

## 이름 읽는 법

`vits14` = 백본 ViT-S/14 · `dpt` = decoder · `dual` = 사진 두 장 입력 · `sz1036` = 입력 1036² · `1gpu` · `nanfix` = 학습 중 loss 가 NaN 이 되던 문제를 고친 실행 ([DEBUG_HISTORY.md](DEBUG_HISTORY.md)).

## 남긴 것

이 버전이 만든 **이미지 캐시** `cache/resized_sz1036/<빌드>/visible_{0,1}.npy` 를 v3 · v4 가 그대로 쓴다. 지우면 v4 의 학습이 돌지 않는다.

## 더 볼 곳

- [README.md](README.md) (구조 · 클래스 · 실행), [PLAN.md](PLAN.md) (설계), [DEBUG_HISTORY.md](DEBUG_HISTORY.md) (학습 중 만난 문제)
- 실행: `scripts/run_*.sh` (compose 가 없다)
- 세 버전 비교: [../v3_10cls/RESULTS_v1_vs_v2_vs_v3.md](../v3_10cls/RESULTS_v1_vs_v2_vs_v3.md)
- 그림 · 수치: `figures/vits14_dpt_dual_sz1036_1gpu_nanfix/`
