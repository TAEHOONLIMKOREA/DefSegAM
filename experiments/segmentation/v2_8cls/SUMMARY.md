# v2_8cls — 8 클래스, 소스를 하나씩 떼는 교차검증

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | v1 의 모델 그대로, 클래스를 8 개로 줄이고 증강을 늘린 뒤 **사람 GT 의 소스 (장비 · 재료) 를 하나씩 떼어 8 번 검증** 한 버전 |
| 시기 | 2026-06-14 |
| 상태 | **끝났다. 가중치는 지웠다** (2026-11-18 — 교차검증 요약 `cv_summary.json` 은 남았다) |
| 클래스 | 8 개 — Recoater Hopping 과 Streaking 을 하나로 합치고, Incomplete Spreading · Misprint · Under Melting 을 뺐다 |
| v1 에서 바뀐 것 | 증강 (90° 회전 · 반전 · 밀기 · 잡음 · 밝기 이동), EMA (가중치의 이동 평균) 0.9999, Binder Jet 2 소스 추가, 8-fold |

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ (S2) | 기존 GT 8 소스 (LPBF 6 + Binder Jet 2). fold 마다 7 소스로 학습, 1 소스로 검증 |
| DSCNN 예측 (의사 라벨) | ✔ (S1) | ORNL 빌드 B2 – B5 로 학습, B1 으로 검증 |
| 생성 데이터 | ✘ | |

## 만든 모델

| run 이름 | 내용 | 가중치 |
|---|---|---|
| `vits14_dpt_dual_sz1036_8cls_v2` | S1 하나 + S2 의 fold 8 개 | 지웠다 |

## 결과

- **본 적 없는 소스에서의 사람 GT 점수** (8 fold 평균): 화소 정확도 0.894, mIoU 0.253.
  LPBF 소스 6 곳은 평균 0.288, Binder Jet 2 곳은 0.145 — 장비 종류가 다르면 절반으로 떨어진다.
- Super-Elevation 을 처음으로 배웠다 (v1 은 0 — `v2021_LPBF` fold 에서 0.70).
- Over Melting · Debris 는 거의 배우지 못했다 (자료가 적다).
- S1 의 mIoU 는 0.368 로 v1 (0.246) 보다 높아 보이지만, 0 점이던 클래스를 뺀 탓이 크다. 같은 클래스끼리 견주면 v1 과 같은 수준이다.

## 더 볼 곳

- [README.md](README.md) (구조 · v1 과의 차이), [PLAN_v2.md](PLAN_v2.md) (설계), [RESULTS_v1_vs_v2.md](RESULTS_v1_vs_v2.md) (fold 별 표)
- 실행: [docker/README.md](docker/README.md)
- 그림 · 수치: `figures/vits14_dpt_dual_sz1036_8cls_v2/`
