# v3_10cls — 10 클래스, 사람 GT 전부 학습, GPU 4 대

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | v2 의 모델 그대로, 클래스를 10 개로 되돌리고 **교차검증 없이 사람 GT 8 소스를 전부 학습** 한 버전 |
| 시기 | 2026-06-16 |
| 상태 | **끝났다. 가중치는 지웠다** (2026-11-18) |
| 클래스 | 10 개 — v2 에서 합쳤던 Recoater Hopping · Streaking 을 다시 나누고 Incomplete Spreading 을 되살렸다 |
| v2 에서 바뀐 것 | 검증을 ORNL B1 하나로, GPU 4 대 (DDP), 증강에서 90° · 270° 회전을 뺌. 예측을 규칙으로 고치는 후처리 (부품에서 먼 SE · Swelling → Debris) 는 v2 의 것 그대로다 |

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ (S2) | 기존 GT 8 소스 전부 (떼어 둔 것이 없다) |
| DSCNN 예측 (의사 라벨) | ✔ (S1 · 검증) | ORNL 빌드 B2 – B5 로 학습. **검증도 B1 의 DSCNN 예측** 이다 |
| 생성 데이터 | ✘ | |

## 만든 모델

| run 이름 | 내용 | 가중치 |
|---|---|---|
| `vits14_dpt_dual_sz1036_10cls_v3` | S1 → S2 | 지웠다 |

## 결과

- v1 · v2 · v3 를 같은 8 클래스로 줄여 B1 의 200 레이어에서 견준 값 (**DSCNN 예측과의 일치**, mIoU): S1 0.503 → S2 0.513. v1 0.535 · v2 0.525 보다 조금 낮다.
- 세 버전 모두 S2 (사람 GT 학습) 가 올린 것은 Swelling 과 Spatter 뿐이다.
- B1 에는 Debris · Super-Elevation · Over Melting 의 화소가 없어 이 셋은 잴 수 없었다.
- 사람 GT 를 전부 학습했으므로 **본 적 없는 사람 GT 에서의 점수는 없다**.

## 더 볼 곳

- [README.md](README.md) (구조 · v2 와의 차이), [PLAN_v3.md](PLAN_v3.md) (설계), [RESULTS_v1_vs_v2_vs_v3.md](RESULTS_v1_vs_v2_vs_v3.md) (세 버전 비교)
- 실행: [docker/README.md](docker/README.md)
- 그림 · 수치: `figures/vits14_dpt_dual_sz1036_10cls_v3/`, 세 버전을 한 그림에 놓은 것은 `../figures/comparison_v1_v2_v3/`
