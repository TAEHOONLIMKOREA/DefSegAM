# v5_gtonly — 사람 GT 만으로 학습 (DSCNN 예측을 뺀 첫 버전)

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | v4 의 클래스 · 모델 그대로, **DSCNN 예측을 학습에서 빼고 사람 GT 125 레이어만으로** 한 번에 학습한 버전. 검증도 떼어 둔 사람 GT 로 한다 |
| 시기 | 2026-11-16 – 17 (Soot → Spatter 판은 2026-11-20) |
| 상태 | 끝났다. fold 의 가중치만 남았다 (전부 학습한 가중치는 2026-11-23 에 지웠다) |
| 클래스 | 11 개 (v4 와 같다) |
| v4 에서 바뀐 것 | S1 이 없다 · decoder 를 무작위 초기값에서 10,000 step 학습 · EMA (가중치의 이동 평균) 0.999 · 검증을 사람 GT 의 fold 로 |

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ | 기존 GT 8 소스 125 레이어 (fold 마다 검증 몫을 뗀다) |
| DSCNN 예측 (의사 라벨) | ✘ | 학습 · 길이 · 모델 선정 어디에도 쓰지 않는다 (끝난 뒤의 참고 비교에서만 읽는다) |
| 생성 데이터 | ✘ | |

## 검증 fold 둘

- `inlayer` — 소스마다 레이어 다섯 중 하나를 뗀다 (103 학습 / 22 검증). 같은 빌드의 다른 레이어가 학습에 있어 **낙관적인 값** 이다.
- `loso_L21` — 장비 L21 의 20 레이어를 통째로 뗀다 (105 / 20). **본 적 없는 장비** 에서의 값이다.

## 만든 모델

| run 이름 | 내용 | 가중치 |
|---|---|---|
| `vitb14_reg_dpt_dual_sz1036_11cls_v5` | fold `inlayer` · `loso_L21` | `checkpoints/<run>/cv/<fold>/{best, last}.pt` |
| `vitb14_reg_dpt_dual_sz1036_11cls_v5-soot2sp` | Soot 주석을 Spatter 로 배운 판, fold `inlayer` | 같은 자리 |

## 결과 (결함 mIoU)

| 실행 | 1036² | 원본 해상도 |
|---|---:|---:|
| `inlayer` | 0.453 | 0.407 |
| `loso_L21` | 0.179 | 0.178 |
| `inlayer`, Soot → Spatter | 0.521 | 0.459 |

- S1 없이 사람 GT 125 레이어만으로 decoder 가 학습된다.
- 같은 22 레이어에서 v4 는 0.032 다 (v4 는 그 레이어를 학습에서 보았다).
- 본 적 없는 장비에서는 0.18 로 떨어진다.
- Soot 를 Spatter 로 배우면 Spatter 의 IoU 가 0.080 → 0.662 로 오른다. v6 와 견줄 때는 이 판을 쓴다.

## 더 볼 곳

- [PLAN_v5.md](PLAN_v5.md) (설계 · 용어 표)
- 실행: [docker/README.md](docker/README.md) (`DEFSEG_V5_PHASE`, `DEFSEG_V5_SOOT=spatter`)
- fold 요약: `figures/<run>/v5/cv/summary.md`
