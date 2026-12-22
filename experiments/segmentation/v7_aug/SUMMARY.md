# v7_aug — v6 에 생성 레이어를 섞어 학습

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | v6 의 학습 데이터에 **생성 모델이 그린 레이어** 를 한 묶음 더 섞으면 드문 결함의 점수가 오르는지 본 실험. 생성 레이어 = `gen_photo/only_ornl_gt` 의 모델 `fill_w256` 이 라벨 맵대로 그린 사진 두 장 |
| 시기 | 2026-11-18 – 19 |
| 상태 | 첫 실행 W (seed 하나) 는 **효과 없음**. 2026-12-15 에 새 생성 데이터셋 500 장을 섞은 빠른 확인 `gen500leak` 을 돌렸다 (검증이 새는 실행 — 증거가 아니다) |
| 클래스 | v6 와 같다 (10 개). 생성 레이어에 넣는 결함은 RS · DB · SE · RH |
| 코드 | v6 를 복사하지 않고 **불러 쓴다**. 이 폴더에 있는 것은 더한 부분뿐이다 |

코드와 옛 문서는 생성 레이어 · 세트를 "합성 (synth)" 이라 부른다. 같은 것이다.

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ | 기존 GT (fold 의 학습 몫) |
| DSCNN 예측 (의사 라벨) | ✘ | |
| 생성 데이터 | ✔ (꼬리표 W 만) | 세트 `w600_v1` 600 장 — ORNL B3 · B4 · B5 의 부품 배치 위에 결함을 규칙으로 놓고 사진을 그린 것 |

## 만든 모델

run 이름은 `vitb14_reg_dpt_dual_sz1036_10cls_v7-<꼬리표>-s<seed>`. 꼬리표 `N` = 생성 데이터 없는 기준선, `W` = `w600_v1` 을 섞은 것.

| run | fold | 비고 |
|---|---|---|
| `…_v7-N-s42` | `loso_L21` | 기준선. seed 42 의 `inlayer` 기준선은 v6 의 실행을 그대로 쓴다 |
| `…_v7-N-s43`, `…_v7-N-s44` | `inlayer` · `loso_L21` | 기준선 |
| `…_v7-W-s42` | `inlayer` · `loso_L21` | 생성 세트를 섞은 실행 |
| `…_v7-gen500leak-s42` | `inlayer` | `Data/Generated` 의 생성 데이터셋 500 장 (HBNU 장비의 모습) 을 그대로 섞은 빠른 확인. 기존 GT 22 장 0.467 → 0.482 (거의 IS 만 오름) · HBNU 43 장 0.102 → 0.148. 사진 모델이 검증 레이어를 봤다 — [기록](figures/vitb14_reg_dpt_dual_sz1036_10cls_v7-gen500leak-s42/README.md) |

## 결과 (원본 해상도)

T = 대상 클래스 (RS · RH · SE · DB) 의 IoU 평균.

| fold | 기준선 T (seed 셋의 평균 · σ) | W 의 T | 판정 |
|---|---:|---:|---|
| `inlayer` | 0.453 · 0.004 | 0.447 | 차이 없음 |
| `loso_L21` (본 적 없는 장비) | 0.173 · 0.015 | 0.171 | 차이 없음 + 부작용 |

- `inlayer`: RS 가 올랐고 (0.260 → 0.306) DB 가 내렸다. 결함 mIoU 는 0.467 → 0.479.
- `loso_L21`: Spatter 를 잃었다 (0.196 → 0.064).

## 지금 다시 돌리려면

세트 `w600_v1` 은 2026-11-27 에 지웠다. W 실행을 다시 하려면 `gen_photo/only_ornl_gt` 의 compose 로 세트부터 만든다 (같은 명령이면 같은 세트 — GPU 2 대 70분).

## 이 폴더의 다른 계획

[PLAN_AUG.md](PLAN_AUG.md) — 사람 GT 의 증강을 넓히는 계획 (2026-11-20). 계획만 있고 코드는 없다.

## 더 볼 곳

- [PLAN_v7.md](PLAN_v7.md) (설계 · 판정 규칙 · "구현 상태" 에 결과)
- 실행: [docker/README.md](docker/README.md) (`DEFSEG_V7_PHASE`, `DEFSEG_V7_VARIANT`, `DEFSEG_V7_RUNS`)
- 비교 표: `figures/compare/sz1036/{inlayer, loso_L21}.md`
- 생성 모델: [../../generators/gen_photo/only_ornl_gt/SUMMARY.md](../../generators/gen_photo/only_ornl_gt/SUMMARY.md)
