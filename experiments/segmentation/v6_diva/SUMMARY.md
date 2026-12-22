# v6_diva — DIVA 의 새 클래스 체계 10 개, 사람 GT 전용 (이후 버전의 기준선)

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | v5 의 학습 방식 그대로, 클래스를 **DIVA 의 레이블 체계 `pbf-2026.11`** 로 바꾼 버전. v7 · v8 · v9 가 이 버전의 코드를 불러 쓰고, 이 버전의 점수가 기준선이다 |
| 시기 | 2026-11-17 – 18 |
| 상태 | 끝났다. 가중치가 있다. DIVA 내보내기를 직접 읽는 쪽 (P1) 은 만들지 않았다 — HBNU 데이터는 v9 가 읽는다 |
| 클래스 | 10 개 — 정상 2 (Powder · Printed) + 결함 8: IS (Incomplete Spreading) · PS (Powder Slumping) · RS (Recoater Streaking) · RH (Recoater Hopping) · SE (Super Elevation) · SP (Spatter) · OM (Over Melting) · DB (Debris) |
| v5 에서 바뀐 것 | 클래스 체계 (Swelling → SE, Soot → Spatter, 옛 Incomplete Spreading 을 레이어마다 IS / PS 로 나눔), Copy-Paste 의 위치 규칙 |

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ | 기존 GT 125 레이어를 새 클래스로 옮긴 것 (`Data/ORNL/DSCNN_Dataset_pbf-2026.11/`) |
| DSCNN 예측 (의사 라벨) | ✘ | 끝난 뒤의 참고 비교에서만 읽는다 |
| 생성 데이터 | ✘ | |

## 만든 모델

run 이름은 하나 — `vitb14_reg_dpt_dual_sz1036_10cls_v6`.

| 실행 | 학습 / 검증 | 가중치 |
|---|---|---|
| `cv/inlayer` (P0) | 103 / 22 레이어 | `checkpoints/<run>/cv/inlayer/last.pt` |
| `full` | 125 / 없음 | `checkpoints/<run>/full/last.pt` |

## 결과

- **P0 (`inlayer`)**: 결함 mIoU **0.467** (원본 해상도) · 0.533 (1036²). 가장 비슷한 학습 레이어의 정답을 베껴 낸 기준선은 0.264 다.
- 클래스별 (원본 해상도): PS 0.964 · SE 0.730 · SP 0.566 · DB 0.463 · RH 0.354 · RS 0.261 · IS 0.227 · OM 0.170.
- `inlayer` 의 값은 **낙관적** 이다 (검증 레이어와 같은 빌드의 다른 레이어가 학습에 있다).
- 본 적 없는 장비에서는 크게 낮다: L21 을 통째로 뗀 fold 에서 결함 mIoU 0.169 (v7 · v8 의 기준선 실행), HBNU 에서 0.10.
- 전부 학습한 모델을 ORNL 5 빌드의 무작위 100 레이어에서 DSCNN · v4 · v5 와 견주었다 (사람 정답이 없어 점수가 아니다): DSCNN 과 화소의 95.2% 가 같고, RS 를 토막 난 선으로 낸다.

## 더 볼 곳

- [RESULTS_v6.md](RESULTS_v6.md) (결과 전부), [PLAN_v6.md](PLAN_v6.md) (설계 · 클래스를 옮긴 규칙)
- 실행: [docker/README.md](docker/README.md) (`DEFSEG_V6_PHASE`)
- 검증 목록: `splits/legacy_inlayer_v1.json`, 옛 IS 주석의 판정표: `legacy_review.csv`
- 그림 · 수치: `figures/<run>/v6/{cv/inlayer, full}/`
