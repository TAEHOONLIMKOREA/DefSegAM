# v4_11cls — 11 클래스, 큰 백본, 드문 결함을 더 자주 보게 한 버전

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | 2 단계 학습 (DSCNN 예측 → 사람 GT) 의 마지막 버전. **원고가 다루는 모델이고 지금 서빙 중인 모델** 이다 (컨테이너 `defsegam-api-v4`) |
| 시기 | 2026 년 6월 (계획 · 구현 2026-06-16) |
| 상태 | 끝났다. 가중치가 있다 |
| 클래스 | 11 개 — v3 의 10 개에 Under Melting 을 더했다 (Misprint 만 라벨 없음) |
| v3 에서 바뀐 것 | 백본 ViT-S/14 → **ViT-B/14 (registers)**, 드문 클래스가 많은 레이어를 더 자주 뽑는 sampler, Copy-Paste 증강 (드문 결함을 다른 레이어에 붙여 넣기), 후처리 규칙 하나 추가 (Printed 위의 Spatter → Over Melting) |

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ (S2) | 기존 GT 8 소스 125 레이어 전부 (떼어 둔 것이 없다) |
| DSCNN 예측 (의사 라벨) | ✔ (S1 · 모델 선정) | ORNL 빌드 B2 – B5 의 12,607 레이어로 학습. 저장할 모델도 B1 의 DSCNN 예측과의 mIoU 로 골랐다 |
| 생성 데이터 | ✘ | |

## 만든 모델

| run 이름 | 가중치 |
|---|---|
| `vitb14_reg_dpt_dual_sz1036_11cls_v4` | `checkpoints/<run>/{stage1_best, stage2_best}.pt` |

## 결과

**DSCNN 예측과의 일치** (11 클래스 mIoU, 빌드마다 150 레이어 — `../figures/compare_v3_v4_multi_build/metrics.json`):

| 빌드 | v3 | v4 |
|---|---:|---:|
| B1 | 0.431 | 0.436 |
| B2 | 0.429 | 0.505 |
| B5 | 0.488 | 0.482 |

**사람 GT 에서** (결함 mIoU · 원본 해상도, v6 의 클래스로 옮겨 채점 — `../figures/compare_gt_all/`):

- 기존 GT 의 `inlayer` 검증 22 레이어: **0.031**, Printed 의 IoU 0.413. v4 는 이 레이어를 학습에서 보았는데도 낮다.
- HBNU 199 레이어 (본 적 없는 장비): 0.076.

DSCNN 의 예측과는 맞지만 사람이 칠한 정답과는 맞지 않는다. 다음 버전 v5 부터는 DSCNN 예측을 학습에서 빼고 사람 GT 로 검증한다.

## 이름 읽는 법

`vitb14_reg` = 백본 ViT-B/14 with registers · `11cls` = 11 클래스. v5 이후의 버전도 이 백본을 쓴다.

## 더 볼 곳

- [PLAN_v4.md](PLAN_v4.md) (설계 · 확정한 값). 결과 문서는 따로 없다
- 실행: [docker/README.md](docker/README.md) (`DEFSEG_V4_PHASE`)
- 그림: `figures/vitb14_reg_dpt_dual_sz1036_11cls_v4/v4/`
- 캐시: 이미지는 v1 의 것, 라벨은 `cache/resized_sz1036_v4/`
