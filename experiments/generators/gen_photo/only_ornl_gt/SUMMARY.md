# gen_photo/only_ornl_gt — 결함 맵 → 사진 두 장 (기존 GT 만 학습한 판)

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | **라벨 맵 (어디에 무슨 결함이 있는가) 을 주면 그 레이어의 사진 두 장을 그리는** 확산 모델. 분할 모델의 학습 데이터를 늘리려고 만들었다. 분할 모델의 버전이 아니다 |
| 시기 | 2026-11-17 – 28 (폴더의 옛 이름 `genaug/` → `gen_photo/` → 2026-12-13 부터 `gen_photo/only_ornl_gt/`. 산출물 폴더 · 환경변수는 `genaug` 그대로다) |
| 상태 | 끝났다. **이 폴더의 코드는 2026-12-11 부터 고치지 않는다** — HBNU 까지 학습하는 판과 앞으로의 개발은 [../ornl_hbnu_gt/](../ornl_hbnu_gt/SUMMARY.md) 다 |
| 모델 | U-Net 1억 1,700만 파라미터. 256 × 256 창 단위로 그린다 |
| 그리는 방식 | 진짜 사진의 일부를 남기고 나머지를 채워 그린다 — 결함 자리만 다시 그리거나 (그려 넣기), 가장자리 5% 만 진짜로 두고 안쪽을 통째로 그린다 |

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ | 기존 GT 87 레이어의 **사진과 라벨** — 판정 fold 의 검증 38 레이어 (`inlayer` 22 + L21 20, 4 장 겹침) 는 읽지 않는다 |
| 주석 없는 ORNL 사진 | ✔ | 빌드 B3 · B4 · B5 의 사진과 CAD 의 부품 자리 (배경) |
| DSCNN 예측 (의사 라벨) | ✘ | |
| HBNU | ✘ | |

## 만든 것

| 이름 | 무엇 | 자리 |
|---|---|---|
| `fill_w256` | 생성 모델 (100,000 step, 2026-11-18) | `checkpoints/genaug/fill_w256/` |
| `w600_v1` | 레이어를 통째로 그린 세트 600 장 (RS · RH · SE · DB). v7 이 썼다 | **지웠다** (2026-11-27 — 설정은 `figures/sets/w600_v1/` 에 남겼다) |
| `ins_v1` | 그려 넣기 세트 2,523 장 — 진짜 ORNL 사진 (B2 – B5) 에 SE · DB · RH 를 그려 넣은 것. v9 의 S1 이 썼다 | `cache/genaug/sets/ins_v1/` |

## 결과

- 세트 `ins_v1`: 기준선 분할 모델이 넣은 결함을 그 클래스로 읽는 비율이 RH 0.84 · SE 0.81 · DB 0.77.
- 그린 분말의 결은 진짜의 0.6 배쯤으로 매끈하다 (이 모델의 한계).
- **이 모델이 그린 데이터를 넣은 분할 모델 실험은 둘 다 효과가 없었다** — v7 (통째로 그린 세트) 과 v9 의 S1 (그려 넣기 세트).
- HBNU 의 사진은 그리지 못한다 (배운 적이 없다). 진짜 사진이 없는 배치도 그리지 못한다 (가장자리의 진짜 화소가 밝기의 기준이다).

## 이름 읽는 법

`genaug` = 이 폴더의 옛 이름 (generative augmentation). 산출물 폴더 · 환경변수 (`GENAUG_PHASE`) · 설정 파일 (`config_genaug.py`) 에는 그대로 남아 있다.
`fill` = 채워 그리기 · `w256` = 256 화소 창 (window) · `ins` = 그려 넣기 (insert).

## 주의

인자 없는 `GENAUG_PHASE=train` 은 `fill_w256` 을 **묻지 않고 덮어쓴다**. 다시 학습할 때는 `--run-name` 을 달리 준다.

## 더 볼 곳

- [PLAN_GENAUG.md](PLAN_GENAUG.md) (설계), [docker/README.md](docker/README.md) (실행 — `GENAUG_PHASE = canvas | q0 | train | sample | synth | insert | check`)
- 그림 · 점검: `figures/fill_w256/` (표본 시트 · `code/check_2026-11-18/`), `figures/sets/`
- 이 모델의 데이터를 쓴 실험: [v7](../../../segmentation/v7_aug/SUMMARY.md) · [v9](../../../segmentation/v9_staged/SUMMARY.md)
