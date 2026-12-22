# gen_photo/ornl_hbnu_gt — 결함 맵 → 사진 두 장 (HBNU 사람 GT 까지 학습한 판)

> 한 쪽 요약 (2026-12-13). 자세한 것은 맨 아래 "더 볼 곳" 의 문서가 정본이다. 용어는 [experiments/README.md](../../../README.md) 의 "용어".

| | |
|---|---|
| 무엇 | [gen_photo/only_ornl_gt](../only_ornl_gt/SUMMARY.md) 와 같은 생성 모델을 **HBNU 사람 GT 까지 넣어** 다시 학습한 판. 진짜 사진의 가장자리 없이 **판 전체를 그린다**. 사진 생성 모델의 앞으로의 개발은 이 폴더에서 한다 |
| 시기 | 모델 2026-12-03 – 04, 폴더는 2026-12-11 에 `gen_photo/only_ornl_gt` 를 복사해 갈랐다 (그때의 이름 `gen_photo_hbnu` — 산출물 폴더 · 환경변수에 남아 있다. 2026-12-13 부터 지금의 이름) |
| 상태 | 모델의 풀런과 첫 점검이 끝났다. **이 모델로 세트를 만드는 코드는 아직 없다** |
| `gen_photo/only_ornl_gt` 와 다른 것 | ① HBNU 를 학습한다 ② 장비 번호와 밝기를 입력으로 받는다 ③ 진짜 화소 없이 1036² 전체를 그릴 수 있다 |

## 학습 데이터

| 종류 | 썼나 | 내용 |
|---|---|---|
| 사람 GT | ✔ | **324 레이어 전부** (기존 GT 125 + HBNU 199) 의 사진과 라벨. 뺀 것이 없다 |
| 주석 없는 ORNL 사진 | ✔ | 빌드 B3 · B4 · B5 의 사진과 CAD 의 부품 자리 |
| DSCNN 예측 (의사 라벨) | ✘ | |

모든 검증 레이어를 보았으므로 **배포만을 위한 모델** 이다. 이 모델이 그린 데이터는 어느 판정 fold 에도 넣을 수 없다.

## 만든 모델

| 이름 | 내용 | 자리 |
|---|---|---|
| `fill_w256_cond_gtall` | 100,000 step · GPU 2 대 · 515분 | `checkpoints/gen_photo_hbnu/fill_w256_cond_gtall/last.pt` |

fold 0 의 검증을 뺀 판 (`fill_w256_cond_hbnuf0`) 은 명령만 있고 돌지 않았다.

## 결과 (2026-12-04 — 진짜 화소 없이 레이어 24 장을 그려 진짜와 견줌)

사람 GT 는 전부 학습에서 본 것이라 아래는 성능이 아니라 "그 장비의 사진처럼 나오는가" 다.

- **판 전체가 그려지고 장비마다 그 장비의 사진처럼 나온다.** HBNU 의 슬라이싱 단면 (진짜 사진이 없는 배치) 도 그려진다.
- **밝기가 100 쪽으로 끌린다**: 어두운 HBNU 공정의 분말 38 → 50 – 54, 밝은 17-4PH 159 → 144.
- **HBNU 의 부품이 진짜의 두 배쯤 밝다** (guidance 2 에서). guidance 를 1 로 내리면 절반쯤 줄고 결이 살아난다.
- `v2022_BJ_H13` (학습 7 레이어) 은 부품의 밝기가 뒤집힌다.
- 분말의 결은 진짜의 0.5 – 0.65 배다.

## 이름 읽는 법

`fill` = 채워 그리기 · `w256` = 256 화소 창 · `cond` = 장비 · 밝기 입력 (condition) · `gtall` = 사람 GT 전부.

## 정하지 않은 것 · 없는 것

- 가장자리 없이 그릴 때의 guidance (기본값은 2. 1 – 1.5 를 권했고 정해지지 않았다)
- 밝기 입력을 낮춰 주는 보정
- 그린 결함을 분할 모델이 그 클래스로 읽는지 (재지 않았다)
- 세트를 만드는 단계 (`synth` · `insert` 는 `gen_photo/only_ornl_gt` 의 옛 방식 그대로다)

## 더 볼 곳

- [docker/README.md](docker/README.md) (실행 — `GEN_PHOTO_HBNU_PHASE = selftest | train | sample`, `gen_photo/only_ornl_gt` 와 달라진 것)
- 점검: `figures/fill_w256_cond_gtall/code/noframe_check_2026-12-04/summary.md`
- 학습 중의 표본 시트: `figures/fill_w256_cond_gtall/samples/step_*.png`
- 설계의 본문: [../only_ornl_gt/PLAN_GENAUG.md](../only_ornl_gt/PLAN_GENAUG.md) (이 폴더에 계획서는 따로 없다)
