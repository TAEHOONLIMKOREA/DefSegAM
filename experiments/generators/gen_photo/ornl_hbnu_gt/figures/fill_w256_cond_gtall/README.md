# fill_w256_cond_gtall — 사진 생성 모델의 풀런 (기존 GT + HBNU GT 전부, 100,000 step) 과 그 모델의 점검

**결함 맵 → 사진 두 장** 을 그리는 확산 모델 가운데, **진짜 사진의 가장자리 없이 판 전체를 그리는** 판이다 (2026-12-03 22:33 – 12-04 07:08, GPU 두 대 515분).

- 학습 데이터: **사람 GT 324 레이어 (기존 GT 125 + HBNU 199) 의 사진과 라벨 전부** + 주석 없는 ORNL 사진 (B3 – B5). 생성 데이터 · DSCNN 예측은 쓰지 않는다
- 입력: 결함 맵 + **장비** (이름표 13 개 — HBNU 의 장비 둘 · 기존 GT 의 소스 여덟 · ORNL 빌드 셋) + **밝기** (그 레이어의 사진 두 장의 화소 중앙값)
- 가중치: `checkpoints/gen_photo_hbnu/fill_w256_cond_gtall/last.pt`

## 점검에서 나온 것 (`code/noframe_check_2026-12-04/`)

라벨 맵 · 장비 · 밝기만 넣고 1036² 두 장을 그려 그 레이어의 진짜 사진과 견줬다 (레이어 24 장 — HBNU GT 8 · 기존 GT 8 · ORNL 3 · 슬라이싱 단면 5).

| 본 것 | 결과 |
|---|---|
| 진짜 화소 없이 판 전체 그리기 | 된다 — 부품이 라벨 맵의 자리에 놓이고, 장비마다 그 장비의 사진처럼 나온다. HBNU 의 슬라이싱 단면도 그려진다 |
| 분말의 밝기 (넣은 값 → 그린 것) | 100 안팎은 맞는다. 어두운 사진은 밝게 (HBNU 38 → 50 – 54 · Maraging 54 → 69), 밝은 사진은 어둡게 (17-4PH 159 → 144) — 100 쪽으로 끌린다 |
| HBNU 부품의 밝기 (PR-2-1363) | 진짜 58 – 68 · guidance 2 에서 107 – 140 · guidance 1 에서 87 – 88 |
| 분말의 결 | 진짜의 0.5 – 0.65 배 — 옛 모델과 같은 한계 |
| 창을 이은 자리 | 네모난 얼룩이 그대로 보인다 |

**사람 GT 는 전부 학습에서 본 레이어다** — 재는 것은 성능이 아니라 "진짜 화소 없이도 그 장비 · 그 밝기의 사진이 나오는가" 다.
재지 않은 것: 그린 결함을 분할 모델이 그 클래스로 읽는가, 밝기 입력을 낮춰 주는 보정.

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `run.json` · `curve.csv` | 학습 설정 · 손실 곡선 |
| `samples/step_NNNNNN.png` | 5,000 step 마다 그린 표본 시트 (20 장) |
| `code/noframe_check_2026-12-04/summary.md` | 위 점검의 정리 — 장비별 밝기 표까지. **먼저 볼 것** |
| `code/noframe_check_2026-12-04/sheet_gt_legacy_{1,2}.png` · `sheet_gt_hbnu_{1,2}.png` · `sheet_ornl_1.png` · `sheet_slicing_1.png` | 라벨 맵 · 그린 사진 둘 · 진짜 사진 둘을 나란히 놓은 시트 |
| `code/noframe_check_2026-12-04/noframe_check.{py,json,log}` · `generated_seed2000.npz` | 점검 스크립트 · 레이어별 수치 · 로그 · 그린 사진의 원본 배열 |
| `code/noframe_check_2026-12-04/guidance_test.{py,json,log}` · `sheet_guidance_test.png` | guidance 를 2 → 1.5 → 1 로 낮추면 부품의 밝기가 어떻게 바뀌는지 본 것 |

## 알아 둘 것

- **배포만을 위한 모델이다** — 모든 검증 레이어를 봤으므로 이 모델이 그린 데이터는 어느 판정 fold 에도 넣을 수 없다.
- guidance 를 1 로 낮추면 부품의 밝기는 진짜에 가까워지지만 결함이 흐려진다 — 그 비교는 `experiments/generators/figures/slicing_pipeline_c8_2026-12-13/`.
- 이 모델로 세트를 만드는 코드 (`synth` · `insert` 를 새 방식으로) 는 아직 없다.
- 점검 폴더는 `code/` 안에 있다 (2026-12-13 에 옮겼다 — 그림이 아니라 그때 한 번 돌린 스크립트와 그 결과라서). 스크립트 · 로그에 적힌 경로 (`checkpoints/genaug/…` · `gen_photo/…`) 는 폴더를 가르기 전의 것이다.
- 실행법과 결과의 해석은 [../../docker/README.md](../../docker/README.md), 요약은 [../../SUMMARY.md](../../SUMMARY.md). 위로: [../README.md](../README.md)
