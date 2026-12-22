# slicing_pipeline_c8_2026-12-13 — 슬라이싱 단면 → 결함 맵 → 사진 두 장 (생성 모델 둘을 이어 돌린 점검)

"부품 배치만 있으면 결함이 있는 사진까지 만들 수 있는가" 를 처음부터 끝까지 돌려 본 것이다 (2026-12-13, GPU 한 대).

1. **부품 배치** — HBNU 의 STL 슬라이싱 단면 367 장에서 무작위로 고른 다섯 층 (3 · 22 · 114 · 216 · 288 층)
2. **결함 맵** — 결함 맵 모델 `map_c8_s512` (`gen_label/all_8_defects`) 로, guidance 4. 어떤 결함을 넣을지 (스위치) 는 HBNU 사람 GT 의 학습 레이어에서 무작위로 뽑았다
3. **사진 두 장** — 사진 모델 `fill_w256_cond_gtall` (`gen_photo/ornl_hbnu_gt`) 로, 진짜 화소 없이 판 전체를 그린다. 장비 `hbnu_mc2`, guidance 1 과 2 두 가지

## 나온 것

- **끝까지 이어진다.** 맵 다섯 장에 4초, 사진 다섯 장에 97초 (guidance 2) · 50초 (guidance 1).
- 사진에서 **SE** (도포 뒤 사진의 밝은 조각) · **OM** (부품 위의 어두운 얼룩) · **SP** 는 보이고, **PS 는 흐리고 RS · IS 는 바탕과 밝기가 같다** (결함 화소 − 둘레의 밝기: SE +18 – +29 · OM −44 – −54 · SP −4 – −12 · PS −2 · RS · IS ±1, guidance 2).
- guidance 를 1 로 낮추면 부품의 밝기는 진짜에 가까워지지만 (진짜 58 – 68 · guidance 1 66 – 85 · guidance 2 94 – 128) **결함이 더 흐려진다** (SE +2 – +5 · OM −13 – −14 — 1/3 – 1/6. RS · IS 는 어느 값에서도 보이지 않는다). **guidance 가 무엇이고 두 값이 어떻게 다른지는 [GUIDANCE.md](GUIDANCE.md)**.
- 그린 결함을 분할 모델이 그 클래스로 읽는지는 재지 않았다.

## 들어 있는 것

| 파일 · 폴더 | 무엇 |
|---|---|
| `sheet_guidance_compare.png` · `sheet_photo_g1.png` · `sheet_photo_g2.png` | 시트 — 레이어마다 [단면 · 결함 맵 · 사진 둘] 과 결함이 모인 곳의 확대 (`g1` · `g2` = 사진을 그릴 때의 guidance), `…guidance_compare` = guidance 1 과 2 를 나란히. **먼저 볼 것** |
| `maps/L<층>_label.png` | 만든 결함 맵 |
| `photos/L<층>_g<guidance>_visible{0,1}.png` | 그린 사진 — 원래 밝기 그대로 (0 = 용융 직후, 1 = 도포 직후) |
| [`GUIDANCE.md`](GUIDANCE.md) | guidance 의 설명 — 무엇인가, 이 폴더의 `g1` · `g2` · "guidance 4" 의 뜻, 두 값에서의 밝기와 결함의 차이, 어느 값을 쓰나 |
| `guidance_contrast.json` | 사진의 guidance 1 · 2 에서 결함이 둘레와 얼마나 다른가 (층 · 결함마다 — `code/guidance_contrast.py` 가 `generated.npz` 에서 잰 것) |
| `generated.json` | 쓴 모델 · 고른 층 · 설정 · 층마다 켠 스위치와 결함의 화소 수 |
| `generated.npz` | 부품 배치 · 스위치 · 라벨 맵 · 사진의 원본 배열 |
| `code/slicing_pipeline.py` · `slicing_pipeline.log` | 만든 스크립트 (저장소의 코드가 아니다 — 그때 한 번 돌린 것) 와 로그. `code/guidance_contrast.py` = 위의 결함 수치를 잰 것 (CPU, 모델을 돌리지 않는다) |

## 알아 둘 것

- 모델 둘을 함께 쓴 것이라 어느 한 모델의 `figures/` 가 아니라 여기 (묶음의 `figures/`) 에 둔다.
- 단면은 공정 `PR-2-1363` 의 배치다 — 같은 공정의 진짜 사진이 사람 GT 에 있어 밝기를 견줄 수 있었다.
- 맵 쪽의 한계 (SE · OM 이 부품마다 제각각인 쪽에 놓인다 · IS · PS 가 여러 조각) 는 `gen_label/all_8_defects/figures/map_c8_s512/` 의 점검 그대로다. 위로: [../README.md](../README.md)
