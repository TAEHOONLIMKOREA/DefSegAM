# figures — 어느 한 생성 모델의 것이 아닌 그림

생성 모델 둘을 이어 돌리면 (슬라이싱 단면 → 결함 맵 → 사진 두 장) 끝까지 이어진다 — 사진에서 SE · OM · PS · SP 는 보이고 RS · IS 는 희미하다. 결함 생성 규칙을 켜면 맵에서 SE · OM 이 부품의 같은 쪽에 놓이고 IS · PS 가 한두 영역으로 모인다 (사진 모델이 결함을 그리는 정도는 그대로다). 규모의 규칙까지 켜면 IS 가 판의 40% · PS 가 20% 가 되는데, 그 넓은 IS 가 사진에서는 분말과 거의 같다. 모양의 규칙까지 켜면 그 영역이 판의 가장자리에서 굽은 경계로 들어오고, 사진에서 조금 더 보인다 (IS +5 – +10). 결함 맵 모델을 두 단계 학습 모델 (`finetune_gt_s512`) 로 바꾸면 Spatter 가 적고 작게 나온다 (판의 0.3 – 1.7% → 0.05 – 0.43%) — IS 는 덜 그려서 켠 두 층 가운데 한 층에는 나오지 않았다. 규칙 기반 시제품은 생성 모델을 학습하기 전에 해 본 탐색이다.

| 폴더 | 무엇 | 쓴 모델 | 나온 것 | 때 |
|---|---|---|---|---|
| [`slicing_pipeline_c8_2026-12-13/`](slicing_pipeline_c8_2026-12-13/README.md) | HBNU 의 STL 단면 다섯 장으로 결함 맵을 만들고 그 맵으로 사진을 그려 본 점검 (규칙 없이) | `map_c8_s512` → `fill_w256_cond_gtall` | 끝까지 이어진다. guidance 를 1 로 낮추면 부품의 밝기는 진짜에 가까워지지만 결함이 더 흐려진다 | 2026-12-13 |
| [`slicing_pipeline_c8_rules_2026-12-13/`](slicing_pipeline_c8_rules_2026-12-13/README.md) | 같은 다섯 장 · 같은 스위치 · 같은 잡음으로, **결함 생성 규칙을 켜고** 다시 그린 것 (규칙 없음 / 규칙을 나란히 놓은 시트) | `map_c8_s512` + `gen_label/rules` → `fill_w256_cond_gtall` | 맵: SE · OM 의 쪽 일치도 0.06 – 0.58 → 0.81 – 0.96 · RS 조각 29 – 48 → 9 – 24 · IS / PS 영역 14 – 20 → 2 · 자리 밖의 칸 0. 양은 그대로라 IS · PS 는 판의 1 – 5% 다. 사진: RS · IS 는 여전히 희미하다 | 2026-12-13 |
| [`slicing_pipeline_c8_rules_size_2026-12-13/`](slicing_pipeline_c8_rules_size_2026-12-13/README.md) | 위의 것에 **규모의 규칙** (IS 는 판의 40% 이상 · PS 는 20% 이상 — 사용자가 준 것) 을 더해 다시 그린 것 (규모 없음 / 규모를 나란히 놓은 시트) | `map_c8_s512` + `gen_label/rules` → `fill_w256_cond_gtall` | 맵: IS 1.0% · 1.7% → 40.0%, PS 4.5% → 20.0% (그 칸의 78 – 98% 는 규칙이 넓힌 것 — 팔각형으로 번진 덩어리). 사진: 판의 40% 를 IS 로 칠한 영역이 분말과 거의 같다 (+2 – +3), PS 는 조금 어둡다 (−4) | 2026-12-13 |
| [`slicing_pipeline_c8_rules_size_shape_2026-12-13/`](slicing_pipeline_c8_rules_size_shape_2026-12-13/README.md) | 위의 것에 **모양의 규칙** (IS · PS 는 판 가장자리에서 굽은 경계로 들어온다 — 사용자가 준 것) 을 더해 다시 그린 것 (모양 없음 / 모양을 나란히 놓은 시트) | `map_c8_s512` + `gen_label/rules` → `fill_w256_cond_gtall` | 맵: 팔각형 덩어리 → 왼쪽 · 위 · 아래 가장자리에서 들어온 반타원꼴 · 물결치는 경계의 영역 (양은 그대로 40.0% · 20.0%. 그 모양은 규칙이 만든 것). 사진: IS 영역 − 분말이 +2 – +3 → +5 – +10, PS −4 → −6 – −7 — 조금 더 보이지만 영역의 대부분은 분말과 비슷하다 | 2026-12-13 |
| [`slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_2026-12-14/`](slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_2026-12-14/README.md) | 위의 것 (규칙 전부) 을 **결함 맵 모델만 두 단계 학습 모델로 바꿔** 다시 그린 것 (모델 둘을 나란히 놓은 시트 · Spatter 확대 시트) | `finetune_gt_s512` (DSCNN 예측 전 층 → 사람 GT) + `gen_label/rules` → `fill_w256_cond_gtall` | 맵: Spatter 판의 0.29 – 1.69% → 0.05 – 0.43% · 조각 37 – 168 → 23 – 52 · 큰 조각에 든 몫 0.33 · 0.85 → 0.00 · 0.39. IS 를 켠 22 층에 IS 가 없다 (모델이 그리지 않았다 — 규칙은 만들어 넣지 않는다). OM 을 더 넓게 그린다. 사진: SE · OM 은 뚜렷, RS 는 안 보이고, 216 층의 IS (판의 40%) 는 분말과 같다 (+0) | 2026-12-14 |
| [`slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_no_spatter_2026-12-14/`](slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_no_spatter_2026-12-14/README.md) | 바로 위의 것을 **Spatter 만 빼고** 다시 그린 것 (Spatter 의 스위치를 끄고 그리는 단계마다 그 채널을 끈다 — 다시 학습하지 않았다. 있음 / 없음을 나란히 놓은 시트) | `finetune_gt_s512` + `gen_label/rules` → `fill_w256_cond_gtall` | 맵: Spatter 다섯 층 모두 0 칸. 스위치를 끄면 다른 결함도 다르게 그려진다 (전의 맵과의 겹침 RS 0.62 – 0.80 · SE 0.20 – 0.37 · OM 0.40 – 0.80, SE 가 줄고 OM 이 는다). 사진: Spatter 였던 자리가 분말과 같아진다 (용융 직후 −3 – −11 → +0 – +4), 다른 결함은 그대로 | 2026-12-14 |
| [`synth_prototype/`](synth_prototype/README.md) | 규칙으로 결함을 그려 넣어 본 시제품 (RuleSynth) | 없음 — 규칙 | 규칙으로 만든 SE 를 분할 모델이 진짜 SE 와 비슷한 비율로 SE 라 읽는다 (학습 없는 사전 점검) | 2026-11-17 |

## 생성 모델 넷 — 각자의 그림은 그 모델 폴더에 있다

| 그림 폴더 | 모델 | 무엇을 만드는가 | 학습한 것 |
|---|---|---|---|
| [`gen_photo/only_ornl_gt/figures/`](../gen_photo/only_ornl_gt/figures/README.md) | `fill_w256` | 결함 맵 → 사진 두 장 (진짜 사진의 가장자리 5% 를 받아 안쪽을 그린다) | 기존 (ORNL) 사람 GT 87 레이어 + 주석 없는 ORNL 사진 |
| [`gen_photo/ornl_hbnu_gt/figures/`](../gen_photo/ornl_hbnu_gt/figures/README.md) | `fill_w256_cond_gtall` | 결함 맵 → 사진 두 장 (진짜 화소 없이 판 전체 · 장비와 밝기를 입력으로) | 기존 GT 125 + HBNU GT 199 레이어 전부 + 주석 없는 ORNL 사진 |
| [`gen_label/only_se_rs/figures/`](../gen_label/only_se_rs/figures/README.md) | `map_s512` | 부품 배치 → 결함 맵 (SE · RS 만) | 사람 GT 의 라벨 맵 254 장 + DSCNN 예측의 SE 층 44 장 |
| [`gen_label/all_8_defects/figures/`](../gen_label/all_8_defects/figures/README.md) | `map_c8_s512` | 부품 배치 → 결함 맵 (결함 여덟 종류) | 같은 298 장 |

여기의 일곱 폴더는 점검 · 시제품이다 — 학습에 쓰는 데이터 세트가 아니다.
**학습용 데이터셋은 따로 있다** (2026-12-14): `slicing_pipeline_…_no_spatter_2026-12-14/` 의 설정 (두 단계 학습 모델 + 규칙 전부 + Spatter 없이) 으로 슬라이싱 단면 500 장을 그린 것 — 데이터 `Data/Generated/Generated_Dataset_slicing500_no_spatter_pbf-2026.11/`, 만드는 코드와 미리보기 [`../gen_dataset/`](../gen_dataset/README.md) · [`../gen_dataset/figures/`](../gen_dataset/figures/README.md).
