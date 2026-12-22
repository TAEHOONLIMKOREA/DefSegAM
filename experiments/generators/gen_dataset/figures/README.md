# gen_dataset 의 그림

생성 모델 둘을 이어 만든 **학습용 생성 데이터셋의 미리보기와 수치** 다. 데이터는 `Data/Generated/` 에 있고 여기에는 그림만 둔다.
지금 하나 — 슬라이싱 단면 500 장으로 만든 500 레이어 (Spatter 없이): SE · OM 은 사진에서 뚜렷하고, RS · IS 는 라벨에는 있지만 사진에서 거의 보이지 않는다.
2026-12-15 에 오류 하나를 고쳤다 — IS · PS 의 범위 안에 든 부품을 Super Elevation 으로 칠하고 도포 직후 사진에 드러냈다 (125 장).

| 폴더 | 데이터셋 | 레이어 | 결함 | 사진에서 뚜렷한 결함 | 어긋난 레이어 |
|---|---|---|---|---|---|
| [Generated_Dataset_slicing500_no_spatter_pbf-2026.11](Generated_Dataset_slicing500_no_spatter_pbf-2026.11/README.md) | `Data/Generated/Generated_Dataset_slicing500_no_spatter_pbf-2026.11/` | 500 (`downskin4` 91 · `BH` 292 · `veltzparts` 117) | IS 115 · PS 60 · RS 416 · RH 7 · SE 400 (모델이 그린 것 330 · 드러난 부품 125) · OM 191 · DB 29 장 (Spatter 0) | SE (+26, 도포 직후) · OM (−55, 용융 직후). IS +4 · RS 0 | 105 장 (켰는데 없다 43 건 · 껐는데 있다 81 건) |

"어긋난 레이어" = 스위치 (넣으라고 한 결함) 와 맵에 실제로 그려진 결함이 다른 레이어. 라벨은 그려진 것이라 사진과는 맞는다.
수치는 2026-12-15 에 (고친 뒤) 옮겨 적은 것이다 — 정본은 폴더 안의 `stats.json` 과 데이터 폴더의 `manifest.json`.
