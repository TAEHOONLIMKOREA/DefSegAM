# gen_dataset — 생성 모델 둘을 이어 학습용 생성 데이터셋을 만든다

모델이 아니다 (학습하지 않는다). 이미 학습해 둔 생성 모델 둘과 결함 생성 규칙을 이어서, **슬라이싱 단면 (부품 배치) → 결함 맵 → 사진 두 장** 을 만들어
사람 GT 데이터셋과 같은 구성의 폴더로 저장한다 (2026-12-14, 사용자 요청).

| | |
|---|---|
| 결함 맵 | `gen_label/dscnn_pretrain_gt_finetune` 의 `finetune_gt_s512` (EMA 사본 · guidance 4) + 결함 생성 규칙 전부 (`gen_label/rules`) |
| 사진 | `gen_photo/ornl_hbnu_gt` 의 `fill_w256_cond_gtall` — 진짜 화소 없이 판 전체 (`frame=False`), 장비 `hbnu_mc2`, guidance 2 |
| 드러난 부품 | 규칙 U4 (2026-12-15) — IS · PS 의 범위 안에 든 부품은 라벨이 SE 이고, 도포 직후 사진의 그 화소는 용융 직후 사진의 것이다 (사진을 그린 뒤에 건다) |
| 부품 배치 | `Data/HBNU/Slicing_Img/` 의 슬라이싱 데이터셋 셋 |
| 나오는 것 | `Data/Generated/<데이터셋 이름>/` — `visible/{0,1}/{id}.png` · `annotations/{id}.npy` · `index.csv` · `classes.json` (v6 의 로더가 그대로 읽는다) |
| 그림 | 이 폴더의 `figures/<데이터셋 이름>/` (데이터 폴더에는 데이터만 둔다) |

이 폴더는 생성 모델 둘과 규칙 폴더를 임포트한다 (부르기만 한다 — 그쪽 코드는 고치지 않는다). 그쪽을 고치면 여기서 만드는 것도 바뀐다.

## 지금 있는 것 — `make_slicing_dataset.py`

`Generated_Dataset_slicing500_no_spatter_pbf-2026.11` 을 만든 스크립트다. 사용자가 준 조건은 셋이다:
규칙은 그대로 걸되 **Spatter 는 빼고**, 슬라이싱 데이터셋 셋에서 **무작위로 뽑되 모양이 겹치지 않게 띄엄띄엄 · 파트 면적이 너무 작은 단면은 빼고**, **500 레이어**.
그 밖의 값 (면적의 문턱 · 간격 · 겹침의 기준 · 스위치 · 쪽 · 밝기 · guidance · 폴더 이름) 은 Claude 가 정했다 — 스크립트 머리의 상수와 데이터셋의 `README.md` 에 적혀 있다.

```bash
cd /home/taehoon                      # repo 의 부모 폴더
PY="DefSeg_AM/venv/bin/python -B -m DefSeg_AM.experiments.generators.gen_dataset.make_slicing_dataset"

PYTHONPATH=$PWD $PY select                                         # ① 단면을 고르고 레이어마다의 조건을 정한다 (CPU, 16초) → selection.json · selected_layouts.png
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD $PY generate --shard 0/2    # ② 그린다 (GPU 한 대에 레이어당 21초 · 6.4 GB). 학습이 아니다
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD $PY generate --shard 1/2    #    --shard i/n 으로 GPU 여러 대에 나눈다 (500 장: 한 대 약 3시간, 두 대로 88분이 걸렸다)
PYTHONPATH=$PWD $PY finalize                                       # ③ index.csv · classes.json · manifest.json · layer_stats.csv 와 그림 (CPU, 1분)

CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD $PY expose                  # (규칙 U4 를 넣기 전에 만든 데이터셋에만) 드러난 부품을 SE 로 · 도포 직후 사진을 고친다 — 아래
```

- **끊기면 같은 `generate` 명령을 다시 준다** — 묶음 (레이어 8 장) 단위로 저장하고, 끝난 묶음은 건너뛴다 (`meta/{id}.json` 이 있으면 끝난 레이어).
- **`select` 는 `selection.json` 이 있으면 멈춘다** (`--overwrite`). 다시 고르면 이미 만든 레이어와 조건이 어긋나므로, 다시 고를 때는 만든 것을 지우고 시작한다.
- 결함 맵의 처음 잡음은 묶음마다 seed 하나로 뽑는다 — `BATCH` (8) 를 바꾸면 맵이 달라진다. 사진의 잡음은 레이어마다의 seed 다.
- 다른 폴더에 만들어 보려면 `--out <폴더> --fig <그림 폴더>` (스모크: `generate --out … --limit 1` 이 묶음 하나만 그린다).
- `finalize --partial` 은 다 만들지 않았어도 있는 것만 묶는다.
- **`expose` 는 지금의 `generate` 가 만든 데이터셋에는 할 일이 없다** (`generate` 가 레이어를 저장하기 전에 같은 단계를 거친다 — meta 의 `"exposed"`). 규칙 U4 를 넣기 전 (2026-12-15 전) 에 만든 레이어가 대상이다:
  결함 맵 단계만 같은 seed 로 다시 돌려 IS · PS 의 범위를 얻고 (사진은 다시 그리지 않는다 — GPU 한 대, 500 장에 8분), 다시 만든 라벨이 저장한 것과 다르면 아무것도 고치지 않고 멈춘다.
  고치는 것은 범위 안에 부품이 있는 레이어의 `annotations/{id}.npy` 와 `visible/1/{id}.png` 뿐이다. 고치기 전의 두 파일과 meta 는 `--backup` 폴더 (기본 `cache/gen_dataset/<데이터셋 이름>__before_expose/`) 에 남는다.
  끊기면 같은 명령을 다시 준다. 끝나면 `finalize` 를 다시 돌린다 (`finalize` 는 U4 를 걸지 않은 레이어가 있으면 멈춘다).

## 만든 것 (2026-12-14, 2026-12-15 에 고쳤다)

`Data/Generated/Generated_Dataset_slicing500_no_spatter_pbf-2026.11/` — 500 레이어 (`downskin4` 91 · `BH` 292 · `veltzparts` 117), 830 MB, GPU 2 · 3 으로 88분.
Spatter 는 한 화소도 없다. v6 의 로더와 v7 의 생성 세트 읽기 (`--synth-set <폴더>`) 가 500 장을 읽는다. 첫 묶음 8 장을 따로 그린 것과 화소 하나 다르지 않다 (같은 설정이면 같은 데이터).
쓰기 전에 알아 둘 것 (겹치는 단면 209 장 · 판의 40% 가 사진에서 잘 보이지 않는 IS 인 레이어 105 장 · 스위치와 어긋난 레이어 105 장 · 사람 GT 의 검증 fold 로 잴 수 없는 것) 은 그 폴더의 `README.md`,
**오류 하나를 고쳤다** (2026-12-15 — 사용자가 찾았다): IS · PS 영역 안의 부품이 도포 직후 사진에서 드러나지 않았다 (진짜 사진에서는 드러난다).
규칙이 IS · PS 를 분말 칸에만 칠해서 "이 부품은 영역 안" 이라는 것이 사진 모델에 전해지지 않았다. 사용자의 답 ("드러난 부품을 Super Elevation 으로 다시 칠해줘") 에 따라 규칙 U4 를 넣고 `expose` 로 걸었다 (GPU 3, 7분 35초 — 맵 단계만):
**125 장** (IS 의 범위 104 · PS 의 범위 35) 에서 Printed → SE 4,956,280 화소 · 도포 직후 사진의 그 화소 = 용융 직후 사진의 것. 드러난 정도 (도포 직후 / 용융 직후) 0.04 – 0.06 → 1.01 – 1.04, SE 의 몫 0.22% → 1.14% (있는 레이어 330 → 400 장), Printed 8.87% → 7.94%.
용융 직후 사진 500 장 · 그 밖의 화소 · 스위치의 표시 (`flags`) 는 그대로다. 고치기 전의 파일은 `cache/gen_dataset/<데이터셋>__before_expose/` (167 MB).
점검 · 고치는 길 둘의 시험 · 고친 뒤의 확인은 `figures/<데이터셋>/code/exposed_part_check_2026-12-15/README.md`.
미리보기와 수치는 [figures/](figures/README.md), 로그는 `logs/gen_dataset/`.

## 단계마다 하는 일

1. **select** — 단면마다 HBNU 사진 틀 (1726 × 1706, 리코팅 축이 가로) 에 놓아 부품이 판에서 차지하는 몫을 재고 (STL 의 mm → 사진 화소. 공정 PR-2-1363 의 라벨과 맞춘 값을 세 데이터셋에 같이 쓴다),
   몫이 1% 에 못 미치는 것을 뺀다. 남은 후보를 무작위 순서로 훑으며 (가) 이미 고른 층에서 3 층 안의 것과 (나) 같은 데이터셋의 고른 단면과 겹침 IoU 가 문턱 (0.90 → 0.95 → 0.98 → 0.99 로 차례로 푼다) 이상인 것을 건너뛴다.
   그래도 모자라면 남은 자리는 고른 층에서 가장 멀리 떨어진 층부터 채운다 (단면이 층마다 같은 구간 — `selection.json` 의 `stage: "spread"`).
   그다음 레이어마다 스위치 (HBNU 사람 GT 의 학습 레이어의 조합에서 무작위 — Spatter 를 끄고, 남는 결함이 없으면 다시 뽑는다) · SE / OM 의 쪽 (빌드마다 하나) · 밝기 입력 (HBNU 장비 2 번의 사람 GT 레이어의 값에서 무작위) · seed 를 정한다.
2. **generate** — 결함 맵을 그리고 (그리는 단계마다 자리의 규칙 T1 과 "Spatter 는 어느 칸에도 없다" 를 건다) 그린 뒤의 규칙 (T3 · D1 · T2 · U1 · U2 · U3) 으로 다듬어 1036² 의 라벨 맵으로 만든다. 그 맵으로 사진 두 장을 그린다.
   그다음 **드러난 부품** (규칙 U4 — `expose_parts`): 규칙이 놓은 IS · PS 의 범위 (칠해진 분말 칸뿐 아니라 그 안의 부품까지 든 한 덩어리 — 규칙 코드가 내준다) 안의 부품 화소를 찾아,
   라벨은 그 가운데 Printed 를 SE 로 바꾸고 도포 직후 사진의 그 화소를 용융 직후 사진의 것으로 바꾼다 (부품 밖 3 화소는 섞어 잇는다). **사진 모델에는 바꾸기 전의 라벨을 준다** — 용융 직후 사진과 그 밖의 화소는 모델이 그린 그대로다.
   이 단계가 없으면 범위 안의 부품이 도포 직후 사진에서 분말에 덮인 것처럼 그려진다 (규칙이 IS · PS 를 분말 칸에만 칠해 사진 모델이 "이 부품은 영역 안" 인 것을 모른다 — 2026-12-15 에 사용자가 찾은 오류).
3. **finalize** — 데이터셋의 표 · 기록을 쓰고, 표본 시트 (`figures/<이름>/samples.png`) 와 수치 (`stats.json`) 를 낸다.
