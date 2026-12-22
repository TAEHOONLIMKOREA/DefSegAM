# 결함 맵 생성 모델 — 실행법 (experiments/generators/gen_label/only_se_rs/docker)

부품 배치를 받아 결함 맵 (라벨 맵) 을 만드는 생성 모델이다. 설계와 근거는 `../PLAN_LABELMAP.md`.

- **학습 자료는 라벨 맵뿐이다** (사진 · 생성 데이터는 읽지 않는다). 출처가 셋이고 **한 풀에 섞어** 학습한다 (2026-12-02 사용자 결정):
  기존 (ORNL) 사람 GT 99 장 + HBNU 사람 GT 155 장 + **ORNL 빌드의 DSCNN 예측 가운데 Super-Elevation 이 나온 층 44 장** = 298 장.
  DSCNN 예측의 층은 사람이 칠한 것이 아니라 모델의 출력이다 (아래 "DSCNN 예측의 SE 층").
- **만드는 맵의 클래스는 넷이다** — Powder · Printed (부품 배치에서 그대로) + Recoater Streaking · Super-Elevation.
- 폴더가 둘이다: `experiments/generators/gen_label/only_se_rs/` (이 폴더 — 부품 배치 → 결함 맵), `experiments/generators/gen_photo/only_ornl_gt/` (결함 맵 → 사진 두 장). 이 compose 는 `experiments/generators/gen_photo/only_ornl_gt/` 를 쓰지 않는다.

> **폴더 이름 (2026-12-13)**: 이 폴더는 `experiments/generators/gen_labelmap/` 이었다가 **`experiments/generators/gen_label/only_se_rs/`** 가 됐다 (사용자 요청 — 생성 모델을 `gen_photo` · `gen_label` 두 묶음으로 가르고,
> 폴더 이름만 보고 무슨 실험인지 알 수 있게. `only_se_rs` = 결함을 Super-Elevation · Recoater Streaking 둘만 그리는 판). 바뀐 것은 폴더의 자리와 그것을 가리키는 모듈 · 경로뿐이다 — 산출물 폴더 (`cache · checkpoints · logs/gen_labelmap/`) ·
> 환경변수 (`GEN_LABELMAP_*`) · compose 의 이름 (`defseg-labelmap`) · 설정 파일 (`config_labelmap.py`) 은 그대로다. `figures/` · `logs/` 의 옛 기록에 나오는 `gen_labelmap` 은 이 폴더, `gen_labelmap_c8` 은 옆의 `all_8_defects/` 다.

## 처음 한 번

```bash
cd DefSeg_AM/experiments/generators/gen_label/only_se_rs/docker
echo "UID_GID=$(id -u):$(id -g)" > .env      # 이미 있다 (2026-12-02)
```

## phase (`GEN_LABELMAP_PHASE`, 기본값 없음 — 안 주면 사용법만 나온다)

| phase | 하는 일 | 자원 · 시간 |
|---|---|---|
| `scan` | ORNL 빌드 (B2 – B5) 의 DSCNN 예측을 훑어 SE 가 나온 층을 고른다 → `experiments/generators/gen_label/only_se_rs/splits/dscnn_se_v1.json`. **목록은 저장소에 있다 — 고르는 규칙을 바꿨을 때만 돌린다** | CPU, 1분 반 |
| `pool` | 라벨 풀 — 세 출처의 라벨 맵을 512² 의 넓이 비율 그림으로 줄여 모은다 (`cache/gen_labelmap/pool/`) | CPU, 30초. 이미 있으면 건너뛴다 (`GEN_LABELMAP_EXTRA=--overwrite` 로 다시) |
| `train` | 학습 — 세 출처를 한 풀에 섞는다. 라벨 풀이 없거나 설정 · 데이터셋 · 목록이 바뀌었으면 먼저 만든다 | GPU `NPROC` 대 (기본 2 — GPU 2 · 3). 30,000 step 에 약 1시간 반 |
| `sample` | 학습된 모델로 표본 시트를 다시 그린다 | GPU 1대, 15초 |

```bash
# 학습 (풀런 — 사용자가 띄운다. 2026-12-02 에 한 번 돌았다 — 아래 "풀런의 결과"). 사람 GT 의 라벨 맵 + DSCNN 예측의 SE 층을 섞어 학습한다 (생성 데이터는 쓰지 않는다)
GEN_LABELMAP_PHASE=train docker compose up -d --build
docker compose logs -f
docker compose down

# 끊긴 실행을 이어 돌린다
GEN_LABELMAP_PHASE=train GEN_LABELMAP_EXTRA=--resume docker compose up -d --build

# 사람 GT 만으로 (DSCNN 예측의 층을 뺀다 — 견줘 볼 때. run 이름을 달리 준다)
GEN_LABELMAP_PHASE=train GEN_LABELMAP_EXTRA="--sources legacy hbnu --run-name map_s512_gt" docker compose up -d --build

# GPU 한 대로 (batch 가 절반이 된다 — 8)
GEN_LABELMAP_PHASE=train NPROC=1 NVIDIA_VISIBLE_DEVICES=3 docker compose up -d --build

# 표본 시트를 다른 seed · guidance 로, 또는 중간의 EMA 사본으로 (`--weights train` = EMA 사본 대신 학습용 가중치로 — last.pt 만)
GEN_LABELMAP_PHASE=sample NVIDIA_VISIBLE_DEVICES=3 GEN_LABELMAP_EXTRA="--seed 7 --guidance 3" docker compose up --build
GEN_LABELMAP_PHASE=sample NVIDIA_VISIBLE_DEVICES=3 \
  GEN_LABELMAP_EXTRA="--ckpt /workspace/DefSeg_AM/checkpoints/gen_labelmap/map_s512/ema_step_010000.pt" docker compose up --build

# 스모크 (작은 모델 · 128² · 30 step, 1분)
GEN_LABELMAP_PHASE=train NPROC=1 NVIDIA_VISIBLE_DEVICES=3 GEN_LABELMAP_EXTRA=--quick \
  docker compose -p defseg-labelmap-smoke up --build --exit-code-from defseg-am-labelmap
```

학습 인자 (`GEN_LABELMAP_EXTRA`): `--steps 30000`, `--holdout f0|none`, `--sources legacy hbnu dscnn`, `--run-name <이름>`, `--batch-size 8`, `--guidance 2`, `--no-augment`, `--resume`, `--quick`.
`--sources` 는 학습 자료의 출처다 (기본은 셋 다). 고른 출처를 한 풀에 넣고 묶음마다 무작위로 뽑는다 — 단계를 나누지 않는다.
`--holdout none` 은 검증 몫 65 장까지 학습한다 (배포용 — 그 모델이 만든 것은 v9 의 fold 0 의 판정에 쓸 수 없다. run 이름을 달리 줄 것: `--run-name map_s512_all`).

GPU: 기본은 2 · 3 이다 (0 · 1 에는 서빙 컨테이너가 있다). GPU 2 에는 다른 서비스가 5.5 GB 를 쓰고 있다 — 이 학습은 한 대에 15.3 GB 라 함께 들어간다.

## DSCNN 예측의 SE 층 (2026-12-02 사용자 결정)

사람 GT 의 SE 를 늘리려고, ORNL 이 배포한 DSCNN 예측 (HDF5 의 `slices/segmentation_results`) 에서 SE 가 나온 층만 골라 학습 자료에 더했다.

| | |
|---|---|
| 훑은 것 | B2 – B5 의 14,007 층 (B1 은 저장소의 비교용 빌드라 뺐다 — B1 의 SE 는 한 층의 2 화소뿐이다) |
| 고르는 규칙 | 그 층의 SE 가 30 화소 이상 (1036² 로 환산) **이고** 그 절반 이상이 CAD 의 부품 위에 있을 것 |
| 고른 층 | **44 층** — B2 28 · B3 6 · B4 6 · B5 4 (목록: `experiments/generators/gen_label/only_se_rs/splits/dscnn_se_v1.json`) |
| 뺀 층 | 6 층 — 판의 모서리 (부품이 없는 자리) 를 SE 라 한 초반 층 (B3 의 4 – 12 층 다섯 장 · B4 의 6 층) |
| 부품 배치 | 라벨이 아니라 **CAD** (`slices/part_ids > 0`) — 이 층들에는 CAD 가 있다 |
| 라벨 | RS · SE 는 DSCNN 의 것 그대로, 나머지 클래스 (Spatter 등) 는 "결함 없음" |

읽을 때 알아 둘 것:

- **SE 가 큰 층은 넷뿐이다.** B5 의 659 · 660 · 1038 층 (부품 전체가 SE — 분말이 덮이지 않은 사건, 2.7만 – 14.6만 화소) 과 B3 의 7 층 (1,417 화소).
  나머지 40 층은 부품 모서리의 작은 점이다 (30 – 180 화소, 중앙값 67). 사람 GT 의 SE 는 한 장에 중앙값 800 (기존 GT) · 2,500 (HBNU) 화소다.
- **이 층들의 RS 도 함께 들어간다.** 44 층 가운데 38 층에 DSCNN 의 RS 가 있다 — 판을 끝에서 끝까지 가로지르는 가는 줄이다 (한 장에 중앙값 6,900 화소).
- 묶음에서 차지하는 몫은 층 수대로다: 기존 GT 33% · HBNU 52% · DSCNN 예측 15%.
- **맵을 만들 때의 스위치 빈도 (RS · SE 를 넣을 확률) 는 사람 GT 의 레이어로만 센다** — DSCNN 의 층은 SE 가 나온 것만 고른 것이라 넣으면 SE 의 빈도가 부풀려진다.
- 층을 고르며 본 그림: `experiments/generators/gen_label/only_se_rs/figures/dscnn_se_2026-12-02/` (`training_maps_12.png` = 모델이 보는 512² 맵, `photo_label_*.png` = 사진 · DSCNN 라벨 · CAD).

## 산출물

```
experiments/generators/gen_label/only_se_rs/splits/dscnn_se_v1.json                  DSCNN 예측에서 고른 SE 층의 목록 (44 층) — scan phase 가 만든다
cache/gen_labelmap/pool/pool_v2_s512.{npz,json}       라벨 풀 (363 장 = 기존 GT 121 + HBNU 198 + DSCNN 예측 44) 과 그 기록 (레이어별 화소 수, 뺀 5 장)
checkpoints/gen_labelmap/<run>/last.pt                이어 돌리기용 (학습용 가중치 · EMA 사본 · optimizer · step)
checkpoints/gen_labelmap/<run>/ema_step_NNNNNN.pt     EMA 사본 (2,500 step 마다 — 지우지 않는다)
experiments/generators/gen_label/only_se_rs/figures/<run>/run.json                   설정 · 학습에 쓴 레이어의 목록
experiments/generators/gen_label/only_se_rs/figures/<run>/curve.csv                  step · 손실 · 속도
experiments/generators/gen_label/only_se_rs/figures/<run>/samples.csv                표본 시트마다의 암기 · 스위치 수치
experiments/generators/gen_label/only_se_rs/figures/<run>/samples/step_NNNNNN.png    표본 시트 (2,500 step 마다)
```

기본 run 이름은 `map_s512` 다.

## 표본 시트를 읽는 법

한 줄이 부품 배치 하나다. 색: 어두운 회색 = 분말, 밝은 회색 = 부품, **빨강 = RS**, **하늘색 = SE**, 보라 = 라벨 없음.

- 위의 네 줄 — 학습에서 뺀 사람 GT 의 배치: `부품 배치 | 진짜 라벨 맵 | 만든 맵 | 만든 맵`. 스위치는 그 레이어의 것이라 진짜 맵과 견줄 수 있다.
- 아래 세 줄 — ORNL 의 CAD 배치 (B1 · B3 · B5): `부품 배치 | 만든 맵 × 3`. 스위치는 학습 자료의 빈도대로 뽑은 것이다 (타일 위에 적혀 있다).
- 타일 위의 `nearest train map: IoU 0.13 (…)` — 그 맵과 가장 닮은 학습 맵과의 결함 겹침이다. **0.8 을 넘으면 그 학습 맵을 베낀 것으로 본다.**

로그 · `samples.csv` 의 수치:

| 수치 | 뜻 | 바라는 쪽 |
|---|---|---|
| 가장 닮은 학습 맵과의 겹침 (평균 · 최대) | 암기의 정도 | 낮다. 학습이 길어지며 오르기 시작하면 그 앞의 EMA 사본을 쓴다 |
| 베낀 비율 | 겹침이 0.8 이상인 맵의 비율 | 0.1 아래 |
| 켠 종류가 나온 비율 | 스위치를 켠 결함이 맵에 있는가 | 0.9 위 |
| 끈 종류가 나온 비율 | 스위치를 끈 결함이 맵에 있는가 | 0.05 아래 |

맵 17 장에서 낸 값이라 거칠다.

## 스모크 · 시험의 결과 (2026-12-02)

- 스모크 (`--quick`) — GPU 한 대와 두 대 (DDP) 모두 통과, `sample` 도 통과. 로그: `logs/gen_labelmap/smoke_ddp2_quick_2026-12-02.log`.
  DSCNN 예측의 층을 더한 뒤에도 다시 통과했다 (GPU 두 대 · `sample`): `logs/gen_labelmap/smoke_{ddp2,sample}_quick_dscnn_2026-12-02.log`.
- 실제 크기 — GPU 한 대 · batch 8 에서 6.1 step/s · 15.3 GB (2,090 만 파라미터).
- 3,000 step 시험 (GPU 한 대, 10분) — 표본 시트 `experiments/generators/gen_label/only_se_rs/figures/map_s512_probe_w0/samples/step_003000.png`:
  RS 가 가늘고 짧은 가로 토막으로, SE 가 부품 위의 작은 조각으로 나온다. 판을 가로지르는 긴 줄은 아직 없다. 가장 닮은 학습 맵과의 겹침 평균 0.13.
  (`map_s512_probe/` 는 결함 칸의 손실 가중을 10 으로 줬던 시험이다 — 결함이 굵게 번져 가중을 뺐다. PLAN §3.3.)
  **이 시험은 사람 GT 254 장만으로 돌린 것이다** — DSCNN 예측의 층을 더한 298 장으로는 스모크만 했다 (3,000 step 시험을 다시 돌리지 않았다).

## 풀런의 결과 (2026-12-02)

`map_s512` — 30,000 step, GPU 2 · 3, **90.7분** (사용자의 요청으로 Claude 가 띄웠다). 학습 맵 298 장 (기존 GT 99 · HBNU 155 · DSCNN 예측의 SE 층 44).
로그 `logs/gen_labelmap/train_map_s512_2026-12-02.log`, 모델 `checkpoints/gen_labelmap/map_s512/last.pt`.

- **암기는 보이지 않는다** — 가장 닮은 학습 맵과의 겹침 평균 0.28 · 최대 0.51, 베낀 것 없음 (30,000 step 의 시트).
- **모양** — RS 가 판을 가로지르는 가는 줄로 나온다 (3,000 step 시험에서는 짧은 토막뿐이었다). SE 는 부품 위에 놓인다 (99.5%).
- **기본 설정 (EMA 사본 · guidance 2) 은 결함을 너무 적게 그린다.** 뺀 레이어 65 장의 배치 · 그 레이어의 스위치로 맵을 만들어 진짜 맵과 칸 수를 견줬다
  (`experiments/generators/gen_label/only_se_rs/figures/map_s512/code/held_check_2026-12-02/summary.md` — 저장소 코드가 아닌 스크립트):

  | 가중치 · guidance | SE 의 양 (진짜 = 1) | RS 의 양 | 끈 결함이 나온 비율 (SE · RS) | 긴 RS 줄이 있는 맵 (진짜 0.89) |
  |---|---:|---:|---:|---:|
  | EMA · 2 (기본) | 0.16 | 0.24 | 0.28 · 0.18 | 0.32 |
  | EMA · 8 | 0.57 | 0.41 | 0.03 · 0.00 | 0.51 |
  | EMA · 12 | 0.87 | 0.51 | 0.00 · 0.00 | 0.54 |
  | EMA · 16 | 1.16 | 0.63 | 0.00 · 0.00 | 0.62 |
  | 학습용 가중치 · 2 | 0.91 | 0.65 | 0.50 · 0.36 | 0.59 |

  guidance 를 올리면 양이 늘고 끈 결함이 사라진다. SE 는 12 쯤에서 진짜와 비슷해지고, RS 는 16 에서도 0.63 이다.
- **그런데 위의 "양" 은 65 장을 합친 값이고, 배치 하나하나에서는 고르지 않다** (2026-12-03 — 같은 배치 · 같은 처음 잡음으로 guidance 1 · 2 · 5 · 8 · 12 · 16 을 나란히 그린 시트 세 장,
  `experiments/generators/gen_label/only_se_rs/figures/map_s512/guidance_sheets_2026-12-03/` — 배치 12 개 · seed 하나, 칸 수는 `cells.json`):
  어떤 배치는 guidance 를 올릴수록 진짜보다 훨씬 많이 그리고 (`v2021_LPBF/0000216` 의 RS: 진짜 1,033 칸, guidance 5 에 3,112 · 12 에 8,756), 어떤 배치는 어느 값에서도 거의 그리지 않는다
  (`v2021_BJ/0000004` 의 RS 0 칸, `PR-2-636/0001390` 의 RS 진짜 14,860 → 66 – 391 칸, `PR-41-130/0000076` 의 SE 진짜 14,132 → 204 칸 이하).
  16 에서는 끊긴 줄 토막이 늘어 지저분해진다. guidance 로 바뀌지 않는 것: SE 가 부품 한두 개에만 놓인다 (진짜는 여러 부품의 같은 쪽 모서리), 굵은 RS 띠가 나오지 않는다 (늘 가는 줄).
  **guidance 를 올리는 것만으로는 양의 문제가 풀리지 않는다.**
- **HBNU 의 슬라이싱 단면을 부품 배치로 넣어 본 것** (2026-12-03 — `experiments/generators/gen_label/only_se_rs/figures/map_s512/hbnu_slicing_2026-12-03/`: 시트 두 장, 1036² 의 라벨 맵 40 장 (`label_maps_1036.npz` · `maps/`), `maps.json`, 스크립트 `code/slicing_maps.py`).
  단면 (`Data/HBNU/Slicing_Img/…downskin_4…`) 은 공정 PR-2-1363 의 배치다 — 시계 90° 돌려 그 공정의 사진 틀에 놓았다 (라벨의 부품과 겹침 0.84 – 0.93). 10 층 × (guidance 8 · 12) × 처음 잡음 둘, RS · SE 를 둘 다 켰다.
  베끼지 않는다 (가장 닮은 학습 맵과의 겹침 평균 0.28 · 최대 0.51), SE 는 부품 위 (99.6%). 같은 빌드의 진짜 라벨 (115 · 130 · 159 층) 과 견주면 RS 는 0.2 – 0.6 배 (칸 수 2,201 · 13,329 · 18,842 에 만든 것 평균 1,273 · 2,280 · 3,672),
  SE 는 양이 비슷한데 (1,337 · 1,386 · 779 에 459 · 1,567 · 1,047) 자리가 다르다 — 진짜는 모든 부품의 같은 쪽 모서리, 만든 맵은 몇 개의 부품에 제각각이다.
- **그 라벨 맵을 사진 생성 모델 (`gen_photo/only_ornl_gt` 의 `fill_w256`) 에 넣어 본 것** (2026-12-03, 사용자 요청 — 같은 폴더의 `code/slicing_photos.py` · `photo_sheet_{ornl,hbnu}_*.png` · `photos_fill_w256/` (1036² 사진 40 장) · `photos.json`).
  층마다 라벨 맵 하나 (guidance 8) 를 `gen_photo.only_ornl_gt.synth.layer.draw_layers` 로 그렸다 — 세트를 만들 때의 기본 설정, GPU 한 대로 10 장에 139초. 진짜 사진의 가장자리 5% 를 두 가지로 줬다:
  ORNL B3 의 사진 (생성 모델이 배운 장비) 과 HBNU PR-2-1363 의 사진 (생성 모델이 본 적 없는 장비 — `fill_w256` 은 기존 GT 만 배웠다).
  **ORNL 가장자리**: 분말의 밝기가 진짜와 같다 (104 · 진짜 102). SE 는 도포 뒤 사진에 밝은 조각으로, RS 는 가는 어두운 줄로 라벨의 자리에 나온다. 녹인 뒤 사진의 부품은 층마다 밝기도 어둡기도 하고 (중앙값 82 – 214), 분말에 네모난 밝기 얼룩 (창의 자리) 이 보이는 층이 있다.
  **HBNU 가장자리**: HBNU 사진처럼 나오지 않는다 — 안쪽 분말이 가장자리보다 훨씬 밝고 (60 – 86 · 진짜 39), 부품을 어둡게 그린다 (진짜는 밝고 결이 있다), 네모난 얼룩이 심하다. **HBNU 의 사진을 그리려면 HBNU 를 넣어 다시 학습한 사진 생성 모델이 있어야 한다** (`experiments/generators/gen_photo/only_ornl_gt/docker/README.md` 의 2' · 2'' — 아직 돌지 않았다).
- **얼마나 그리는가가 사본마다 다르다** — 10,000 step 의 EMA 사본은 진짜의 두 배를 그리고 스위치를 듣지 않는다 (끈 결함 0.81 · 0.93), 20,000 · 30,000 step 의 사본은 1/5 을 그린다.
  학습용 가중치와 EMA 사본의 차이도 크다. 모델이 결함의 양을 안정되게 배우지 못했다는 뜻이다 — 까닭은 확인하지 못했다.
- DSCNN 예측의 층을 더한 것의 효과는 이 실행만으로는 알 수 없다 (사람 GT 만으로 돌린 실행 `map_s512_gt` 이 아직 없다).

그림: `experiments/generators/gen_label/only_se_rs/figures/map_s512/samples/step_030000.png` (기본 설정), `sheet_step030000_seed42_g12.png` (guidance 12), `sheet_step030000_seed42_g2_trainw.png` (학습용 가중치).
학습용 가중치로 그려 보려면 `GEN_LABELMAP_EXTRA="--weights train"` (`sample` phase — `last.pt` 에만 있다).

## 아직 없는 것

- 맵 세트를 저장하는 단계 (`sampling/write_maps.py` — 부품 배치마다 1036² 의 라벨 맵을 `cache/gen_labelmap/maps/<이름>/` 에).
- 점검 M3 (모양의 통계) · M4 (SE 가 부품 위에 있는가).
- 맵을 만들 때의 guidance 를 정하는 일 — 기본값 2 는 이 모델에 맞지 않는다 (위의 표). 정해진 값은 없다. 올리는 것만으로는 풀리지 않는다 (배치마다 고르지 않다 — 위).
- 사람 GT 만으로 돌린 비교 실행 (`--sources legacy hbnu --run-name map_s512_gt`, 약 1시간 반).
