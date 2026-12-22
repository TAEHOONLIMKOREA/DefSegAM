# 결함 맵 생성 모델 (8 클래스판) — 실행법 (experiments/generators/gen_label/all_8_defects/docker)

부품 배치를 받아 **결함 여덟 종류의 맵** (라벨 맵) 을 만드는 생성 모델이다. `experiments/generators/gen_label/only_se_rs/` (RS · SE 둘만 그린다) 를 복사해 넓힌 것이고, 설계와 근거는 `../PLAN_LABELMAP_C8.md`.

- **만드는 맵의 클래스는 열이다** — Powder · Printed (부품 배치에서 그대로) + IS · PS · RS · RH · SE · SP · OM · DB.
- **학습 자료는 라벨 맵뿐이다** (사진 · 생성 데이터는 읽지 않는다). `gen_label/only_se_rs` 와 같은 298 장을 **한 풀에 섞어** 학습한다:
  기존 (ORNL) 사람 GT 99 장 + HBNU 사람 GT 155 장 + **ORNL 빌드의 DSCNN 예측 가운데 Super-Elevation 이 나온 층 44 장**.
  DSCNN 예측의 층은 사람이 칠한 것이 아니라 모델의 출력이다. 이 층에서는 RS · RH · SE · OM · DB 를 받고 **Spatter 는 기본으로 받지 않는다** (아래 "DSCNN 층에서 받는 결함").
- `experiments/generators/gen_label/only_se_rs/` 와 폴더 · 산출물 · compose 의 프로젝트 이름 · 환경변수가 따로다 — 서로 건드리지 않는다. 이 compose 는 `experiments/generators/gen_label/only_se_rs/` · `experiments/generators/gen_photo/only_ornl_gt/` 를 쓰지 않는다.

> **폴더 이름 (2026-12-13)**: 이 폴더는 `experiments/generators/gen_labelmap_c8/` 이었다가 **`experiments/generators/gen_label/all_8_defects/`** 가 됐다 (사용자 요청 — 생성 모델을 `gen_photo` · `gen_label` 두 묶음으로 가르고,
> 폴더 이름만 보고 무슨 실험인지 알 수 있게. `all_8_defects` = 결함 여덟 종류를 다 그리는 판). 바뀐 것은 폴더의 자리와 그것을 가리키는 모듈 · 경로뿐이다 — 산출물 폴더 (`cache · checkpoints · logs/gen_labelmap_c8/`) ·
> 환경변수 (`GEN_LABELMAP_C8_*`) · compose 의 이름 (`defseg-labelmap-c8`) · 설정 파일 (`config_labelmap_c8.py`) · 로그의 머리말 (`[labelmap-c8]`) 은 그대로다. 옛 기록에 나오는 `gen_labelmap_c8` 은 이 폴더, `gen_labelmap` 은 옆의 `only_se_rs/` 다.

## 처음 한 번

```bash
cd DefSeg_AM/experiments/generators/gen_label/all_8_defects/docker
echo "UID_GID=$(id -u):$(id -g)" > .env      # 이미 있다 (2026-12-03)
```

## phase (`GEN_LABELMAP_C8_PHASE`, 기본값 없음 — 안 주면 사용법만 나온다)

| phase | 하는 일 | 자원 · 시간 |
|---|---|---|
| `scan` | ORNL 빌드 (B2 – B5) 의 DSCNN 예측을 훑어 SE 가 나온 층을 고른다 → `experiments/generators/gen_label/all_8_defects/splits/dscnn_se_v1.json`. **목록은 저장소에 있다 (`gen_label/only_se_rs` 의 것과 같은 44 층) — 고르는 규칙을 바꿨을 때만 돌린다** | CPU, 1분 반 |
| `pool` | 라벨 풀 — 세 출처의 라벨 맵을 512² 의 넓이 비율 그림 (결함 여덟 · 부품 자리 · 라벨 있음) 으로 줄여 모은다 (`cache/gen_labelmap_c8/pool/`) | CPU, 30초. 이미 있으면 건너뛴다 (`GEN_LABELMAP_C8_EXTRA=--overwrite` 로 다시). **2026-12-03 에 만들어 두었다** |
| `train` | 학습 — 세 출처를 한 풀에 섞는다. 라벨 풀이 없거나 설정 · 데이터셋 · 목록이 바뀌었으면 먼저 만든다 | GPU `NPROC` 대 (기본 2 — GPU 2 · 3). 30,000 step 에 약 1시간 반 |
| `sample` | 학습된 모델로 표본 시트를 다시 그린다 | GPU 1대, 1분 |

```bash
# 학습 (풀런 — 사용자가 띄운다. `map_c8_s512` 은 2026-12-03 밤에 돌았다, 101분 — 점검은 experiments/generators/gen_label/all_8_defects/figures/map_c8_s512/code/held_check_2026-12-04/summary.md). 사람 GT 의 라벨 맵 + DSCNN 예측의 SE 층을 섞어 학습한다 (생성 데이터는 쓰지 않는다)
GEN_LABELMAP_C8_PHASE=train docker compose up -d --build
docker compose logs -f
docker compose down

# 끊긴 실행을 이어 돌린다
GEN_LABELMAP_C8_PHASE=train GEN_LABELMAP_C8_EXTRA=--resume docker compose up -d --build

# DSCNN 층의 Spatter 까지 받는다 (run 이름을 달리 준다)
GEN_LABELMAP_C8_PHASE=train GEN_LABELMAP_C8_EXTRA="--dscnn-classes RS RH SE SP OM DB --run-name map_c8_s512_sp" docker compose up -d --build

# 사람 GT 만으로 (DSCNN 예측의 층을 뺀다)
GEN_LABELMAP_C8_PHASE=train GEN_LABELMAP_C8_EXTRA="--sources legacy hbnu --run-name map_c8_s512_gt" docker compose up -d --build

# GPU 한 대로 (batch 가 절반이 된다 — 8)
GEN_LABELMAP_C8_PHASE=train NPROC=1 NVIDIA_VISIBLE_DEVICES=3 docker compose up -d --build

# 표본 시트를 다른 seed · guidance 로, 또는 중간의 EMA 사본으로 (`--weights train` = EMA 사본 대신 학습용 가중치로 — last.pt 만)
GEN_LABELMAP_C8_PHASE=sample NVIDIA_VISIBLE_DEVICES=3 GEN_LABELMAP_C8_EXTRA="--seed 7 --guidance 8" docker compose up --build
GEN_LABELMAP_C8_PHASE=sample NVIDIA_VISIBLE_DEVICES=3 \
  GEN_LABELMAP_C8_EXTRA="--ckpt /workspace/DefSeg_AM/checkpoints/gen_labelmap_c8/map_c8_s512/ema_step_010000.pt" docker compose up --build

# 표본 시트를 결함 생성 규칙을 참고해 그린다 (아래 "결함 생성 규칙") — 시트 이름에 _rules 가 붙는다
GEN_LABELMAP_C8_PHASE=sample NVIDIA_VISIBLE_DEVICES=3 GEN_LABELMAP_C8_EXTRA="--rules --guidance 4" docker compose up --build

# 스모크 (작은 모델 · 128² · 30 step, 1분). 프로젝트 이름을 달리 줘서 풀런의 컨테이너 · 로그를 건드리지 않는다
GEN_LABELMAP_C8_PHASE=train NPROC=1 NVIDIA_VISIBLE_DEVICES=3 GEN_LABELMAP_C8_EXTRA=--quick \
  docker compose -p defseg-labelmap-c8-smoke up --build --exit-code-from defseg-am-labelmap-c8
docker compose -p defseg-labelmap-c8-smoke down      # 스모크를 이어서 또 돌릴 때는 먼저 내린다 (안 내리면 로그가 두 번씩 찍힌다)
```

학습 인자 (`GEN_LABELMAP_C8_EXTRA`): `--steps 30000`, `--holdout f0|none`, `--sources legacy hbnu dscnn`, `--dscnn-classes RS RH SE OM DB`, `--run-name <이름>`, `--batch-size 8`, `--guidance 2`, `--no-augment`, `--resume`, `--quick`.
- `--sources` 는 학습 자료의 출처다 (기본은 셋 다). 고른 출처를 한 풀에 넣고 묶음마다 무작위로 뽑는다 — 단계를 나누지 않는다.
- `--dscnn-classes` 는 DSCNN 예측의 층에서 받아들일 결함이다. 거기에 없는 결함의 화소는 그 층에서 "결함 없음" 으로 읽는다. 풀을 다시 만들지 않는다.
- `--holdout none` 은 검증 몫 65 장까지 학습한다 (배포용 — 그 모델이 만든 것은 v9 의 fold 0 의 판정에 쓸 수 없다. run 이름을 달리 줄 것: `--run-name map_c8_s512_all`).
- 설정을 바꾼 실행은 run 이름을 달리 준다 — 같은 이름으로 `--resume` 하면 학습 레이어나 `--dscnn-classes` 가 다를 때 멈춘다.

GPU: 기본은 2 · 3 이다 (0 · 1 에는 서빙 컨테이너가 있다). GPU 2 에는 다른 서비스가 5.5 GB 를 쓰고 있다 — 이 학습은 한 대에 16.1 GB 라 함께 들어간다.
`gen_label/only_se_rs` 의 compose 와 프로젝트 이름이 달라 (`defseg-labelmap-c8`) 두 학습을 함께 띄울 수는 있지만, 둘 다 GPU 2 · 3 을 쓰므로 한 대에 32 GB 가 넘는다 — 함께 띄우지 않는다.

## 결함 생성 규칙 (2026-12-13)

맵을 그릴 때 **결함 생성 규칙** 을 참고하게 할 수 있다 (사용자 요청). 규칙은 이 폴더가 아니라 묶음의 `experiments/generators/gen_label/rules/` 에 있다 —
표 `defect_rules.py` · 적용 코드 `apply.py` · 설명과 근거 · 측정 `RULES.md` (**먼저 볼 것**). 이 모델의 그리기 코드가 그 폴더를 임포트한다 (`sampling/draw.py` — 이 폴더가 `common` 밖에서 임포트하는 하나뿐인 것이다).

| 규칙 | 내용 | 언제 걸리나 |
|---|---|---|
| 자리 (분류 체계) | SE · OM 은 부품 위, IS · PS · SP · DB 는 분말 위, RS · RH 는 어디든 | **그릴 때** — 그리기 단계마다 놓일 수 없는 칸에서 그 결함을 끈다 (`models/diffusion.py::sample_maps(allowed=…)`) |
| 헷갈리는 쌍 (분류 체계) | 부품 위의 SP ↔ 분말 위의 OM 은 자리대로 다시 읽는다 (스위치를 켠 결함으로만) | 그린 뒤 |
| 같은 쪽 (사람 GT 측정) | SE · OM 을 부품마다 뒤집어 한 레이어의 모든 부품에서 같은 쪽을 보게 한다 | 그린 뒤 — 쪽을 줬을 때만 |
| RS 줄 (분류 체계) | 끊긴 줄을 잇고 (틈 48 칸 미만) 줄이 아닌 조각을 지운다 | 그린 뒤 |
| IS · PS 는 넓은 영역 한두 군데 (사용자가 준 규칙 — "자잘하게 여러 군데가 생기지 않는다 · PS 도 똑같다") | IS · PS 마다 큰 영역 둘까지만 남기고 나머지 조각을 지운 뒤, 지운 칸 수만큼 남긴 영역을 넓힌다 (레이어의 양은 그대로) | 그린 뒤 — 맨 나중에 |
| 규모 — IS 는 판의 40% 이상 · PS 는 20% 이상 (사용자가 준 규칙 — "규모도 규칙으로 걸어줘") | 위에서 남긴 영역을, 그 결함의 칸 수가 맵의 40% · 20% 에 닿을 때까지 넓힌다 (결함 없는 분말 칸만 칠한다). **스위치를 켠 결함에만** — 모델이 그리지 않은 맵에는 만들어 넣지 않는다 | 그린 뒤 — 맨 나중에 |
| 모양 — IS · PS 는 판 가장자리에서 굽은 경계로 들어온다 (사용자가 준 규칙 — "모양도 규칙으로 걸어줘") | 남긴 영역을 제자리에서 넓히는 대신, 그 영역에서 가장 가까운 가장자리 (왼쪽 · 위 · 아래) 에서 반타원꼴 · 물결치는 경계의 영역이 위의 칸 수만큼 판 안으로 들어오게 **다시 놓는다** (결함 없는 분말 칸만 칠한다 — 모델이 그린 칸은 지운다) | 그린 뒤 — 맨 나중에 |

- **기본은 끔이다.** `sample` phase 에 `GEN_LABELMAP_C8_EXTRA="--rules"` 를 주거나 코드에서 `draw.draw_maps(…, use_rules=True, sides=…)` 를 부를 때만 걸린다.
  끈 채로 그린 맵은 규칙을 넣기 전과 칸 하나 다르지 않다. 학습 중의 표본 시트는 늘 규칙 없이 그린다.
- `--side auto` (기본) = 시트의 줄 (배치) 마다 쪽을 사람 GT 의 빈도대로 뽑는다 (같은 쪽이 아닌 레이어를 뽑으면 쪽 없음 — 줄 머리에 `side: -`), `--side none` = 쪽의 규칙 없이, `--side -150` = 모든 줄에 그 방향 (도. 0 오른쪽 · 90 위 · ±180 왼쪽 · −90 아래).
  **한 빌드의 층들에는 같은 쪽을 준다** (`draw.pick_sides(1, rng) * 층 수`).
- 효과 (뺀 65 레이어의 배치 · guidance 4 · 같은 잡음 — `../figures/map_c8_s512/code/rules_check_2026-12-13/`): SE 의 쪽 일치도 0.30 → 0.86 (진짜 0.95) · OM 0.33 → 0.93 (진짜 1.00),
  RS 의 조각 38 → 16 개 (진짜 6) · 줄의 길이 150 → 200 칸 (진짜 319), 자리 밖의 칸 (DB 6.7% · IS 3.8% · SP 2.6%) → 0. 양은 SE 가 11% · DB 가 15% 준다.
  IS 의 영역 수 16.5 – 21 → 2 (진짜 1) · PS 15 – 16.5 → 2 (진짜 2), 큰 영역 둘에 든 칸 IS 46 – 48% · PS 67 – 71% → 100%, 양은 둘 다 그대로 (`regions_check.log` · 시트 `sheet_regions.png` — 규모의 규칙을 넣기 전의 값).
  **규모의 규칙** (같은 날 저녁에 더했다 — `size_check.log` · 시트 `sheet_size.png`): 켠 IS 가 판의 2 – 5% → 전부 40.0%, 켠 PS 가 7 – 14% → 전부 20% 이상. 영역은 그대로 두 군데 이하이고 다른 결함은 한 칸도 바뀌지 않는다.
  IS 의 칸의 86 – 95% · PS 의 29 – 53% 가 규칙이 넓힌 칸이다 (모양은 팔각형으로 번진 덩어리). 사람 GT 의 라벨은 이 규모가 아니다 (IS 40% 이상은 51 장 가운데 2 장) — 사용자의 결정으로 건다.
  이 규칙을 켜면 시트 아래의 "가장 닮은 학습 맵과의 겹침" 이 오른다 (평균 0.29 → 0.43 — 넓은 영역끼리 겹쳐서다. 베낀 것이 아니다).
  **모양의 규칙** (같은 날 밤에 더했다 — `shape_check.log` · 시트 `sheet_shape.png` · `sheet_shape_both.png` · 사람 GT 의 본보기 `sheet_shape_gt.png`): 가장자리에 닿은 영역에 든 칸이 IS · PS 모두 100% (모양을 끄면 PS 67 – 95%),
  오른쪽 가장자리에서 들어오는 맵 0 (사람 GT 에서 거의 없다 — 끄면 PS 의 17 – 42%), 칸 수 · 영역 수 · 다른 결함은 그대로다. **영역의 모양은 전부 규칙이 만든 것이다** (반타원에 물결을 얹은 꼴) —
  모델이 정하는 것은 어느 가장자리의 어디쯤인가뿐이고, 모델이 그린 칸은 IS 의 69 – 90% · PS 의 54 – 64% 만 남는다. 겹침 수치는 그대로다 (평균 0.43 · 최대 0.75).
- **규칙이 고치지 못하는 것**: RS 의 줄 수 (진짜의 세 배쯤 되는 높이에 그린다), IS · PS 의 경계의 여러 모양 (규칙이 놓는 것은 반타원꼴 하나다 — 진짜는 부품 사이로 갈라지거나 위 · 아래에서 함께 들어오기도 한다),
  OM 의 양, 레이어마다의 양 — `RULES.md` §5.
- 확인 (2026-12-13, 로그 `logs/gen_labelmap_c8/{sample_rules, smoke_train_quick_rules}_2026-12-13.log`): compose 의 `sample --rules --guidance 4` (풀런 모델 — 시트 `samples/sheet_step030000_seed42_g4_rules.png`) · `train --quick` (규칙 없는 미리보기가 전처럼 돈다).
  IS · PS 의 규칙을 더할 때마다 `sample --rules --guidance 4` 를 다시 돌렸다 (`sample_rules_regions` · `sample_rules_size` · `sample_rules_shape_2026-12-13.log` — 지금의 시트는 마지막 것, 모양의 규칙까지 켠 것이다).

## DSCNN 층에서 받는 결함

층은 `gen_label/only_se_rs` 와 같은 44 층이다 (B2 28 · B3 6 · B4 6 · B5 4 — DSCNN 이 SE 를 30 화소 이상 냈고 그 절반 이상이 CAD 의 부품 위인 층). 부품 배치는 CAD 다.
DSCNN 의 12-class 를 `pbf-2026.11` 로 옮겨 읽는다 (v9 의 S1 과 같은 표):

| DSCNN 의 클래스 | 읽는 법 | 44 층에 든 양 |
|---|---|---|
| Recoater Streaking → RS, Super-Elevation → SE | **받는다** | RS 38 층 (중앙값 7,600 화소), SE 44 층 (40 층은 30 – 177 화소의 점, 4 층은 큰 조각) |
| Over Melting → OM, Debris → DB, Recoater Hopping → RH | **받는다** | OM 22 층 (중앙값 320 화소), DB 7 층, RH 없음 |
| Spatter → SP | **기본으로 받지 않는다** ("결함 없음" 으로 읽는다) | 44 층 전부, 한 층에 중앙값 10 만 화소 (판의 9.2%) |
| Incomplete Spreading · Swelling · Misprint · Under Melting | 라벨 없음 (손실에서 뺀다) | 한 층에 중앙값 28,000 화소 |

Spatter 를 뺀 까닭: 받으면 학습 자료의 Spatter 본보기 가운데 58% 가 DSCNN 의 것이 된다 (사람 GT 81 만 칸 · DSCNN 층 112 만 칸). 이 층들은 SE 를 늘리려고 넣은 것이다.
받으려면 `--dscnn-classes RS RH SE SP OM DB`. `gen_label/only_se_rs` 처럼 RS · SE 만 받으려면 `--dscnn-classes RS SE`.
전부 받은 맵과 기본 맵을 나란히 놓은 그림: `experiments/generators/gen_label/all_8_defects/figures/code/pool_check_2026-12-03/training_maps_dscnn.png`.

## 산출물

| 경로 | 내용 |
|---|---|
| `cache/gen_labelmap_c8/pool/pool_v1_s512.{npz,json}` | 라벨 풀 (363 장 × 10 채널 × 512², 6.5 MB) 과 레이어의 기록 (key · 출처 · 클래스별 화소 수 `px` · 칸 수 `cells`) |
| `checkpoints/gen_labelmap_c8/<run>/last.pt` | 이어 돌리기용 (학습용 가중치 · EMA 사본 · optimizer · step) |
| `checkpoints/gen_labelmap_c8/<run>/ema_step_NNNNNN.pt` | EMA 사본만, 2,500 step 마다 (지우지 않는다 — 암기가 시작되면 그 앞의 것을 쓴다) |
| `experiments/generators/gen_label/all_8_defects/figures/<run>/samples/step_NNNNNN.png` | 표본 시트 (2,500 step 마다) |
| `experiments/generators/gen_label/all_8_defects/figures/<run>/{run.json, curve.csv, samples.csv}` | 설정 · 손실 곡선 · 표본 시트마다의 암기 수치와 클래스별 칸 비율 |
| `experiments/generators/gen_label/all_8_defects/figures/code/pool_check_2026-12-03/` | 학습 자료의 측정과 학습 맵의 그림 (`summary.md`) |
| `logs/gen_labelmap_c8/` | 2026-12-03 의 compose 로그 (라벨 풀 · 스모크 · 200 step 시험) |

run 이름의 기본은 `map_c8_s512` 다.

## 표본 시트를 읽는 법

한 줄 = 부품 배치 하나, 네 칸:

- 위 여섯 줄 — **학습에서 뺀 사람 GT 의 배치** (기존 GT 3 · HBNU 3, 여덟 종류가 고루 보이게 고른 것): `부품 배치 | 진짜 맵 | 만든 맵 1 | 만든 맵 2`. 스위치는 그 레이어의 것이다.
- 아래 세 줄 — **ORNL 의 CAD 배치** (B1 · B3 · B5): `부품 배치 | 만든 맵 1 | 만든 맵 2 | 만든 맵 3`. 스위치는 학습에 쓴 사람 GT 의 빈도대로 뽑는다.
- 색은 시트 머리의 범례 — 분말 어두운 회색 · 부품 밝은 회색 · 결함 여덟은 레이블 체계의 색 (IS 분홍 · PS 보라 · RS 빨강 · RH 노랑 · SE 하늘 · SP 자홍 · OM 초록 · DB 주황).
- 타일 위의 글: 켠 종류 (`on: RS SE SP`), "nearest train map: IoU …" = 가장 닮은 학습 맵과의 결함 겹침 (암기 점검 — 0.8 을 넘으면 베낀 것으로 센다).

로그와 `samples.csv` 에 적히는 값:
- `near_mean` · `near_max` · `copy_share` — 암기. 오르기 시작하면 그 앞의 EMA 사본을 쓴다.
- `on_hit` · `off_hit` — 켠 종류가 나온 비율 · 끈 종류가 나온 비율 (맵 21 장 × 여덟 종류라 거친 값이다).
- 로그의 "종류마다 (켠 맵 → 그 가운데 나온 맵)" — 드문 종류 (RH · DB · IS) 가 켰을 때 나오는지 본다.
- `cells_<종류>` — 만든 맵에서 그 결함이 차지한 칸의 비율.

`gen_label/only_se_rs` 의 풀런에서는 기본 설정 (EMA 사본 · guidance 2) 이 결함을 진짜의 1/5 쯤만 그렸다. 이 모델도 풀런 뒤에 `sample` phase 로 guidance 를 바꿔 가며 (`--guidance 4 | 8 | 12`) 봐야 한다.

## 스모크의 결과 (2026-12-03)

| | 결과 |
|---|---|
| `pool` | 363 장 (기존 GT 121 · HBNU 198 · DSCNN 층 44), 26초 |
| `train --quick`, GPU 한 대 | 통과 (30 step, 표본 시트 2 장) |
| `train --quick --dscnn-classes RS RH SE SP OM DB`, GPU 두 대 (DDP) | 통과 |
| `sample` (quick 모델) | 통과 |
| `train --quick --resume` | 같은 설정이면 이어진다 · `--dscnn-classes` 가 다르면 멈춘다 (exit 1) |
| 실제 크기 200 step, GPU 한 대 | 6.0 step/s · 16.1 GB · 표본 시트 55초 |

스모크 · 시험의 가중치와 그림은 지웠다 (로그만 남겼다).

## 아직 없는 것

- 풀런과 그 결과의 점검.
- 맵 세트를 저장하는 단계 (`sampling/write_maps.py`) — `gen_label/only_se_rs` 에도 없다.
