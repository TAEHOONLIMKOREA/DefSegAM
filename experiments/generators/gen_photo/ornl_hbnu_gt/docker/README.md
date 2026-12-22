# DefSeg-AM gen_photo/ornl_hbnu_gt — Docker 사용법

> **결함 맵 → 사진 두 장** 을 그리는 생성 모델 가운데 **HBNU 사람 GT 까지 학습하는 판** 이다 — 모델 `fill_w256_cond_gtall`
> (사람 GT 324 레이어 전부 = 기존 GT 125 + HBNU 199, 장비 · 밝기 입력, 가장자리의 진짜 화소 없이 사진 전체를 그린다).
> 기존 GT 만 학습한 판 (모델 `fill_w256` — 진짜 사진의 가장자리 5% 를 받아 안쪽만 그린다) 은 [`../../only_ornl_gt/`](../../only_ornl_gt/docker/README.md) 다.
> **2026-12-11 에 그 폴더를 복사해 갈랐다** (사용자 요청). 서로 임포트하지 않는다 — 의존은 `common` 뿐이고, 앞으로의 개발은 이 폴더에서 한다.
> 설계의 본문 (창 · 그릴 자리 · 모델 · 확산 과정) 은 gen_photo/only_ornl_gt 의 계획서 [../../only_ornl_gt/PLAN_GENAUG.md](../../only_ornl_gt/PLAN_GENAUG.md) 에 있다 (코드의 주석이 말하는 "PLAN §…" 이 그 문서다). 이 폴더에 계획서는 따로 없다.
> 호스트의 `DefSeg_AM/venv` (torch 2.9.1+cu128) 를 read-only bind mount 하여 그대로 쓴다. 새 패키지는 쓰지 않는다.

> **폴더 이름 (2026-12-13)**: 이 폴더는 `experiments/generators/gen_photo_hbnu/` 였다가 **`experiments/generators/gen_photo/ornl_hbnu_gt/`** 가 됐다 (사용자 요청 — 생성 모델을 `gen_photo` · `gen_label` 두 묶음으로 가르고,
> 폴더 이름만 보고 무슨 실험인지 알 수 있게. `ornl_hbnu_gt` = 기존 (ORNL) 사람 GT 와 HBNU 사람 GT 를 다 학습한 판). 바뀐 것은 폴더의 자리와 그것을 가리키는 모듈 · 경로뿐이다 — 산출물 폴더 (`cache · checkpoints · logs/gen_photo_hbnu/`) ·
> 환경변수 (`GEN_PHOTO_HBNU_*`) · compose 의 이름 (`defseg-photo-hbnu`) · 설정 파일 (`config_photo_hbnu.py`) · 로그의 머리말 (`[photo-hbnu]`) 은 그대로다. 옛 기록에 나오는 `gen_photo_hbnu` 는 이 폴더, `gen_photo` 는 옆의 `only_ornl_gt/` 다.

**용어**

| 말 | 뜻 |
|---|---|
| step | 창 한 묶음 (GPU 수 × 16장) 을 보고 가중치를 한 번 고치는 것 |
| EMA | 학습용 가중치와 따로 들고 가는 평균 사본. 그림을 그릴 때는 이 사본을 쓴다 |
| 창 | 1036² 사진에서 잘라 낸 256×256 조각. 생성 모델은 창 하나를 다룬다 |
| 표본 시트 | 같은 창들을 생성 모델이 어떻게 그리는지 모아 놓은 그림. 학습이 진행되는 것을 눈으로 본다 |
| 라벨 맵 | "이 화소는 Powder, 저 화소는 RS" 를 적은 지도. 생성 모델의 입력이다 |
| 장비 · 밝기 입력 | 라벨 맵과 함께 모델에 주는 두 값 — 어느 장비의 사진인가 (이름표) 와 그 레이어의 밝기 (사진 두 장의 화소 중앙값) |
| guidance | 그릴 때 라벨 맵을 따르는 세기. 1 = 모델이 배운 그대로, 클수록 라벨을 세게 따른다 (기본 2) |
| holdout | 생성 모델이 읽지 않는 사람 GT 의 목록. 그 종류 (`gt_all` · `hbnu_f0` …) 가 읽는 출처 (기존 GT · HBNU) 도 정한다 |

## gen_photo/only_ornl_gt 와 달라진 것

코드는 가른 날의 gen_photo/only_ornl_gt 와 같다. 달라진 것은 이름, 학습의 기본값 셋, 덮어쓰기 확인 하나다.

| | `gen_photo/only_ornl_gt` (기존 GT 만) | `gen_photo/ornl_hbnu_gt` (이 폴더) |
|---|---|---|
| 모델 | `fill_w256` | `fill_w256_cond_gtall` |
| 모듈 | `DefSeg_AM.experiments.generators.gen_photo.only_ornl_gt.…` | `DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.…` |
| 설정 파일 | `config_genaug.py` | `config_photo_hbnu.py` |
| compose 프로젝트 · 서비스 | `defseg-genaug` · `defseg-am-genaug` | `defseg-photo-hbnu` · `defseg-am-photo-hbnu` |
| 환경변수 | `GENAUG_PHASE` · `GENAUG_EXTRA` · `GENAUG_SET` | `GEN_PHOTO_HBNU_PHASE` · `GEN_PHOTO_HBNU_EXTRA` · `GEN_PHOTO_HBNU_SET` |
| 로그의 머리말 | `[genaug]` | `[photo-hbnu]` |
| 가중치 | `checkpoints/genaug/<run>/` | `checkpoints/gen_photo_hbnu/<run>/` |
| 세트 | `cache/genaug/sets/<세트>/` | `cache/gen_photo_hbnu/sets/<세트>/` |
| 그림 · 점검 | `experiments/generators/gen_photo/only_ornl_gt/figures/` | `experiments/generators/gen_photo/ornl_hbnu_gt/figures/` |
| 로그를 모아 둔 곳 | `logs/genaug_*.log` | `logs/gen_photo_hbnu/` |
| `train` 의 기본 run 이름 | `fill_w256` | `fill_w256_cond_gtall` |
| `--holdout` 의 기본값 | `both` (기존 GT 87 레이어) | `gt_all` (기존 GT 125 + HBNU 199) |
| 장비 · 밝기 입력 | 끔 (`--cond` 로 켠다) | **켬** (`--no-cond` 로 끈다) |
| 같은 이름의 run 이 이미 있을 때 | 묻지 않고 덮어쓴다 | `--resume` 이 아니면 **멈춘다** (`--quick` 은 예외) |

- 기본값을 바꾼 까닭: 인자 없이 `train` 을 주면 이 폴더의 모델 (2026-12-03 의 풀런) 과 같은 설정이 되게 하려는 것이다.
  그러면 인자 없는 `train` 이 지금의 모델을 덮어쓰게 되므로 (run.json · curve.csv 는 시작하자마자, 가중치는 5,000 step 의 첫 저장에서) 멈추는 확인을 넣었다.
- 공용 배경 캐시 `cache/ornl_canvas_sz1036/` 는 두 폴더가 함께 쓴다.
- **v7 · v9 가 세트를 이름으로 찾는 곳은 gen_photo/only_ornl_gt 의 `cache/genaug/sets/` 다.** 이 폴더가 만든 세트를 분할 모델의 학습에 쓰려면 v7 의 학습 스크립트에 폴더 경로를 주거나 (`--synth-set <경로>` — compose 의 `DEFSEG_V7_SYNTH_SET` 은 `cache/genaug/sets/` 아래의 이름만 확인한다),
  v9 의 `config_v9.INSERT_SETS_DIR` 을 고쳐야 한다. 지금 이 폴더가 만든 세트는 없다.

## 사전조건

- NVIDIA driver + nvidia-container-toolkit (host), Docker / docker compose v2, `DefSeg_AM/venv`
- `Data/ORNL/DSCNN_Dataset_pbf-2026.11` — 기존 사람 GT 를 `pbf-2026.11` 로 변환한 데이터셋 (v6 의 `convert` phase 가 만든다)
- `Data/HBNU/HBNU_Dataset_pbf-2026.11` — HBNU 사람 GT (호스트에서 `python -m DefSeg_AM.experiments.segmentation.v9_staged.data.convert_diva`). 기존 GT 만 읽는 종류 (`--holdout both | inlayer`) 를 준 때만 없어도 된다
- `cache/ornl_canvas_sz1036/` — 공용 배경 캐시. 2026-11-17 에 다섯 빌드를 만들어 두었다 (3,167 레이어, 9.5 GB). 없으면 `canvas` phase 로 만든다
- 호스트 UID/GID 매칭용 `.env` (없으면 1000:1000 으로 돌아 산출물 쓰기에 실패한다)

```bash
cd DefSeg_AM/experiments/generators/gen_photo/ornl_hbnu_gt/docker
echo "UID_GID=$(id -u):$(id -g)" > .env
```

## 순서

```bash
cd DefSeg_AM/experiments/generators/gen_photo/ornl_hbnu_gt/docker

# 1) 생성 모델 학습 — GPU 2 · 3, 100,000 step, 약 8시간 반. 사람 GT 324 레이어의 사진과 주석 없는 ORNL 배경 (B3 · B4 · B5) 을 학습한다 (생성 데이터는 쓰지 않는다).
#    인자 없이 = 2026-12-03 의 풀런 fill_w256_cond_gtall 의 설정 (holdout gt_all · 장비 · 밝기 입력 · edge-frac 0).
#    **그 모델이 이미 있어서 지금은 FATAL 로 멈춘다** — 이어 돌리려면 --resume, 새로 학습하려면 --run-name 을 달리 준다
GEN_PHOTO_HBNU_PHASE=train GEN_PHOTO_HBNU_EXTRA="--run-name fill_w256_cond_gtall_r2" docker compose up -d --build      # 이름은 본보기
docker compose logs -f
#    중간에 끊겼으면 이어 돌린다 (5,000 step 마다 저장한다)
GEN_PHOTO_HBNU_PHASE=train GEN_PHOTO_HBNU_EXTRA="--run-name fill_w256_cond_gtall_r2 --resume" docker compose up -d --build

# 1') v9 의 fold 0 검증 레이어를 뺀 모델 — 기존 GT 87 + HBNU 156 레이어. 이 모델이 그린 데이터는 fold 0 의 비교에 넣을 수 있다 (gt_all 의 모델은 어느 fold 에도 넣을 수 없다)
GEN_PHOTO_HBNU_PHASE=train GEN_PHOTO_HBNU_EXTRA="--holdout hbnu_f0 --run-name fill_w256_cond_hbnuf0" docker compose up -d --build

# 2) 표본 시트를 다시 — 다른 창 · 다른 seed · 다른 guidance 로 (GPU 1대, 1–2분). 기본은 fill_w256_cond_gtall 의 last.pt
GEN_PHOTO_HBNU_PHASE=sample NVIDIA_VISIBLE_DEVICES=2 GEN_PHOTO_HBNU_EXTRA="--per-class 4 --seed 7" docker compose up --build

# 스모크 — 작은 모델 · 64 창 · 30 step (GPU 1대) / 배선 점검 (CPU, 1–2분)
GEN_PHOTO_HBNU_PHASE=train NPROC=1 NVIDIA_VISIBLE_DEVICES=3 GEN_PHOTO_HBNU_EXTRA=--quick docker compose -p defseg-photo-hbnu-smoke up --build --exit-code-from defseg-am-photo-hbnu
GEN_PHOTO_HBNU_PHASE=selftest NVIDIA_VISIBLE_DEVICES=none docker compose -p defseg-photo-hbnu-smoke up --build --exit-code-from defseg-am-photo-hbnu
docker compose -p defseg-photo-hbnu-smoke down

docker compose down
```

- gen_photo/only_ornl_gt 의 학습과 함께 띄우지 않는다 — 둘 다 GPU 2 · 3 에 한 대당 24 GB 를 쓴다.
- 레이어를 통째로 그리는 것 (가장자리 없이) 은 아직 phase 가 아니다 — `synth/layer.py` 의 `draw_layers(frame=False, source=…, bright=…)` 를 스크립트에서 부른다
  (본보기: `experiments/generators/gen_photo/ornl_hbnu_gt/figures/fill_w256_cond_gtall/code/noframe_check_2026-12-04/noframe_check.py` — 가르기 전에 쓴 것이라 임포트가 옛 이름이다).

## Phase

| `GEN_PHOTO_HBNU_PHASE` | 하는 일 | GPU | 걸리는 시간 |
|---|---|---|---|
| (없음) | 사용법만 찍고 끝난다 | – | – |
| `selftest` | 배선 점검 — holdout, 학습 창, 모델, 확산 과정, "그릴 자리 밖은 그대로", 장비 · 밝기 입력, 가장자리 없이 그리기 | – | 1–2분 |
| `train` | 생성 모델 학습 | `NPROC` 대 | 100,000 step 에 515분 (GPU 2대 — 2026-12-03 의 풀런) |
| `sample` | 학습된 모델로 표본 시트 | 1대 | 1–2분 |
| `canvas` · `q0` · `synth` · `insert` · `check` | gen_photo/only_ornl_gt 에서 그대로 가져온 phase — 아래 "가져온 phase" | | |

## 환경변수

| 변수 | 기본값 | 뜻 |
|---|---|---|
| `GEN_PHOTO_HBNU_PHASE` | (없음) | 위 표 |
| `GEN_PHOTO_HBNU_EXTRA` | (없음) | 스크립트에 그대로 넘기는 인자 |
| `NVIDIA_VISIBLE_DEVICES` | `2,3` | 쓸 GPU. GPU 0 · 1 에는 서빙 컨테이너 (`defsegam-api-v4`, `diva-sam-service`) 가 있다 |
| `NPROC` | `2` | 학습 프로세스 수 = GPU 수. `NVIDIA_VISIBLE_DEVICES` 의 개수와 맞춘다 |
| `GEN_PHOTO_HBNU_SET` | `w600_v1` | `check` 가 볼 세트의 이름 (`cache/gen_photo_hbnu/sets/` 아래 — 지금은 없다) |

`GEN_PHOTO_HBNU_EXTRA` 에 넣을 수 있는 `train` 의 인자 (기본값은 `config_photo_hbnu.py`):

| 인자 | 기본값 | 뜻 |
|---|---|---|
| `--quick` | – | 스모크. 작은 모델 · 64 창 · 30 step. 산출물은 `<run>_quick` 에 따로 쌓인다 |
| `--resume` | – | `checkpoints/gen_photo_hbnu/<run>/last.pt` 에서 이어 돌린다 |
| `--run-name` | `fill_w256_cond_gtall` | 산출물 폴더 이름. **같은 이름의 `last.pt` 가 있으면 `--resume` 없이는 멈춘다** |
| `--holdout` | `gt_all` | 보지 않을 사람 GT — **읽는 출처도 이것이 정한다.** `gt_all` = 기존 GT 125 + HBNU 199 전부 (아무것도 빼지 않는다 — 배포만을 위한 모델), `hbnu_f0` = 기존 GT 87 + HBNU 156 (v9 의 fold 0 검증 43 레이어를 뺀다), `hbnu_all` = 기존 GT 87 + HBNU 199 (`splits/holdout_v2.json`). `both` · `inlayer` 는 기존 GT 만 읽는다 — 그 모델은 gen_photo/only_ornl_gt 의 것이다. ckpt 에 적히고, 그 모델로 그리는 쪽이 같은 레이어를 읽는다 |
| `--cond` / `--no-cond` | 켬 | 장비 · 밝기 입력을 넣는다 — 가장자리의 진짜 화소 없이 사진 전체를 그리는 모델 |
| `--edge-frac` | 0 | 주석 없는 ORNL 창을 놓지 않는 가장자리. 0 = 사진 끝까지 놓는다. 사람 GT 의 창은 처음부터 사진 끝까지 놓았다 |
| `--steps` | 100000 | 학습 길이 |
| `--normal-builds` | `B3` | 라벨 맵에 Powder / Printed 를 적어 줄 빌드. `none` = 적지 않는다 |
| `--train-builds` | `B3 B4 B5` | 주석 없는 배경으로 쓸 빌드. `none` = 사람 GT 창만 |
| `--no-amp` | – | bfloat16 을 끄고 fp32 로 (GPU 당 31 GB — 권하지 않는다) |
| `--batch-size` | 16 | GPU 당. 32 는 32 GB 에 들어가지 않는다 |

## 가장자리까지 그리는 모델 (2026-12-03 — 이 폴더의 모델이 만들어진 까닭)

기존 GT 만 학습한 모델 `fill_w256` 은 레이어를 통째로 그릴 때 **진짜 사진의 가장자리 5% (52 px) 를 받아 안쪽만 그린다.** 라벨 맵에는 "어느 장비의 사진인가" 가 없어서,
그 화소가 밝기의 기준이었다 (가장자리 없이 그리면 평균 밝기가 약 30 단계 어긋나고 부품이 밝게도 검게도 그려진다 — experiments/segmentation/v7_aug/PLAN_v7.md 의 V4).
그래서 진짜 사진이 없는 배치 (슬라이싱 단면으로 만든 라벨 맵 등) 는 그릴 수 없고, 본 적 없는 장비 (HBNU) 의 가장자리를 줘도 그 밝기를 따라가지 못한다
(`experiments/generators/gen_label/only_se_rs/figures/map_s512/hbnu_slicing_2026-12-03/` — 안쪽 분말 60 – 86, 가장자리 39).

사용자의 결정 둘: 생성 모델의 학습에 HBNU 를 넣는다 — 사람 GT 를 전부 (2026-12-01. `gt_all` = 기존 GT 125 + HBNU 199, 아무것도 빼지 않는다), 가장자리를 남기는 방식을 없애고 모델을 다시 만든다 (2026-12-03). 바꾼 것은 셋이다.

| 바꾼 것 | 내용 |
|---|---|
| **장비 · 밝기 입력** (`--cond`, 이 폴더의 기본) | 가장자리가 하던 일을 입력 둘이 대신한다. **장비** = 이름표 (기존 GT 는 소스 8 개, HBNU 는 장비 번호 `hbnu_mc2` · `hbnu_mc41`, 주석 없는 배경은 `ornl_B3` · `ornl_B4` · `ornl_B5`), **밝기** = 그 레이어의 사진 두 장의 화소 중앙값. 밝기를 따로 넣는 까닭: 같은 장비 안에서도 공정마다 다르다 (HBNU 장비 2 번의 195 레이어: 11 – 98). 둘 다 학습 중 10% 는 "모름" 으로 바꾼다 — 주지 않고도 그릴 수 있다. 시간 임베딩에 더하고, 0 에서 시작한다 |
| **ORNL 창의 5% 규칙** (`--edge-frac`, 기본 0) | 주석 없는 ORNL 배경 사진은 바깥 5% 에 창을 놓지 않았다 (판 밖 · 모서리의 밝은 얼룩). 이제 사진 끝까지 놓는다. 다만 그 띠의 화소에는 정상 라벨 (Powder) 을 적지 않고 "모름" 으로 둔다 — 얼룩을 Powder 라 가르치지 않으려는 것. **사람 GT 의 창에는 처음부터 이 규칙이 없었다** (아무 데서나 자른다) |
| **가장자리 없이 그리기** (`synth/layer.py` 의 `draw_layers(frame=False, source=…, bright=…)`) | 진짜 화소를 하나도 쓰지 않고 1036² 전체를 그린다 (창 6 × 6 = 36 개 — 가장자리를 남길 때는 25 개). 첫 창은 아는 화소 없이, 나머지는 먼저 그린 이웃 창을 이어 그린다 |

- 장비의 표는 학습할 때 정해 ckpt 에 적힌다 (`config["sources"]` — 그릴 때 이 순번으로 부른다. 학습 로그의 "장비 · 밝기 입력" 줄에도 찍힌다).
- 표본 시트에 **E 줄** ("nothing known") 이 있다 — 장비마다 창 하나를 아는 화소 없이 그린 것. 왼쪽의 진짜 창과 밝기 · 결이 같은지가 이 모델의 관문이다.
- `draw_layers` 의 기본값은 `frame=True` (옛 방식) 다 — 가장자리 없이 그리려면 `frame=False` 와 `source` · `bright` 를 준다.

## 풀런 `fill_w256_cond_gtall` (2026-12-03 – 04)

2026-12-03 22:33 – 2026-12-04 07:08, 사용자가 띄웠다 — 100,000 step · GPU 2 · 3 · 515분. 그때의 명령은 gen_photo/only_ornl_gt 의 compose 로 준
`GENAUG_EXTRA="--holdout gt_all --cond --run-name fill_w256_cond_gtall"` 이고, 지금 이 폴더에서는 인자 없는 `train` 이 같은 설정이다.

- 모델 `checkpoints/gen_photo_hbnu/fill_w256_cond_gtall/{last.pt, ema_step_025000 … 100000.pt}`, 로그 `logs/gen_photo_hbnu/train_fill_w256_cond_gtall_2026-12-03.log`,
  설정 · 곡선 · 표본 시트 `experiments/generators/gen_photo/ornl_hbnu_gt/figures/fill_w256_cond_gtall/{run.json, curve.csv, samples/}` (2026-12-11 에 gen_photo/only_ornl_gt 의 자리에서 옮겨 왔다).
- 읽은 사람 GT 는 324 레이어 (기존 GT 125 + HBNU 199), 결함 객체는 SE 1,865 · SP 5,807 · OM 707 · RS 1,506 · IS 204 · RH 5,614 · DB 747.
- 장비 표 13 개 — 순번은 0 `hbnu_mc2` (195 레이어) · 1 `hbnu_mc41` (4) · 2 `v2021_BJ` · 3 `v2021_LPBF` · 4 `v2022_17-4PH` · 5 `v2022_BJ_H13` · 6 `v2022_GammaPrint` · 7 `v2022_Inc718_1` · 8 `v2022_Inc718_2` · 9 `v2022_Maraging` · 10 – 12 `ornl_B3 – B5`.
- **배포만을 위한 모델이다** — 모든 검증 레이어를 보므로 이 모델이 그린 데이터는 어느 판정 fold 에도 넣을 수 없다
  (`config_photo_hbnu.VALID_FOLDS["gt_all"] = []`. v9 의 학습 껍데기도 그런 세트를 fold 실행에 섞으려 하면 멈춘다 — `config_v9.GEN_HOLDOUT_SEES_ALL_HBNU`).

2026-12-04 에 진짜 화소 없이 (`frame=False`) 레이어 24 장을 그려 진짜 사진과 견줬다 —
`experiments/generators/gen_photo/ornl_hbnu_gt/figures/fill_w256_cond_gtall/code/noframe_check_2026-12-04/summary.md` (시트 · 수치 · 스크립트. **사람 GT 는 전부 학습에서 본 것이라 성능이 아니다**).

- **판 전체가 그려지고 장비마다 그 장비의 사진처럼 나온다** (v2021_LPBF · 17-4PH · GammaPrint · Inc718 · ORNL 은 진짜와 비슷하다). HBNU 의 슬라이싱 단면도 그려진다.
- **밝기 입력은 따르지만 100 안팎으로 끌린다** — 어두운 HBNU 공정의 분말 38 → 50 – 54 (+10 – 16), Maraging 54 → 69, 17-4PH 159 → 144. guidance 와 무관하다.
- **HBNU 의 부품이 진짜의 두 배쯤 밝다** (PR-2-1363: 진짜 58 – 68 · 그린 것 107 – 140) — 절반은 guidance 2 탓이다: `draw_layers(..., guidance=1.0)` 이면 87 – 88 이고 결이 살아난다
  (밝은 공정 PR-2-570 은 146 → 149 로 맞는다. 어두운 공정은 여전히 밝다). guidance 는 라벨 맵에만 걸리고, 기본값 2 는 둘레에 진짜 화소가 있는 그리기에 맞춘 값이다.
- `v2022_BJ_H13` (학습 7 레이어) 은 부품이 뒤집힌다 (진짜는 분말보다 어둡고 그린 것은 밝다).
- 분말의 결은 진짜의 0.5 – 0.65 배 · 창을 이은 자리의 네모난 얼룩은 그대로다. 그리는 시간은 GPU 한 대로 장당 20초 (guidance 1 이면 11초).
- 재지 않은 것: 결함의 모양 (분할 모델이 그 클래스로 읽는가), 밝기 입력을 낮춰 주는 보정, guidance 1 에서의 결함의 선명도.

풀런 전에 확인한 것 (2026-12-03 — gen_photo/only_ornl_gt 안에서 한 일이다):

- 자체 점검 (`selftest` 의 5b): 표본에 장비 번호 · 밝기가 실린다, 사진 끝에 놓인 ORNL 창의 가장자리 띠가 "모름" 이다, 입력을 주면 결과가 달라지고 주지 않은 것은 "모름" 과 같다, 가장자리 없이 그리기가 사진을 다 덮는다.
- compose 스모크: `--quick --holdout gt_all --cond --run-name fill_smoke_cond` 가 GPU 두 대로 끝까지 돈다 (로그 `logs/gen_photo_hbnu/smoke_cond_2026-12-03.log`).
  그 ckpt 로 `draw_layers(frame=False, source=hbnu_mc2, bright=39/255)` 가 1036² 두 장을 그린다 (30 step 짜리 작은 모델이라 그림에는 뜻이 없다).

## 가져온 phase — `canvas` · `q0` · `synth` · `insert` · `check`

gen_photo/only_ornl_gt 의 compose 에 있던 phase 를 그대로 가져왔다 (코드도 같다). 이 폴더의 모델에 맞춰 손본 것은 없다.

| phase | 하는 일 | 이 폴더에서의 상태 |
|---|---|---|
| `canvas` | 공용 배경 캐시 — ORNL HDF5 → 원본 밝기 사진 + CAD 마스크 (CPU). 이미 있는 빌드는 건너뛴다 | 캐시는 만들어져 있다 (gen_photo/only_ornl_gt 와 함께 쓴다) |
| `q0` | 배경 점검 시트 (빌드마다 무작위 창 100개, CPU 10초) | 시트는 `experiments/generators/gen_photo/only_ornl_gt/figures/q0/` 에 있다. 여기서 돌리면 이 폴더의 `figures/q0/` 에 다시 만든다 |
| `synth` | 세트 — 라벨 맵 (CAD 파트 배치 + 규칙대로 얹은 RS · RH · SE · DB) 으로 레이어를 통째로 그린다 | **옛 방식이다** (진짜 사진의 가장자리 5% 를 받아 안쪽만 그리고, 장비 · 밝기 입력을 주지 않는다). 가장자리 없이 그리는 세트의 코드는 아직 없다 — 이 모델로는 돌려 본 적이 없다 |
| `insert` | 그려 넣기 세트 — 진짜 ORNL 사진 (B2 – B5) 에 SE · DB · RH 만 그려 넣는다 | 위와 같다 (장비 · 밝기 입력을 주지 않는다). v9 의 S1 이 쓰는 `ins_v1` 은 gen_photo/only_ornl_gt 의 `fill_w256` 이 만든 것이다 |
| `check` | 세트의 점검 K1–K6 | 세트가 있어야 돈다 — 지금은 없다 |

인자 · 세트의 구성 · 점검을 읽는 법은 [gen_photo/only_ornl_gt 의 README](../../only_ornl_gt/docker/README.md) 와 같다 (세트의 자리만 `cache/gen_photo_hbnu/sets/` 다).

## 산출물

| 경로 | 내용 |
|---|---|
| `checkpoints/gen_photo_hbnu/<run>/last.pt` | 이어 돌리기용 — 학습용 가중치 · EMA 사본 · optimizer · step (약 1.9 GB) |
| `checkpoints/gen_photo_hbnu/<run>/ema_step_NNNNNN.pt` | EMA 사본만. 25,000 step 마다와 끝에 남긴다 (약 0.5 GB) |
| `experiments/generators/gen_photo/ornl_hbnu_gt/figures/<run>/samples/step_NNNNNN.png` | 표본 시트 — 5,000 step 마다 |
| `experiments/generators/gen_photo/ornl_hbnu_gt/figures/<run>/run.json` | 설정, 읽은 사람 GT 의 목록, 객체 수, 장비 표 |
| `experiments/generators/gen_photo/ornl_hbnu_gt/figures/<run>/curve.csv` | 손실 곡선 (step, 손실, 창 종류별 오차, 속도, 메모리) |
| `cache/gen_photo_hbnu/sets/<세트>/` | 세트 (`synth` · `insert` 가 만든다 — 지금은 없다) |
| `cache/ornl_canvas_sz1036/<빌드>/` | 공용 배경 캐시 (gen_photo/only_ornl_gt 와 함께 쓴다) |

**표본 시트를 읽는 법.** 한 줄이 창 하나다: 진짜 visible/0 · 진짜 visible/1 · 라벨 맵과 그릴 자리 (노란 선) · 그린 visible/0 · 그린 visible/1.

| 줄의 머리 | 무엇을 그렸나 |
|---|---|
| `A GT redraw` | 사람 GT 의 결함을 제자리에서 다시 그렸다. 진짜와 닮았는지 본다 |
| `B GT window` | 사람 GT 창을 라벨 맵만 보고 창 전체 다시 그렸다 |
| `C ORNL insert` | 주석 없는 ORNL 창에 결함 하나를 넣었다 |
| `D ORNL window` | ORNL 창을 라벨 맵 (CAD 의 파트 배치 + 결함 하나) 대로 창 전체 그렸다 |
| `E nothing known` | 장비마다 창 하나를 아는 화소 없이 (장비 · 밝기 입력만으로) 그렸다 — 이 모델의 관문 |

그릴 자리 밖은 원본과 한 값도 다르지 않다. 손실 값은 그림의 질을 알려 주지 않으므로 시트를 본다.

## 가른 날 확인한 것 (2026-12-11)

로그는 `logs/photo_split_2026-12-11/` 에 있다. 스모크의 산출물은 지웠다.

| 확인 | 결과 |
|---|---|
| 두 폴더의 코드 비교 (폴더 · 설정 파일의 이름을 맞춰 놓고) | 다른 것은 이름 · 안내문 · 기본값 셋 (`RUN_NAME` · `DEFAULT_HOLDOUT` · `COND`) · 산출물 폴더 · 덮어쓰기 확인뿐이다 |
| 기본 인자와 풀런의 기록 | 인자 없는 `train` 의 인자 27 개가 `fill_w256_cond_gtall/run.json` 에 적힌 값과 전부 같다 |
| **옮긴 가중치로 다시 그리기** (`redraw_check_hbnu.log`) | `checkpoints/gen_photo_hbnu/fill_w256_cond_gtall/last.pt` 를 이 폴더의 코드로 읽어, 12-04 의 점검이 그린 첫 8 장 (가장자리 없이, seed 2000 – 2007, HBNU 장비 둘) 을 다시 그렸다 — 저장해 둔 것 (`generated_seed2000.npz`) 과 **다른 화소 0 개** |
| 덮어쓰기 확인 (학습을 돌리지 않고 — 자료를 읽는 자리에서 멈추게 해 놓고 인자만 바꿔 불렀다) | 인자 없음 → FATAL 로 멈춘다. `--resume` · 다른 `--run-name` · `--quick` → 통과 |
| compose `selftest` (CPU) | 1 – 6 번 OK (holdout, 학습 창, 모델, 확산 과정, 그리기, 장비 · 밝기 입력, 세트의 라벨 맵) |
| compose `train --quick` (GPU 3, 인자는 그것뿐) | holdout `gt_all` (기존 GT · HBNU 를 함께 읽는다) · 장비 · 밝기 입력 · 가장자리 0 으로 30 step → `checkpoints/gen_photo_hbnu/fill_w256_cond_gtall_quick/` 과 이 폴더의 `figures/` 에 쓴다 |
| compose `sample` — 스모크 모델 / 옮긴 풀런 모델 (기본 경로) | 둘 다 시트를 그린다 (풀런 모델: step 100000 · 사람 GT 324 레이어 · 28 줄) |
| compose `train --quick --no-cond --holdout both` | 기존 GT 만 읽고 장비 · 밝기 입력 없이 돈다 (HBNU 데이터셋 확인을 건너뛰는 갈래) |
| gen_photo/only_ornl_gt 쪽 compose — `selftest` · `train --quick` · `fill_w256` 의 `sample` | 전처럼 돈다 (`checkpoints/genaug/` 와 gen_photo/only_ornl_gt 의 `figures/` 에 쓴다) |

`--quick` 의 수치 · 그림에는 뜻이 없다 (배선 확인이다).

## 주의

- **GPU 를 나눠 쓴다.** 학습은 GPU 당 24 GB 를 쓴다. GPU 2 · 3 에서 다른 학습 (분할 모델, gen_photo/only_ornl_gt, 결함 맵 모델) 이나 스모크가 돌고 있으면 겹친다. `nvidia-smi` 로 먼저 본다.
- **기본 모델은 사람 GT 를 전부 본다.** `gt_all` 로 학습한 모델이 그린 데이터는 어느 판정 fold 에도 넣을 수 없다. fold 로 채점할 실험에 쓰려면 `--holdout hbnu_f0` 으로 따로 학습한다 (v9 의 fold 0).
- **DSCNN 예측을 읽지 않는다.** 배경 캐시는 사진과 `slices/part_ids` 만 읽어 만든다.
- **장비 번호는 ckpt 마다의 표를 따른다.** 가장자리 없이 그릴 때 주는 장비 번호는 그 ckpt 의 `config["sources"]` 의 순번이다 — 다른 run 의 순번을 쓰면 다른 장비의 사진이 나온다.
- `figures/` 안의 기록 (12-04 의 점검 스크립트 · summary.md) 에 적힌 `DefSeg_AM.gen_photo…` · `checkpoints/genaug/fill_w256_cond_gtall` · `figures/genaug/…` 는 옮기기 전의 이름이다.
