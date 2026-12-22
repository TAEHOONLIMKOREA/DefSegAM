# 결함 맵 생성 모델 — DSCNN 예측을 먼저, 사람 GT 를 추가로 (실행법)

`experiments/generators/gen_label/dscnn_pretrain_gt_finetune/docker` — 부품 배치를 받아 결함 여덟 종류의 맵을 만드는 모델을 **두 단계로** 학습한다. 설계와 근거는 [`../PLAN_PRETRAIN_FINETUNE.md`](../PLAN_PRETRAIN_FINETUNE.md).

- **1 단계 (`pretrain`)** — ORNL 빌드 B2 – B5 의 **DSCNN 예측 (pseudo label) 을 모든 층** (13,982 층) 학습한다. 사람이 칠한 것이 아니라 ORNL 의 모델이 낸 예측이다. 사람 GT 는 학습하지 않는다.
- **2 단계 (`finetune`)** — 1 단계의 가중치에서 이어받아 **사람 GT** (기존 GT 99 + HBNU 155 = 254 장) 를 학습한다. DSCNN 예측은 학습하지 않는다.
- **견줄 실행 (`scratch`)** — 2 단계와 같은 자료 · 설정으로, 1 단계의 가중치 없이 처음부터.
- 세 실행 모두 **라벨 맵만** 학습한다 (사진 · 생성 데이터는 읽지 않는다).
- `gen_label/all_8_defects` 를 복사해 고친 것이다 (임포트하지 않는다). 폴더 · 산출물 · compose 의 프로젝트 이름 · 환경변수가 따로다.

용어: step = 맵 한 묶음을 보고 가중치를 한 번 고치는 것 · EMA 사본 = 학습 중 가중치의 이동 평균 (맵은 이 사본으로 그린다) · guidance = 그릴 때 스위치를 얼마나 세게 따르게 할지의 값.

## 처음 한 번

```bash
cd DefSeg_AM/experiments/generators/gen_label/dscnn_pretrain_gt_finetune/docker
echo "UID_GID=$(id -u):$(id -g)" > .env      # 이미 있다 (2026-12-13)
```

## phase (`GEN_LABEL_PRETRAIN_PHASE`, 기본값 없음 — 안 주면 사용법만 나온다)

| phase | 하는 일 | 무엇을 학습하나 | 자원 · 시간 |
|---|---|---|---|
| `pool` | 풀 둘을 만든다 — 사람 GT 의 라벨 맵 · ORNL 다섯 빌드의 DSCNN 예측 전 층 (`cache/gen_label_dscnn_pretrain_gt_finetune/pool/`) | — | CPU, 14초 + 6분. 있으면 건너뛴다. **2026-12-13 에 만들어 두었다** |
| `pretrain` | 1 단계 학습 → `pretrain_dscnn_all_s512` | **DSCNN 예측 (pseudo label)** 13,982 층 | GPU 2대, 30,000 step, 약 1시간 50분 |
| `finetune` | 2 단계 학습 → `finetune_gt_s512` (1 단계의 `last.pt` 에서 — 끝난 것이어야 한다) | **사람 GT** 254 장 | GPU 2대, 30,000 step, 약 1시간 45분 |
| `all` | `pretrain` → `finetune` 을 이어서. 끝난 단계는 건너뛰고 끊긴 단계는 이어 돈다 | 위의 둘 | 약 3시간 반 |
| `scratch` | 견줄 실행 → `scratch_gt_s512` (무작위 초기값에서) | **사람 GT** 254 장 | GPU 2대, 30,000 step, 약 1시간 45분 |
| `sample` | 학습된 모델로 표본 시트를 다시 그린다 (기본: 2 단계의 모델) | — | GPU 1대, 1분 |
| `check` | 뺀 레이어 점검 — 뺀 사람 GT 65 장의 배치로 맵을 만들어 Spatter 의 모양 · 결함의 양을 진짜와 견준다 (기본: 2 단계의 모델) | — | GPU 1대, 2분 |

시간은 `all_8_defects` 의 풀런 (같은 모델 · 같은 step — 101분) 과 실제 크기 200 step 시험 (GPU 한 대 6.0 step/s) 에서 어림한 값이다.

```bash
# ── 풀런 (사용자가 띄운다 — `all` 은 2026-12-13 밤에 돌았다 · `scratch` 는 아직) ──────────────────────────────
# 두 단계를 이어서. 1 단계는 DSCNN 예측 (pseudo label) 을, 2 단계는 사람 GT 를 학습한다 (생성 데이터는 쓰지 않는다)
GEN_LABEL_PRETRAIN_PHASE=all docker compose up -d --build
docker compose logs -f
docker compose down
# 끊기면 같은 명령을 다시 준다 — 끝난 단계는 건너뛰고 끊긴 단계는 이어 돈다

# 견줄 실행 (사람 GT 만, 처음부터) — 위가 끝난 뒤에 (둘 다 GPU 2 · 3 을 쓴다)
GEN_LABEL_PRETRAIN_PHASE=scratch docker compose up -d --build

# ── 학습 뒤 ───────────────────────────────────────────────────────────────
# 뺀 레이어 점검 — 세 모델에 각각 (결과: figures/<run>/held_check/step_030000/held_check.md)
GEN_LABEL_PRETRAIN_PHASE=check NVIDIA_VISIBLE_DEVICES=3 docker compose up --build
GEN_LABEL_PRETRAIN_PHASE=check NVIDIA_VISIBLE_DEVICES=3 GEN_LABEL_PRETRAIN_EXTRA="--run-name scratch_gt_s512" docker compose up --build
GEN_LABEL_PRETRAIN_PHASE=check NVIDIA_VISIBLE_DEVICES=3 GEN_LABEL_PRETRAIN_EXTRA="--run-name pretrain_dscnn_all_s512" docker compose up --build
# 2 단계의 중간 지점 (1 단계에서 배운 것을 언제 잊는가)
GEN_LABEL_PRETRAIN_PHASE=check NVIDIA_VISIBLE_DEVICES=3 \
  GEN_LABEL_PRETRAIN_EXTRA="--ckpt /workspace/DefSeg_AM/checkpoints/gen_label_dscnn_pretrain_gt_finetune/finetune_gt_s512/ema_step_005000.pt" docker compose up --build

# 표본 시트를 다른 guidance 로, 1 단계의 모델로, 결함 생성 규칙을 켜고
GEN_LABEL_PRETRAIN_PHASE=sample NVIDIA_VISIBLE_DEVICES=3 GEN_LABEL_PRETRAIN_EXTRA="--guidance 4" docker compose up --build
GEN_LABEL_PRETRAIN_PHASE=sample NVIDIA_VISIBLE_DEVICES=3 GEN_LABEL_PRETRAIN_EXTRA="--run-name pretrain_dscnn_all_s512" docker compose up --build
GEN_LABEL_PRETRAIN_PHASE=sample NVIDIA_VISIBLE_DEVICES=3 GEN_LABEL_PRETRAIN_EXTRA="--rules --guidance 4" docker compose up --build

# ── 단계를 따로 · 설정을 바꿔서 (run 이름을 달리 준다) ─────────────────────
GEN_LABEL_PRETRAIN_PHASE=pretrain docker compose up -d --build
GEN_LABEL_PRETRAIN_PHASE=finetune docker compose up -d --build
GEN_LABEL_PRETRAIN_PHASE=finetune GEN_LABEL_PRETRAIN_EXTRA=--resume docker compose up -d --build        # 끊긴 실행을 이어 돌린다
# 2 단계를 짧게 · 약하게 (1 단계에서 배운 것을 덜 덮게)
GEN_LABEL_PRETRAIN_PHASE=finetune GEN_LABEL_PRETRAIN_EXTRA="--steps 10000 --lr 2e-5 --run-name finetune_gt_s512_10k_lr2e-5" docker compose up -d --build
# 1 단계의 중간 지점에서 이어받는다
GEN_LABEL_PRETRAIN_PHASE=finetune GEN_LABEL_PRETRAIN_EXTRA="--init /workspace/DefSeg_AM/checkpoints/gen_label_dscnn_pretrain_gt_finetune/pretrain_dscnn_all_s512/ema_step_010000.pt --run-name finetune_gt_from10k_s512" docker compose up -d --build
# 1 단계에서 DSCNN 의 Spatter 를 받지 않는다 (Spatter 만의 효과를 가를 때) — 그 모델에서 2 단계를 이으려면 --init 으로 그 last.pt 를 준다
GEN_LABEL_PRETRAIN_PHASE=pretrain GEN_LABEL_PRETRAIN_EXTRA="--dscnn-classes RS RH SE OM DB --run-name pretrain_dscnn_nosp_s512" docker compose up -d --build
# B1 까지 학습한다
GEN_LABEL_PRETRAIN_PHASE=pretrain GEN_LABEL_PRETRAIN_EXTRA="--builds B1 B2 B3 B4 B5 --run-name pretrain_dscnn_b1to5_s512" docker compose up -d --build

# ── 스모크 (작은 모델 · 128² · 30 step 씩, 2분). 프로젝트 이름을 달리 줘서 풀런의 컨테이너 · 로그를 건드리지 않는다 ──
GEN_LABEL_PRETRAIN_PHASE=all NPROC=1 NVIDIA_VISIBLE_DEVICES=3 GEN_LABEL_PRETRAIN_EXTRA=--quick \
  docker compose -p defseg-label-pretrain-smoke up --build --exit-code-from defseg-am-label-pretrain
docker compose -p defseg-label-pretrain-smoke down      # 스모크를 이어서 또 돌릴 때는 먼저 내린다 (안 내리면 로그가 두 번씩 찍힌다)
```

학습 인자 (`GEN_LABEL_PRETRAIN_EXTRA` — compose 가 `--stage` 는 붙여 준다):

| 인자 | 뜻 | 기본 |
|---|---|---|
| `--run-name` | 실행의 이름 | `pretrain_dscnn_all_s512` · `finetune_gt_s512` · (`--init none` 이면) `scratch_gt_s512` |
| `--init none\|auto\|<경로>` | 출발 가중치. `auto` = 1 단계의 기본 실행의 `last.pt` (끝난 것만). 경로 = `last.pt` 나 `ema_step_*.pt` | 1 단계 `none` · 2 단계 `auto` |
| `--steps` · `--lr` · `--warmup` | | 30,000 · 1e-4 · 500 (두 단계 같다) |
| `--builds` | (1 단계) 학습할 빌드 | `B2 B3 B4 B5` |
| `--dscnn-classes` | (1 단계) DSCNN 예측에서 받을 결함 — 나머지는 "결함 없음" | `RS RH SE SP OM DB` |
| `--holdout f0\|none` | (2 단계) 보지 않을 사람 GT. `none` = 65 장까지 학습 (배포용 — 점검 `check` 는 그런 모델을 받지 않는다) | `f0` |
| `--resume` | 같은 이름의 `last.pt` 에서 이어 돌린다 | |
| `--auto` | 없으면 처음부터 · 끊겼으면 이어서 · 끝났으면 건너뛴다 (`all` 이 쓴다) | |
| `--quick` | 스모크 (작은 모델 · 128² · 30 step, run 이름에 `_quick`) | |

- **같은 이름의 실행 (`last.pt`) 이 이미 있으면 학습은 덮어쓰지 않고 멈춘다.** 이어 돌리려면 `--resume`, 새로 학습하려면 `--run-name` 을 달리 준다 (`--quick` 은 덮어쓴다).
- 2 단계는 **optimizer 와 step 을 새로 시작한다** (가중치와 EMA 사본만 이어받는다). 학습 전에 시트를 한 장 그린다 (`step_000000.png` — 1 단계의 모델이 사람 GT 의 배치에서 그린 것).
- `all` 의 `GEN_LABEL_PRETRAIN_EXTRA` 는 두 단계에 다 붙는다 (`--quick` 용이다 — 단계마다 다른 설정은 phase 를 따로 준다).

GPU: 기본은 2 · 3 이다 (0 · 1 에는 서빙 컨테이너가 있다). **1 단계는 한 대에 19.1 GB 를 쓴다** (DSCNN 예측의 풀 3.7 GB 를 GPU 마다 올린다. 2 단계는 15.9 GB) —
GPU 2 에는 다른 서비스가 5.5 GB 를 쓰고 있어 합쳐서 25 GB 쯤이다 (32 GB 가운데). 다른 생성 모델의 학습 (`gen_label/all_8_defects` · `gen_photo/*` — 같은 GPU) 과 함께 띄우지 않는다.

## 산출물

```
cache/gen_label_dscnn_pretrain_gt_finetune/pool/
    gt_pool_v1_s512.{npz,json}            사람 GT 의 풀 (319 장 — 넓이 비율 그림)
    dscnn_pool_v1_s512.npy                DSCNN 예측의 풀 (17,555 층 · 다섯 빌드 — 칸마다 한 바이트, 4.6 GB)
    dscnn_pool_v1_s512_layers.npz · .json 층마다의 기록 · 빌드별 집계
checkpoints/gen_label_dscnn_pretrain_gt_finetune/<run>/
    last.pt                               이어 돌리기용 (학습용 가중치 · EMA 사본 · optimizer · step). 2 단계의 출발 가중치도 1 단계의 이 파일이다
    ema_step_NNNNNN.pt                    EMA 사본만 — 2,500 step 마다 (지우지 않는다)
experiments/generators/gen_label/dscnn_pretrain_gt_finetune/figures/<run>/
    run.json · curve.csv · samples.csv    설정 (출발 가중치의 기록 `init` 포함) · 손실 곡선 · 시트마다의 암기 수치
    samples/step_NNNNNN.png               학습 중의 표본 시트 (EMA 사본 · guidance 2)
    samples/sheet_*.png                   `sample` phase 가 다시 그린 시트
    held_check/step_NNNNNN/               `check` phase — held_check.md (표) · held_check.json · maps_held65.npz · spatter.png
logs/gen_label_dscnn_pretrain_gt_finetune/  풀 만들기 · 스모크 · 속도 시험의 로그 (풀런의 로그는 `docker compose logs` — 내리기 전에 여기로 떠 둔다)
```

## 표본 시트를 읽는 법

시트의 한 줄 = 부품 배치 하나. **앞의 아홉 줄은 `all_8_defects` 의 시트 (`…/all_8_defects/figures/map_c8_s512/samples/step_NNNNNN.png`) 와 같은 배치 · 같은 처음 잡음이다** — 줄끼리 견줄 수 있다 (2 단계와 견줄 실행은 스위치까지 같다).

| 줄 | 칸 |
|---|---|
| 1 – 6: 학습에서 뺀 사람 GT 의 배치 (기존 GT 3 · HBNU 3) | 부품 배치 · **진짜 맵** · 만든 맵 둘 (스위치 = 그 레이어의 것) |
| 7 – 9: ORNL 의 CAD 배치 (B1 · B3 · B5) | 부품 배치 · 만든 맵 셋 (스위치 = 그 단계의 학습 자료의 빈도대로 뽑은 것) |
| 10 – 13 (1 단계의 시트만): DSCNN 예측의 층 (B2 – B5 에서 하나씩 — **학습에 쓴 층**) | 부품 배치 (CAD) · **DSCNN 의 맵** · 만든 맵 둘 |

- **1 단계의 모델은 사람 GT 를 본 적이 없다** — 1 – 6 줄에서 IS · PS 를 켜도 그리지 못하는 것이 정상이다 (DSCNN 예측에 그 결함이 없다). 1 단계에서 볼 것은 10 – 13 줄 (DSCNN 의 Spatter · RS 를 닮게 그리는가) 과 1 – 6 줄의 Spatter 가 어떤 모양인가다.
- 만든 맵 아래의 `nearest train map: IoU` = 가장 닮은 학습 맵과의 결함 겹침 (암기의 지표 — 0.8 을 넘으면 베낀 것으로 센다). **그 단계의 학습 맵과 견준다** (1 단계: DSCNN 의 층, 2 단계: 사람 GT).
  1 단계는 부품 배치가 넷뿐이고 Spatter 가 판을 넓게 덮어, 10 – 13 줄에서 이 값이 높게 나오기 쉽다 (같은 빌드의 이웃 층과 닮는다).
- 색: 분말 = 어두운 회색 · 부품 = 밝은 회색 · 라벨 없음 = 보라 · 결함은 시트 머리의 범례.

## 뺀 레이어 점검 (`check`) 을 읽는 법

`held_check.md` 의 표 넷 — Spatter 의 모양 · 결함마다의 양 · 끈 결함이 나오는 비율 · 암기. `all_8_defects` 의 12-13 점검이 저장해 둔 `map_c8_s512` 의 맵이 **기준 열** 로 함께 나온다
(같은 65 장 · 같은 순서 · 같은 처음 잡음으로 만든 것이라 달라진 것은 모델뿐이다 — 그 파일이 없으면 기준 열 없이 나온다).

학습 전에 잰 값 (기준 열과 진짜 맵 — Spatter 스위치가 켜진 35 장, 레이어마다의 중앙값):

| | 진짜 맵 | `map_c8_s512` · guidance 2 | `map_c8_s512` · guidance 4 |
|---|---:|---:|---:|
| 판에서의 몫 (%) | 0.181 | 0.363 | 0.471 |
| 조각 수 | 38 | 67 | 103 |
| 큰 조각 (100 칸 이상) 에 든 몫 | 0.00 | 0.34 | 0.26 |
| 부품 위에 있는 몫 | 0.010 | 0.071 | 0.065 |
| 부품에서 4 칸 안에 있는 몫 | 0.65 | 0.51 | 0.39 |
| 채움 | 0.55 | 0.58 | 0.58 |

진짜 맵의 값에 가까워지면 나아진 것이다. `spatter.png` 는 Spatter 만 그린 그림 (진짜 · 기준 · 이 모델) — **"이상한 모양" 인가는 이 그림과 시트에서 눈으로 본다.**

## 확인한 것 (2026-12-13)

| | 결과 |
|---|---|
| DSCNN 예측의 풀 | 17,555 층 (B1 3,573 · B2 3,555 · B3 3,293 · B4 3,569 · B5 3,565 — 라벨이 절반에 못 미친 27 층을 뺐다), CPU 6분. B5 의 659 · 660 층이 `all_8_defects` 의 풀의 같은 층과 칸 하나 다르지 않다 |
| 사람 GT 의 풀 | 319 장 · 학습 254 (기존 GT 99 · HBNU 155) · 뺀 것 65. 뺀 65 장 (순서 · 칸별 클래스 · 부품 자리) 이 `all_8_defects` 의 것과 같다 |
| 시트의 줄 | 앞의 아홉 줄 (부품 배치 · 스위치 · 진짜 맵) 이 `all_8_defects` 의 시트의 것과 같다 (두 단계 모두) |
| compose 스모크 (GPU 3) | 사용법 · `all --quick` (1 단계 → 2 단계가 이어진다 — 출발 가중치 = 1 단계의 `last.pt`) · 같은 명령을 다시 → 두 단계 다 건너뜀 · `scratch --quick` · `sample` (2 단계의 모델 · 1 단계의 모델 + `--rules`) · `check` (스모크 모델은 받지 않고 멈춘다) · 1 단계 없이 `finetune` → 멈춤 |
| compose 스모크 (GPU 2 · 3) | `pretrain --quick` · `finetune --quick` (GPU 두 대) |
| 이어 돌리기 · 덮어쓰기 확인 (호스트) | 15 step 에서 끊은 실행을 `--auto` 가 30 까지 잇는다 · 같은 이름의 `last.pt` 가 있으면 멈춘다 (학습을 돌리지 않고 확인) · 끝나지 않은 1 단계는 `--init auto` 가 받지 않는다 · EMA 사본만 든 파일에서도 이어받는다 |
| 실제 크기 200 step (GPU 한 대) | 1 단계 5.97 step/s · 19.1 GB · 시트 58초, 2 단계 6.00 step/s · 15.9 GB · 시트 18초 |
| `check` (실제 크기 200 step 모델로) | 끝까지 돈다 (2분). 기준 열의 양이 12-04 의 점검과 맞는다 (guidance 2: RS 0.98 · SP 0.60, guidance 4: SP 1.01 · DB 1.06) |

로그: `logs/gen_label_dscnn_pretrain_gt_finetune/{pool_*, smoke_*, speedtest_realsize}_2026-12-13.log`. 스모크 · 시험의 산출물 (`*_quick` · `speedtest_*`) 은 지웠다.

**풀런은 돌지 않았다.**
