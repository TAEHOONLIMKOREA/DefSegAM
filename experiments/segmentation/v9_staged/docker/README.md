# v9 실행 — 세 단계를 이어 학습한다 (생성 세트 → 기존 사람 GT → HBNU 사람 GT)

계획은 [PLAN_v9.md](../PLAN_v9.md) 다. 이 문서는 실행법과 지금 있는 것만 적는다.

**되는 것 둘:**
- **전부 학습** (2026-11-27) — 검증 몫을 떼지 않고 사람 GT 를 전부 써서 배포할 모델 하나를 만든다 (`train`). 2026-11-28 에 돌았다 (아래 "풀런").
- **교차검증 — 기준선 실험** (2026-11-29) — 구성 셋 (J · S · GS) 을 fold 마다 학습해 본 적 없는 레이어에서 견준다 (`cv`). 아래 "교차검증". 스모크까지 확인했고 풀런은 아직 돌지 않았다.

용어:
- **단계 (S1 · S2 · S3)** — 학습을 세 번 이어서 한다. 앞 단계가 끝난 모델이 다음 단계의 출발점이다.
- **step** — 가중치를 한 번 고치는 것. 단계마다 10,000 step (GPU 4대로 약 2시간).
- **EMA** — 학습 중 가중치의 이동 평균. 저장하는 모델 (`last.pt`) 은 이 평균이다.
- **그려 넣기 세트** — 진짜 ORNL 사진에 결함 (SE · DB · RH) 만 생성 모델로 그려 넣은 사진들. `gen_photo/only_ornl_gt` 가 만든다.
- **DSCNN 라벨** — ORNL 이 사진과 함께 배포한 DSCNN 의 예측. S1 에서 그려 넣지 않은 화소의 라벨로 쓴다.

## 세 단계

| 단계 | 학습 데이터 | 라벨 | 레이어 | 출발 가중치 |
|---|---|---|---:|---|
| S1 | 그려 넣기 세트 `ins_v1` (ORNL B2 – B5 의 사진) | 넣은 결함은 정확한 라벨, 나머지는 DSCNN 라벨 | 2,523 | decoder 무작위 초기값 |
| S2 | 기존 사람 GT (`Data/ORNL/DSCNN_Dataset_pbf-2026.11`) | 사람 | 125 | S1 의 `last.pt` |
| S3 | HBNU 사람 GT (`Data/HBNU/HBNU_Dataset_pbf-2026.11`) | 사람 | 199 | S2 의 `last.pt` |

- **S1 은 생성 데이터와 DSCNN 예측을 학습한다.** S2 · S3 은 사람 GT 만 학습한다.
- 단계마다 달라지는 것은 데이터와 출발 가중치뿐이다. 모델 · 해상도 (1036²) · 증강 · 손실 · 학습률 · 길이는 v6 와 같다.
  학습률 일정 · optimizer · EMA 는 단계마다 새로 시작하고, 클래스 가중치와 추출 비중은 그 단계의 데이터로 다시 구한다.
- S1 은 Copy-Paste 를 끈다 (그려 넣기가 대신한다). S2 · S3 은 v6 와 같이 켠다.
- 학습 코드는 v7 의 것을 그대로 부른다. v9 의 껍데기 ([training/train.py](../training/train.py)) 는 데이터셋의 자리와 출발 가중치만 정한다.

## 순서

```bash
# 0) 그려 넣기 세트 — gen_photo/only_ornl_gt 의 compose. 학습이 아니다 (이미 학습된 생성 모델로 그린다)
cd DefSeg_AM/experiments/generators/gen_photo/only_ornl_gt/docker
GENAUG_PHASE=insert docker compose up -d --build        # GPU 2 · 3 으로 약 2시간 40분 → cache/genaug/sets/ins_v1/
docker compose logs -f
#   GPU 4대로 하려면 앞에 NVIDIA_VISIBLE_DEVICES=0,1,2,3 (약 1시간 20분 — GPU 0 · 1 · 2 의 서빙 컨테이너와 함께 쓴다)
#   끊기면 같은 명령을 다시 준다. 다 만든 장은 건너뛴다

# 1) 세 단계 학습 (GPU 4대, 약 6시간)
cd DefSeg_AM/experiments/segmentation/v9_staged/docker
echo "UID_GID=$(id -u):$(id -g)" > .env                 # 최초 1회
DEFSEG_V9_PHASE=train docker compose up -d --build
docker compose logs -f
```

`train` 이 알아서 하는 일:
1. S1 의 데이터셋이 없으면 만든다 (CPU, 몇 분 — 세트의 라벨에서 빈 화소를 DSCNN 라벨로 채운다 → `cache/v9_s1/ins_v1__dscnn/`).
2. 세트의 점검을 한 번 돈다 (GPU 1대, 1 – 2분 → `experiments/segmentation/v9_staged/figures/checks/ins_v1/insert_check.md`). 경고만 하고 멈추지 않는다.
3. S1 → S2 → S3 을 차례로 학습한다. **끝난 단계는 건너뛴다** — 끊겼으면 같은 명령을 다시 준다 (단계의 중간부터 잇지는 못한다. 그 단계를 처음부터 다시 돈다).

배포할 모델: `checkpoints/vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S3/full/last.pt`

```bash
# 2) (선택) 다 학습한 모델이 학습에 쓴 레이어를 얼마나 맞히는가 — GPU 1대, 몇 분
DEFSEG_V9_PHASE=fit NVIDIA_VISIBLE_DEVICES=3 docker compose up --build
```

`fit` 의 점수는 **성능이 아니다.** 모델이 이미 본 레이어에서 잰 값이라 높게 나온다 — 학습이 멀쩡히 됐는지, S3 뒤에 기존 GT 를 얼마나 잊었는지를 가늠하는 데 쓴다.

## 교차검증 — 기준선 실험 (PLAN_v9 §6 · §7)

전부 학습한 모델에는 점수가 없다. 이 실험이 "생성 단계가 도움이 되는가", "단계를 나누는 것이 섞는 것보다 나은가" 를 본 적 없는 레이어에서 잰다.

| 구성 | 학습 | 견주는 것 |
|---|---|---|
| **J** | 기존 GT + HBNU 를 섞어 한 번에 10,000 step | 기준선 |
| **S** | S2 (기존 GT) → S3 (HBNU) | J 와 견준다 — 순서를 나누는 효과 |
| **GS** | S1 (생성 세트) → S2 → S3 — 요청하신 구성 | S 와 견준다 — 생성 단계의 효과 |

fold k 는 두 사람 GT 의 검증 몫을 함께 뗀다: S2 는 기존 GT 의 fold k 를, S3 은 HBNU 의 fold k 를, J 는 둘 다를 빼고 학습한다 (`splits/cv5_v1/` 의 목록 — 기존 GT 22 · 27 · 26 · 25 · 25 레이어, HBNU 43 · 42 · 39 · 38 · 37 레이어).
단계가 끝날 때마다 그 모델을 fold k 의 **두 검증 몫** 에서 채점한다 (원본 해상도 + 1036²). 세 구성 모두 사람 GT 를 학습한다 — 생성 데이터를 학습하는 것은 GS 의 S1 뿐이고, 그것은 전부 학습 때 만든 모델을 그대로 쓴다 (S1 은 사람 GT 를 쓰지 않아 fold 와 무관하다).

```bash
cd DefSeg_AM/experiments/segmentation/v9_staged/docker

# fold 0 에서 세 구성 (GPU 4대, 약 8시간): J 2시간 + S 2시간 + GS 4시간
DEFSEG_V9_PHASE=cv docker compose up -d --build
docker compose logs -f
#   → experiments/segmentation/v9_staged/figures/compare/sz1036/cv_compare.md   (fold 가 끝날 때마다 다시 쓴다)

# 나머지 fold — fold 마다 약 10시간 (J 2 + S 4 + GS 4)
DEFSEG_V9_PHASE=cv DEFSEG_V9_FOLDS="1 2 3 4" docker compose up -d --build

# 구성을 골라서 / 채점 · 표만 다시
DEFSEG_V9_PHASE=cv DEFSEG_V9_CONFIGS="J S" docker compose up -d --build
DEFSEG_V9_PHASE=cv_eval NVIDIA_VISIBLE_DEVICES=3 docker compose up --build       # 있는 모델의 채점 + 표 (GPU 1대)
DEFSEG_V9_PHASE=compare NVIDIA_VISIBLE_DEVICES=none docker compose up --build    # 표만 (GPU 불필요)
```

- **fold 0 이 2시간 짧은 까닭**: 구성 S 의 S2 (기존 GT 103 레이어 · 무작위 초기값 · seed 42) 는 v6 의 `inlayer` 실행과 같은 학습이라 다시 돌지 않고 그 모델에 링크를 건다 (`checkpoints/…v9-S-s42-S2/cv/f0/last.pt` → v6 의 `cv/inlayer/last.pt`. 그 모델이 뗀 22 레이어가 fold 0 의 목록과 같은지 확인한다). 끄려면 `DEFSEG_V9_REUSE_V6=0`.
- 끝난 단계와 채점은 건너뛴다. 끊기면 같은 명령을 다시 준다 (도는 중이던 단계는 처음부터 다시 돈다).
- 구성 안에서 앞 단계의 `last.pt` (EMA) 가 다음 단계의 출발 가중치다. J 와 S 의 S2 는 무작위 초기값에서 시작한다.
- J 의 추출: v6 의 두 도메인 규칙 그대로 — 도메인 안에서는 v6 의 식, HBNU 쪽의 몫은 표본 수 비율 (fold 0 에서 156 / 259 = 0.60, 최대 0.7).
- 학습 중에도 그 단계의 검증 몫으로 검증 점수를 낸다 (v7 의 학습이 하는 대로 — `best.pt` 도 남는다). **견주는 것은 `last.pt` 다** (검증 점수로 저장 시점을 고르지 않는다).

**비교 표 (`cv_compare.md`) 읽는 법.** 주 지표는 HBNU 의 결함 mIoU (원본 해상도). "합친 값" 은 fold 들의 혼동 행렬을 더해서 낸 값이다 — 다섯 fold 를 다 돌면 199 레이어가 저마다 자기를 보지 않은 모델로 한 번씩 채점된 것이다.
판정은 합친 값의 차가 0.02 이상이고 다섯 fold 가운데 넷 이상에서 같은 쪽일 때 효과로 본다. **fold 0 만 돈 단계에서는 0.02 만으로 잠정 판정** 하고 표에 그렇게 적는다.
6 클래스 = RH · DB 를 뺀 평균 (HBNU 에 이 둘은 4 · 11 레이어뿐이다 — fold 0 의 검증에는 RH 1 장 · DB 2 장). 표의 아래쪽에 앞 단계의 모델 (S1 · S2) 과 "S3 을 거치며 기존 GT 를 얼마나 잊는가" 가 있다.

미리 채점해 둔 것 (2026-11-29, fold 0 — 학습 없이 있는 모델로): S 의 S2 (= v6 `inlayer`) 는 기존 GT 0.467 (v6 의 값 그대로) · HBNU 0.101, GS 의 S1 은 기존 GT 0.039 · HBNU 0.051 (결함 mIoU, 원본 해상도).

### fold 0 의 결과 (2026-11-30 16:32 – 12-01 00:47, 8시간 15분)

결함 mIoU, 원본 해상도, `last.pt`. 검증 몫은 어느 구성도 학습에서 보지 않았다 (HBNU 는 공정째로 뗐다).

| 구성 | HBNU 검증 43 레이어 | 6 클래스 (RH · DB 제외) | 기존 GT 검증 22 레이어 | HBNU 의 화소 정확도 |
|---|---:|---:|---:|---:|
| **J** — 섞어 한 번에 | **0.218** | 0.289 | **0.471** | 0.945 |
| S — 기존 GT → HBNU | 0.179 | 0.226 | 0.092 | 0.943 |
| GS — 생성 → 기존 GT → HBNU | 0.181 | 0.234 | 0.139 | 0.943 |

HBNU 의 클래스별 IoU: J — IS 0.50 · PS 0.44 · RS 0.16 · SE 0.38 · SP 0.23 · OM 0.03, S — 0.40 · 0.20 · 0.16 · 0.33 · 0.23 · 0.04, GS — 0.43 · 0.29 · 0.16 · 0.32 · 0.17 · 0.04. Powder 0.96 · Printed 0.83 – 0.84 는 셋이 같다.

읽는 법 (**잠정** — fold 하나 · seed 하나):

- **생성 단계의 효과는 없다.** GS − S = +0.002 (6 클래스 +0.008) — 문턱 0.02 안이다. GS 쪽에서 SP 가 0.226 → 0.171 로 내렸다 (부작용 기준에 걸린다). GS 의 S2 는 기존 GT 0.461 — S1 없이 배운 v6 의 0.467 과 같다.
- **섞어 학습 (J) 이 나눠 학습보다 높다.** S − J = −0.039 (6 클래스 −0.062). 차는 IS (−0.09) · PS (−0.24) · SE (−0.05) 에서 난다 — 기존 GT 에 많은 클래스들이다.
- **J 는 기존 GT 를 지킨다** — 0.471 (v6 의 0.467 과 같다). S · GS 는 S3 을 거치며 0.467 → 0.092, 0.461 → 0.139 로 내렸다 (전부 학습한 모델에서 본 것과 같다).
- **본 적 없는 공정에서 HBNU 의 점수는 어느 구성이든 낮다** (0.18 – 0.22). 전부 학습한 모델이 학습한 레이어에서 낸 0.824 는 성능이 아니었다 — 같은 구성 (GS) 의 본 적 없는 레이어 점수가 0.181 이다.
  HBNU 를 보지 않은 모델은 같은 43 레이어에서 0.10 이므로, HBNU 156 레이어를 배워 0.08 – 0.12 올랐다.
- S3 학습 중의 HBNU 검증 점수 (1036²) 는 1,000 step 에 0.18 에 닿은 뒤 10,000 step 까지 그대로다 (가장 높던 때 0.197 @ 4,500 · 0.190 @ 4,000). 더 오래 배워서 오르지 않는다 — 모자란 것은 학습 길이가 아니라 본 공정의 수다.
- fold 0 의 HBNU 검증에는 RH 가 한 레이어 (PR-41-130 — HBNU 의 RH 화소 대부분이 여기 있어 학습에 거의 없다), DB 가 2 레이어 39 화소뿐이다. 이 둘의 IoU (0.00 – 0.07) 는 읽지 않는다 — 그래서 6 클래스 평균을 함께 본다.

표 전체 (1036² · 앞 단계의 모델 · 클래스별 차) 는 `experiments/segmentation/v9_staged/figures/compare/sz1036/cv_compare.md`, 로그는 `logs/v9/cv_f0_J-S-GS_2026-11-30.log`.

**J 로 배포할 모델을 만들려면** (두 사람 GT 전부 — 기존 125 + HBNU 199 레이어, 10,000 step, GPU 4대 약 2시간. 생성 데이터는 쓰지 않는다. 2026-12-01 에 스모크 확인):

```bash
DEFSEG_V9_PHASE=train DEFSEG_V9_VARIANT=J DEFSEG_V9_STAGES=J docker compose up -d --build
#   → checkpoints/vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J/full/last.pt
```

### 생성 데이터를 사람 GT 와 섞는 구성 — JGU · JGD (2026-12-01, 사용자 제안. 풀런은 아직 돌지 않았다)

J 에 그려 넣기 세트를 **도메인 하나로 더 섞는다**. 단계는 J 하나다 (v7 의 합성 도메인을 그대로 쓴다 — 추출의 몫 0.3: 뽑는 표본의 30% 가 생성 레이어이고 사람 GT 를 뽑는 횟수가 그만큼 준다. 생성 레이어는 언제나 학습 쪽이다).

| 구성 | 생성 레이어의 라벨 | 데이터셋 |
|---|---|---|
| **JGU** | 넣은 자리만 (그려 넣은 SE · DB · RH 와 빈 그리기의 정상). 나머지 화소는 라벨 없음 | `cache/v9_s1/ins_v1__none/` — 1,572 장 (라벨이 2,000 화소에 못 미치는 951 장은 뺀다) |
| **JGD** | 넣은 자리 + 나머지 화소는 DSCNN 라벨 | `cache/v9_s1/ins_v1__dscnn/` — 2,523 장 (S1 이 배운 그 데이터셋) |

```bash
DEFSEG_V9_PHASE=cv DEFSEG_V9_CONFIGS="JGU" docker compose up -d --build          # fold 0, GPU 4대 약 2시간
DEFSEG_V9_PHASE=cv DEFSEG_V9_CONFIGS="JGU JGD" docker compose up -d --build      # 둘 다, 약 4시간
```

- 견주는 것은 fold 0 의 J 다 (HBNU 0.218 · 기존 GT 0.471 — 이미 있다). 비교 표에 `JGU − J` · `JGD − J` · `JGD − JGU` 의 판정이 더해진다.
- **JGD 는 DSCNN 예측을 학습 내내 사람 GT 와 함께 라벨로 쓴다** — "S1 에서만" 이라는 지금까지의 범위를 넓힌다. DSCNN 예측은 사람 GT 와 기준이 다르다 (Printed 를 더 좁게 낸다, Spatter 가 화소의 4.5%). JGU 는 그 충돌이 없다.
- fold 0 의 HBNU 검증에는 RH 가 한 레이어 · DB 가 39 화소뿐이라, 넣은 세 클래스 가운데 HBNU 에서 읽을 수 있는 것은 SE 다. 기존 GT 검증 22 레이어에서는 셋 다 읽는다.
- 지난 근거: v7 의 W (레이어를 통째로 그린 세트를 기존 GT 와 섞음, 몫 0.3) 는 평균이 그대로였고 다른 장비에서 SP 가 내렸다. v9 의 GS (생성 데이터를 앞 단계에 둠) 는 효과가 없었다 (위). 생성 세트의 배경은 ORNL 장비의 사진이라 HBNU 의 공정 다양성을 늘려 주지는 않는다.
- 스모크에서 잡은 것: 라벨이 하나도 없는 장만 모인 배치에서 loss 가 nan 이 된다 (세트의 31% 는 아무것도 넣지 않은 장이다). 그래서 `__none` 데이터셋은 라벨이 `config_v9.S1_MIN_LABELED_PX` (2,000) 화소에 못 미치는 장을 넣지 않는다.
- 전부 학습은 `DEFSEG_V9_PHASE=train DEFSEG_V9_VARIANT=JGU DEFSEG_V9_STAGES=J` (돌려 보지는 않았다).

스모크 (GPU 2대, 2분 — 224² · 6 step, run 이름이 `…sz224…` 라 풀런과 섞이지 않는다):

```bash
DEFSEG_V9_PHASE=cv NPROC=2 NVIDIA_VISIBLE_DEVICES=2,3 DEFSEG_V9_EXTRA=--quick \
  docker compose -p defseg-v9-smoke up --build --exit-code-from defseg-am-v9
```

## phase 와 환경변수

| phase | 하는 일 | GPU |
|---|---|---|
| `s1data` | S1 의 데이터셋을 만든다 (`train` 이 없으면 알아서 만든다) | 없음 |
| `check` | 그려 넣기 세트의 점검 I2 · I3 | 1대 |
| `train` | `DEFSEG_V9_STAGES` 의 단계를 차례로 학습 | 4대 |
| `fit` | S3 의 모델을 HBNU · 기존 GT 의 학습 레이어에서 채점 | 1대 |
| `cv` | 교차검증 — `DEFSEG_V9_FOLDS` 의 fold 마다 `DEFSEG_V9_CONFIGS` 의 구성을 학습 → 검증 몫 채점 → 비교 표 | 4대 |
| `cv_eval` | 학습 없이, 있는 모델의 검증 몫 채점과 비교 표만 다시 | 1대 |
| `compare` | 비교 표만 다시 | 없음 |
| `folds` | fold 의 검증 목록 (`splits/cv5_v1/`) 이 데이터셋과 맞는지 확인 | 없음 |

| 환경변수 | 기본 | 뜻 |
|---|---|---|
| `DEFSEG_V9_PHASE` | (없음) | 안 주면 사용법만 나온다 |
| `DEFSEG_V9_STAGES` | `S1 S2 S3` | `train` 이 도는 단계. `S3` 만 주면 S2 의 `last.pt` 에서 시작한다 |
| `DEFSEG_V9_VARIANT` | `GS` | 꼬리표 — run 이름에 붙는다 |
| `DEFSEG_V9_SEED` | `42` | |
| `DEFSEG_V9_SET` | `ins_v1` | S1 의 그려 넣기 세트 |
| `DEFSEG_V9_REST` | `dscnn` | S1 의 나머지 화소: `dscnn` = DSCNN 라벨, `none` = 미레이블 |
| `DEFSEG_V9_FORCE` | `0` | `1` = 끝난 단계 (와 채점) 도 다시 돈다 |
| `DEFSEG_V9_FOLDS` | `0` | `cv` 가 도는 fold (0 – 4) |
| `DEFSEG_V9_CONFIGS` | `J S GS` | `cv` 가 도는 구성 |
| `DEFSEG_V9_REUSE_V6` | `1` | 구성 S 의 fold 0 의 S2 로 v6 의 `inlayer` 모델을 쓴다 |
| `DEFSEG_V9_EXTRA` | | 학습 스크립트에 넘길 인자 (`--quick`, `--total-steps 5000` 등) |
| `NPROC` | `4` | GPU 수. 4 가 아니면 effective batch 가 달라진다 |

compose 프로젝트 이름은 `defseg-v9` 다. 이 compose 는 `Data/HBNU` 를 읽기 전용으로 마운트한다 (2026-12-10 부터는 모든 compose 가 그렇게 한다 — repo 안으로 옮겨 온 폴더라, rw 인 repo 마운트 위에 read-only 로 덮는다).

## 산출물

```
cache/genaug/sets/ins_v1/                         그려 넣기 세트 (gen_photo/only_ornl_gt)
    visible/{0,1}/{id}.png                          사진 — 다시 그린 자리 밖은 원본과 값이 같다
    annotations/{id}.npy                            넣은 것만 적은 라벨 (나머지 -1)
    touched/{id}.npz                                다시 그린 화소
    meta/{id}.json · manifest.json · set_config.json
cache/v9_s1/ins_v1__dscnn/                        S1 의 학습용 데이터셋 (v6 의 로더가 읽는 구성)
    visible → 세트의 사진 (링크) · annotations/ · index.csv · classes.json
    s1_labels.json                                  대응표 · 클래스별 화소 · 점검 I4
experiments/segmentation/v9_staged/figures/checks/ins_v1/insert_check.{md,json}   세트의 점검 I2 · I3
checkpoints/<run>-S1|S2|S3/full/{last.pt, last_raw.pt}
experiments/segmentation/v9_staged/figures/<run>-S1|S2|S3/v6/full/{run.json, curve.csv, result.json, stage.json}
experiments/segmentation/v9_staged/figures/<run>-S3/v6/full/fit-{hbnu,legacy}_{native,resized}_last/     fit phase

교차검증 (`<cfg>` = J · S · GS, `<단계>` = J | S2 · S3 | S1 · S2 · S3, k = fold):
checkpoints/…_v9-<cfg>-s42-<단계>/cv/f<k>/{last.pt, last_raw.pt, best.pt}      (GS 의 S1 은 full/ 의 것을 쓴다)
experiments/segmentation/v9_staged/figures/…_v9-<cfg>-s42-<단계>/v6/cv/f<k>/{run.json, curve.csv, result.json, stage.json}
experiments/segmentation/v9_staged/figures/…_v9-<cfg>-s42-<단계>/v6/cv/f<k>/val-f<k>-{hbnu,legacy}_{native,resized}_last/   검증 몫의 채점 (v6 의 채점과 같은 형식)
experiments/segmentation/v9_staged/figures/compare/sz1036/cv_compare.{md,json}                               비교 표와 판정
experiments/segmentation/v9_staged/splits/cv5_v1/{legacy,hbnu,joint}_f<k>.json                        fold 의 검증 목록 (`data/fold_lists.py`)
```

`<run>` = `vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42`. `stage.json` 에 그 단계의 데이터와 출발 가중치가 적힌다
(v7 의 학습 코드가 쓰는 `run.json` 과 ckpt 에는 `init_from` 이 None 으로 적힌다 — `stage.json` 이 정본이다).

## 세트의 점검

| 점검 | 무엇 | 어디서 |
|---|---|---|
| I2 | 기준선 모델이 넣은 결함을 그 클래스로 읽는 비율 (기준 0.60) | `check` phase |
| I3 | 빈 그리기를 결함이라 부르는 비율이 그리기 전보다 오르는가 (기준 +1%p) | `check` phase |
| I4 | DSCNN 의 Printed 가 CAD 파트 안에 있는가 — 사진과 라벨의 층 · 좌표가 맞게 짝지어졌는가 (기준 0.95, 못 미치면 멈춘다) | `s1data` |
| I5 | 다시 그린 자리 밖의 화소가 원본과 같은가 (다르면 멈춘다) | 세트를 만들 때 |

I1 (사람이 보는 시트) 은 2026-12-01 에 만들었다 — `python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.insert_sheet [--n 10]` (CPU 몇 초) → `experiments/segmentation/v9_staged/figures/checks/ins_v1/samples/{full_01, full_02, zoom}.png`.
라벨 맵 | 원본 (용융 직후) | 생성 (용융 직후) | 원본 (도포 직후) | 생성 (도포 직후) 를 나란히 놓는다 (`full` = 레이어 전체, `zoom` = 넣은 객체 하나씩 확대). 레이어는 규칙으로 고른다 (빌드 · 클래스를 번갈아, 넣은 화소 수가 중앙값인 장). 사용자의 확인 전이다.

### 세트 `ins_v1` 의 결과 (2026-11-28)

세트는 GPU 4대로 72분에 만들었다: 2,523 장 — 결함이 든 장 RH 1,312 · SE 1,314 · DB 1,317, 아무것도 넣지 않은 장 781.
넣은 객체 RH 3,328 · SE 16,590 · DB 18,444 · 빈 그리기 9,337. 그린 창 28,598 개, 다시 그린 화소 5.2%.

| 빌드 | RH 를 RH 로 | SE 를 SE 로 | DB 를 DB 로 | 빈 그리기를 결함으로 (그린 뒤) | (그리기 전) | I4 (평균 / 최소) |
|---|---:|---:|---:|---:|---:|---:|
| B2 | 0.87 | 0.84 | 0.86 | 2.95% | 3.92% | 1.000 / 0.998 |
| B3 | 0.87 | 0.79 | 0.87 | 1.11% | 1.05% | 0.999 / 0.994 |
| B4 | 0.74 | 0.79 | **0.50** | 2.06% | 3.09% | 1.000 / 1.000 |
| B5 | 0.85 | 0.84 | 0.83 | 3.23% | 4.25% | 1.000 / 1.000 |
| 전체 | 0.84 | 0.81 | 0.77 | 2.11% | 2.73% | |

- 기준에 못 미친 것은 **B4 의 DB** 하나다 (0.50 < 0.60). 넣은 DB 화소의 20% 를 다른 결함으로, 30% 를 정상으로 읽는다. 점검은 경고만 하므로 학습은 그대로 돈다.
- 빈 그리기는 결함으로 더 읽히지 않는다 (그리기 전보다 낮다) — 다시 그린 자리의 매끈한 자국이 결함처럼 보이지는 않는다는 뜻이다.
- S1 데이터셋의 클래스별 화소: Pow 84.96% · Prt 3.86% · RS 1.29% · RH 0.52% · SE 0.05% · SP 4.51% · OM 0.003% · DB 0.17% · 미레이블 4.65%.
  RH · SE 는 거의 전부, DB 는 대부분이 넣은 것이고 RS · SP · OM 은 DSCNN 라벨에서 온다. IS · PS 는 없다.
- 기록: `experiments/segmentation/v9_staged/figures/checks/ins_v1/insert_check.{md,json}`, `cache/v9_s1/ins_v1__dscnn/s1_labels.json`, 컨테이너 로그 `logs/v9/`.

## 스모크 (2026-11-27)

| 무엇 | 결과 |
|---|---|
| 세트 만들기 8 장 (`--quick`) · 32 장 (50 단계) | 창 하나에 0.58초, 레이어 한 장에 7.3초 (GPU 한 대). 다시 그린 화소 4 – 5% |
| S1 데이터셋 (8 장) | v6 의 로더가 읽는다. I4: 네 빌드 모두 0.99 이상 |
| S1 → S2 → S3, 6 step 씩 (compose, GPU 2대) | 세 단계가 이어진다. rank 사이의 출발값이 같다 |
| 출발 가중치 | S2 가 만든 모델의 가중치 58 개가 S1 의 `last.pt` 와 같다 |
| `fit` · `check` | 돈다 |

스모크를 다시 하려면 (GPU 한 대):

```bash
cd DefSeg_AM/experiments/generators/gen_photo/only_ornl_gt/docker && GENAUG_PHASE=insert NVIDIA_VISIBLE_DEVICES=3 GENAUG_EXTRA=--quick docker compose up --build
cd .
DEFSEG_V9_PHASE=train NPROC=1 NVIDIA_VISIBLE_DEVICES=3 DEFSEG_V9_SET=ins_v1_quick DEFSEG_V9_VARIANT=smoke DEFSEG_V9_EXTRA=--quick \
  docker compose -p defseg-v9-smoke up --build --exit-code-from defseg-am-v9
```

## 풀런 (2026-11-28, GS · seed 42)

세 단계가 03:45 – 09:30 에 끝났다 (단계마다 10,000 step · 114분, GPU 4대). rank 사이의 출발값이 같고 단계마다 바뀐다 (checksum 155828.9960 → 205794.7537 → 249847.7590).
마지막 학습 손실은 S1 0.057 · S2 0.053 · S3 0.043. S2 는 같은 데이터를 무작위 초기값에서 배운 v6 전수 학습보다 초반이 빠르고 (500 step 의 손실 0.131 대 0.205) 끝은 같다.

**결함 mIoU (원본 해상도, `last.pt`).** 굵은 글씨만 "그 모델이 학습에서 보지 않은 레이어" 의 점수다 — 나머지는 학습한 레이어를 맞히는 정도 (암기) 다.

| 모델 | HBNU 199 레이어 | 기존 GT 125 레이어 |
|---|---:|---:|
| v6 전수 학습 (기존 GT 만, S1 없음) | **0.106** | 0.788 |
| S1 (그려 넣기 세트 + DSCNN 라벨) | **0.060** | **0.048** ¹ |
| S2 (S1 → 기존 GT) | **0.101** | 0.809 |
| S3 (S2 → HBNU) — 배포할 모델 | 0.824 | 0.153 ² |

¹ S1 은 사람 GT 를 배우지 않았지만, 넣은 결함의 모양과 생성 모델은 이 가운데 87 레이어에서 왔다. ² S2 에서 배운 레이어다 — S3 을 거치며 잊은 뒤의 값.

클래스별 IoU (원본 해상도):

| 모델 · 데이터 | Pow | Prt | IS | PS | RS | RH | SE | SP | OM | DB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S3 · HBNU (학습한 레이어) | 0.98 | 0.96 | 0.97 | 0.96 | 0.65 | 0.93 | 0.80 | 0.50 | 0.82 | 0.97 |
| S3 · 기존 GT (잊은 뒤) | 0.84 | 0.43 | 0.10 | 0.51 | 0.10 | 0.12 | 0.11 | 0.22 | 0.01 | 0.06 |
| S2 · 기존 GT (학습한 레이어) | 0.97 | 0.95 | 0.97 | 0.99 | 0.85 | 0.48 | 0.86 | 0.77 | 0.85 | 0.70 |
| S2 · HBNU (보지 않음) | 0.94 | 0.80 | 0.02 | 0.34 | 0.06 | 0.00 | 0.29 | 0.06 | 0.01 | 0.03 |
| v6 전수 · HBNU (보지 않음) | 0.94 | 0.81 | 0.02 | 0.36 | 0.07 | 0.00 | 0.29 | 0.06 | 0.02 | 0.03 |
| S1 · HBNU (보지 않음) | 0.93 | 0.76 | 0.00 | 0.00 | 0.12 | 0.01 | 0.28 | 0.05 | 0.00 | 0.01 |

읽는 법:

- **S3 은 기존 GT 를 거의 다 잊었다** — 0.809 → 0.153. Printed 조차 0.95 → 0.43 이다. 배포할 모델은 사실상 HBNU 장비의 모델이고, 기존 8 소스 (ORNL 쪽 장비) 의 사진에는 그 장비를 본 적 없는 모델과 비슷하게 답한다.
- **장비가 바뀌면 점수가 크게 떨어진다** — HBNU 를 보지 않은 모델은 HBNU 에서 0.10 이다 (v6 의 `loso_L21` 0.17 과 같은 모습). HBNU GT 를 넣은 것이 이 모델에서 가장 큰 변화다.
- **S1 (생성 단계) 은 본 적 없는 HBNU 에서 차이를 만들지 못했다** — S1 을 거친 S2 0.101, 거치지 않은 v6 전수 0.106 (seed 하나). S1 만으로는 0.06 이다 (IS · PS 는 S1 의 라벨에 없다).
- **S3 의 HBNU 0.824 는 성능이 아니다** — 학습한 레이어다 (기존 GT 에서 같은 식의 값이 0.79 – 0.81 이고, 떼어 둔 레이어의 점수는 0.467 이었다). 새 HBNU 레이어에서의 점수는 교차검증으로만 알 수 있다.
  학습한 레이어에서도 RS 0.65 · SP 0.50 은 낮다.

만든 법: S3 의 두 칸은 `fit` phase (GPU 한 대, 93초). 나머지는 같은 채점 껍데기를 run 이름과 꼬리표만 바꿔 불렀다 (`--run-name <run> --data hbnu|legacy --tag-prefix unseen-hbnu|fit-legacy|nogt-legacy`, 한 번에 40 – 50초).
결과는 `experiments/segmentation/v9_staged/figures/<run>/v6/full/<꼬리표>_{native,resized}_last/metrics.json` (v6 전수의 기존 GT 칸은 그 run 의 `trainfit_*`). 1036² 의 값은 원본 해상도와 0.02 안에서 같다. 학습 · 채점 로그는 `logs/v9/`.

## 알아둘 것

- **이 모델에는 점수가 없다.** 사람 GT 를 전부 학습에 썼으므로 본 적 없는 레이어가 남지 않는다. 성능은 나중의 교차검증 실행에서 잰다.
- **S1 은 남지 않았다고 보는 것이 맞다.** S1 을 거친 S2 와 거치지 않은 v6 전수 학습이 본 적 없는 HBNU 에서 같다 (위의 표).
- **S3 뒤에는 HBNU 장비에 맞춰진다.** 마지막 단계가 HBNU 만 보기 때문이다 — 기존 GT 의 결함 mIoU 가 0.809 에서 0.153 으로 내렸다 (위의 표). 기존 8 소스의 장비에도 쓸 모델이면 두 사람 GT 를 섞어 한 번에 학습해야 한다 (기준선 J — 아직 없다).
- S3 의 추출은 v6 의 식 그대로다 (그룹 균등 절반 + 클래스 균등 절반). 그룹이 HBNU 의 공정 68 개라서, 레이어가 하나뿐인 공정의 레이어가 더 자주 뽑힌다 (표본당 상한은 그대로 걸린다).
- v6 · v7 의 코드를 고친 뒤에는 위의 스모크를 다시 돈다 (v9 는 그 코드를 그대로 부른다).
- **백본은 hub 캐시에서 읽고 GitHub 에 접속하지 않는다** (2026-11-28 — `common/models/model.py` 가 브랜치 `:main` 을 적어 부른다). 그날 03:31 의 첫 풀런 시도는 GitHub 가 504 를 내서
  백본을 미리 읽는 단계에서 멈췄다 (캐시가 있어도 torch.hub 가 기본 브랜치를 확인하러 접속했다). 고친 뒤 GitHub 가 계속 504 인 채로 `check` 가 컨테이너 안에서 돌았다.
- `docker compose up` 을 붙여서 (`-d` 없이) 띄우면 로그가 두 번씩 찍혀 보일 수 있다 — 실제로는 한 번 돈 것이다 (`docker logs` 로 보면 한 번이다).

## 아직 없는 것

- 교차검증의 **fold 1 – 4** — fold 0 은 2026-11-30 에 돌았다 (위의 "fold 0 의 결과"). 나머지를 돌지는 정하지 않았다.
- **J 의 전부 학습** (fold 0 에서 가장 나은 구성으로 만드는 배포 모델) — 명령은 위에 있다. 아직 돌지 않았다.
- GS-U (S1 의 나머지 화소를 라벨 없음으로 — DSCNN 라벨의 효과를 가르는 구성). S1 의 데이터셋을 `--rest none` 으로 만드는 길만 있다.
- S 의 전부 학습: `DEFSEG_V9_PHASE=train DEFSEG_V9_VARIANT=S DEFSEG_V9_STAGES="S2 S3"` 로 돈다 (돌려 보지는 않았다). GS 의 전부 학습은 이미 있다.
