# sj_V1 실행법 — 기준선 + 백본 SoMA

설계 · 설정 · 측정은 [../README.md](../README.md). 여기는 실행법만.

**학습 데이터**: 사람 GT 만 (기존 GT · HBNU GT). 생성 데이터와 DSCNN 예측은 쓰지 않는다.
**풀런은 사용자의 허락을 받고 띄운다** (2026-12-19 사용자: "너가 실험을 띄우는데 내 허락 받고") — 아래 명령은 GPU 4대를 5시간 반 쓴다 (다른 대화의 학습과 겹치지 않게 GPU 를 먼저 확인).
**설정 (2026-12-19 사용자 결정)**: block 3 – 11 의 attention · MLP 층 · rank 16 · AWD 없음 · 백본 fp32 — 전부 기본값이다.
**이 compose 의 `cv` (정식 조건 — GPU 4대 × 4 장) 는 2026-12-19 13:54 에 처음 띄웠다** (사용자의 허락: "SoMA + 가중 CE 정식 조건으로 띄워줘" — 그 실행 하나에 대한 것. `SJ_V1_PHASE=cv SJ_V1_DATA=joint SJ_V1_FOLD=f0`, seed 42, run `…_sjV1-J-soma-s42`, 로그 `logs/sj_V1/train_J_soma_s42_formal_2026-12-19.log`. 0.51 step/s). **19:36 에 채점까지 끝났다 (학습 340.7분) — 결과: 기준선 J 와 같다** (결함 mIoU HBNU 0.218 → 0.222 · 기존 GT 0.471 → 0.458, 둘 다 문턱 ±0.02 안. `../README.md` 의 "정식 조건의 결과"). 끝난 실행이라 같은 명령을 다시 주면 건너뛴다 (`SJ_V1_FORCE=1` 로 다시 돈다 — 띄우려면 사용자의 허락을 받는다). 2026-12-19 밤의 SoMA 실행 둘은 sj_V2 의 `scripts/launch_1gpu_factorial.sh` 가 GPU 한 대씩으로 띄운 것이다 (정식 조건이 아니다).

## phase

```bash
cd DefSeg_AM/experiments/segmentation/sj_V1_soma/docker      # .env (UID_GID) 는 만들어 두었다
```

| `SJ_V1_PHASE` | 하는 일 | GPU · 시간 |
|---|---|---|
| `cv` | fold 학습 → 본 적 없는 레이어 채점 (HBNU 43 · 기존 GT 22, 원본 해상도 + 1036²) → 비교 표 | 4대 · fp32 약 5시간 반 (bf16 으로 바꾸면 약 2시간 — 쓰지 않기로 했다) |
| `eval` | 채점 · 표만 다시 | 1대 · 2분 |
| `compare` | 표만 다시 (`figures/compare/sz1036/compare.md`) | 없음 |

끝난 실행 (`checkpoints/<run>/cv/<fold>/last.pt` 가 있는 것) 은 건너뛴다 — 다시 돌리려면 `SJ_V1_FORCE=1`.

## 환경변수

| 변수 | 기본 | 뜻 |
|---|---|---|
| `SJ_V1_DATA` | `joint` | `joint` = 기존 GT + HBNU 를 섞는다 (v9 의 구성 J, fold `f0` … `f4`) · `legacy` = 기존 GT 만 (v6 의 fold 이름) |
| `SJ_V1_FOLD` | joint → `f0`, legacy → `inlayer` | 학습에서 떼는 검증 fold |
| `SJ_V1_PRECISION` | `fp32` | 사용자가 fp32 로 정했다. `bf16` = 백본만 bfloat16 autocast (decoder · 손실은 fp32) — 코드에는 남아 있다 |
| `SJ_V1_SOMA` | `1` | `0` = 얼린 백본 — 기준선과 같은 학습 (기준선을 다시 만들 때만) |
| `SJ_V1_SEEDS` | `42` | 여럿이면 `"42 43"` |
| `SJ_V1_VARIANT` | (자동) | run 이름의 꼬리표. 자동: `J-soma` · `J-soma-bf16` · `L-soma` · `J-frozen` … |
| `SJ_V1_EXTRA` | | 학습 스크립트에 더 줄 인자 — `--soma-rank 8`, `--soma-first-block 0`, `--soma-lr-mult 1.0`, `--soma-component principal`, `--quick` … (꼬리표를 함께 바꿀 것) |
| `NPROC` · `NVIDIA_VISIBLE_DEVICES` | `4` · `0,1,2,3` | GPU 수와 번호. 4 가 아니면 effective batch 가 달라져 기준선과 견줄 수 없다 |

## 주 실험의 명령

```bash
# (1) 기존 GT + HBNU, fold 0, SoMA — 기준선은 v9 의 J (HBNU 0.218 · 기존 GT 0.471)
SJ_V1_PHASE=cv SJ_V1_DATA=joint SJ_V1_FOLD=f0 docker compose up -d --build                          # fp32 (기본), 약 5시간 반
docker compose logs -f

# (2) 기존 GT 만, inlayer, SoMA — 기준선은 v6 의 inlayer (기존 GT 0.467 · HBNU 0.101)
SJ_V1_PHASE=cv SJ_V1_DATA=legacy SJ_V1_FOLD=inlayer docker compose up -d --build

docker compose down
```

run 이름: `vitb14_reg_dpt_dual_sz1036_10cls_sjV1-<꼬리표>-s<seed>`.

## 산출물

```
checkpoints/<run>/cv/<fold>/{best.pt, last.pt}             # decoder + SoMA 의 A · B · bias (+ 처음 값). 71 MB
experiments/segmentation/sj_V1_soma/figures/<run>/v6/cv/<fold>/
    run.json · curve.csv · result.json                      # v6 · v7 과 같은 형식
    soma_curve.csv                                          # 검증 때마다: SoMA 의 weight decay, 백본이 움직인 정도 ‖ΔW‖/‖W‖
    val-f0-{hbnu,legacy}_{native,resized}_last/metrics.json  # 본 적 없는 레이어의 채점 (v9 의 교차검증과 같은 이름 · 형식)
experiments/segmentation/sj_V1_soma/figures/compare/sz1036/{compare.md, compare.json}   # 기준선과 한 표
```

`metrics.json` 의 `overall.defect_miou` 가 결함 mIoU 다. **주 지표는 원본 해상도** (`native`).

## 스모크 (GPU 한 대, 224², 6 step)

```bash
SJ_V1_PHASE=cv SJ_V1_DATA=joint SJ_V1_FOLD=f0 NPROC=1 NVIDIA_VISIBLE_DEVICES=3 SJ_V1_VARIANT=smoke SJ_V1_EXTRA=--quick \
  docker compose -p defseg-sj-v1-smoke up --build --exit-code-from defseg-am-sj-v1
docker compose -p defseg-sj-v1-smoke down
```

호스트에서 바로 (CWD = repo 의 부모 폴더):

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -m torch.distributed.run --nproc_per_node=1 --standalone \
  -m DefSeg_AM.experiments.segmentation.sj_V1_soma.training.train --data joint --fold f0 --quick --variant smoke
```

**"`--no-soma` = v7" 확인** (v6 · v7 · v9 를 고친 뒤 다시): 아래 둘의 6 step loss 가 넷째 자리까지 같아야 한다
(2026-12-19: 2.3656 · 2.3457 · 2.0865 · 1.3495 · 1.3473 · 3.866 — 마지막 자리의 차이는 v7 을 두 번 돌렸을 때와 같은 크기).

```bash
... -m DefSeg_AM.experiments.segmentation.v7_aug.training.train --fold inlayer --quick --variant sjcmp
... -m DefSeg_AM.experiments.segmentation.sj_V1_soma.training.train --data legacy --fold inlayer --quick --no-soma --variant smoke-L-frozen
```

## 주의

- `--remove-orphans` 를 붙이지 않는다. 프로젝트 이름은 `defseg-sj-v1` (스모크는 `-p defseg-sj-v1-smoke`).
- GPU 0 · 1 · 2 에는 서빙 컨테이너가 3 – 5.5 GB 를 쓰고 있다. SoMA 학습은 GPU 한 대에 23 GB 안팎을 잡는다 (기준선 22 GB) — 들어간다. 정식 조건 (GPU 4대) 에서 잰 값은 한 대에 24.6 GB 다 (2026-12-19) — **GPU 2 는 서빙 5.5 GB 와 합쳐 30.1 / 32.6 GB, 여유가 2.5 GB 뿐이다** (서빙 쪽이 메모리를 더 잡으면 어느 한쪽이 멈출 수 있다).
- GPU 4대 · fp32 의 스모크 (`NPROC=4 SJ_V1_VARIANT=smoke-ddp4 SJ_V1_EXTRA=--quick`, `-p defseg-sj-v1-smoke`) 는 2026-12-19 에 통과했다 (4 rank 의 처음 값이 같다 · 학습 → 채점 → 표. 로그 `logs/sj_V1/smoke_compose_cv_ddp4_quick_2026-12-19.log`). 컨테이너 로그의 시각은 UTC 다 (KST − 9시간).
- sj_V1 의 ckpt 는 v6 의 `load_model` 로 읽을 수 없다 (SoMA 가중치가 빠진 채 읽힌다 — decoder 만 맞는다). 채점 · 추론은 `sj_V1_soma/inference/evaluate.py` 의 `load_model` 을 쓴다.
  v6 · v7 의 `infer` · `ornl_compare` · `gt_compare` 와 루트 `scripts/compare_*_all` 은 sj 의 ckpt 를 모른다.
