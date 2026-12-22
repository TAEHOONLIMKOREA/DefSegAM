# sj_V2 실행법 — 손실 · 가중치를 바꾼 실행

설계는 [../README.md](../README.md). **학습 데이터는 사람 GT 만** (기존 GT · HBNU GT). 풀런은 사용자의 허락을 받고 띄운다 — 실행 하나에 GPU 4대 · 약 2시간 (SoMA 와 함께면 약 5시간 반).
이 compose 는 **정식 조건** (GPU 4대 × 4 장 — 기준선 J 와 바로 견줄 수 있다) 이고 아직 돌지 않았다. 2026-12-19 밤의 실행 일곱은 GPU 한 대씩 쓰는 호스트 스크립트 `../scripts/launch_1gpu_factorial.sh` 가 띄웠다 (../README.md 의 "밤사이 실행").

```bash
cd DefSeg_AM/experiments/segmentation/sj_V2_imbalance/docker      # .env (UID_GID) 는 만들어 두었다
```

| `SJ_V2_PHASE` | 하는 일 | GPU · 시간 |
|---|---|---|
| `cv` | fold 학습 → 본 적 없는 레이어 채점 (HBNU 43 · 기존 GT 22) → 비교 표 | 4대 · 약 2시간 |
| `eval` | 채점 · 표만 다시 | 1대 · 2분 |
| `compare` | 표만 다시 (`figures/compare/sz1036/compare.md` — sj 의 모든 실행 + 기준선) | 없음 |

| 변수 | 기본 | 뜻 |
|---|---|---|
| `SJ_V2_LOSS` | `ce` | `ce` · `ce+tversky` (고른 것) · `ce+lovasz` · `ohem` · `ohem+lovasz` |
| `SJ_V2_WEIGHT_CLIP` | `10` | 클래스 가중치의 상한 (기준선 10 그대로 — 2026-12-19 에 3 에서 되돌렸다). `none` = 가중치 없음 |
| `SJ_V2_TVERSKY_FN` | `0.7` | Tversky 에서 놓친 화소의 무게 (헛짚은 화소의 무게 = 1 − 이 값) |
| `SJ_V2_DATA` · `SJ_V2_FOLD` | `joint` · `f0` | `legacy` 면 fold 는 `inlayer` |
| `SJ_V2_SOMA` · `SJ_V2_PRECISION` | `0` · `fp32` | `1` = sj_V1 의 SoMA 를 함께 (fp32 약 5시간 반 — 사용자가 fp32 로 정했다) |
| `SJ_V2_SEEDS` | `42` | |
| `SJ_V2_VARIANT` | (자동) | `<J\|L>-<frozen\|soma[-bf16]>-<w상한\|nw>[-ohem][-lov][-tv<놓침의 무게>]` |
| `SJ_V2_EXTRA` | | `--lovasz-weight 0.5`, `--ohem-thresh 0.9`, `--quick` … |
| `NPROC` · `NVIDIA_VISIBLE_DEVICES` | `4` · `0,1,2,3` | |

```bash
SJ_V2_PHASE=cv SJ_V2_LOSS=ce+tversky docker compose up -d --build                      # 고른 손실 → …_sjV2-J-frozen-w10-tv0.7-s42
SJ_V2_PHASE=cv SJ_V2_LOSS=ce+tversky SJ_V2_SOMA=1 docker compose up -d --build         # SoMA 와 함께 → …_sjV2-J-soma-w10-tv0.7-s42 (약 5시간 반)
SJ_V2_PHASE=cv SJ_V2_LOSS=ce+lovasz docker compose up -d --build                       # 둘째 후보 → …_sjV2-J-frozen-w10-lov-s42
SJ_V2_PHASE=cv SJ_V2_LOSS=ohem SJ_V2_WEIGHT_CLIP=none docker compose up -d --build     # 구현만 한 것 → …_sjV2-J-frozen-nw-ohem-s42
docker compose logs -f
docker compose down
```

한 번에 하나씩 띄운다 (같은 프로젝트 이름 · GPU 4대). 이어서 돌리려면 앞의 것이 끝난 뒤 다음 명령을 준다.

산출물: `checkpoints/<run>/cv/<fold>/{best,last}.pt`, `experiments/segmentation/sj_V2_imbalance/figures/<run>/v6/cv/<fold>/{run.json, curve.csv, result.json, val-f0-{hbnu,legacy}_{native,resized}_last/}`.

스모크 (GPU 한 대, 224², 6 step):

```bash
SJ_V2_PHASE=cv SJ_V2_LOSS=ce+lovasz NPROC=1 NVIDIA_VISIBLE_DEVICES=3 SJ_V2_EXTRA=--quick \
  docker compose -p defseg-sj-v2-smoke up --build --exit-code-from defseg-am-sj-v2
docker compose -p defseg-sj-v2-smoke down
```

"기준선과 같은 계산" 확인 (sj_V1 · v6 · v7 을 고친 뒤 다시): `--loss ce --weight-clip 10 --data legacy --fold inlayer --quick` 의 6 step loss 가
v7 의 `--fold inlayer --quick` 과 넷째 자리까지 같아야 한다 (sj_V1 의 docker/README).

**재현율 보고서** 는 `cv` · `eval` 이 채점 뒤에 함께 만든다 (`figures/recall_report/<run>__<fold>/` — 2026-12-19 에 더했다). 따로 만들려면 호스트에서 (GPU 한 대, 2 – 3분. 학습이 아니다):

```bash
cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.inference.recall_report \
  --run-name <run> --fold f0 --taus -1.5 -1 -0.5 0 0.25 0.5 0.75 1
```

`ce+tversky` 와 재현율 보고서를 더한 뒤의 compose 도 컨테이너 스모크를 통과했다 (2026-12-19 09:17 — GPU 2, `SJ_V2_LOSS=ce+tversky NPROC=1 SJ_V2_VARIANT=smoke SJ_V2_EXTRA=--quick`, 학습 → 채점 → 재현율 보고서 → 표. 로그 `logs/sj_V2/smoke_compose_tversky_2026-12-19.log`, 스모크 산출물은 지웠다).
