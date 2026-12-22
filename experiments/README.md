# experiments — 실험 목차

실험은 두 묶음이다. 폴더마다 한 쪽짜리 `SUMMARY.md` 가 있다 (2026-12-13 작성 — 무엇을 했나 · 무엇으로 학습했나 · 만든 모델 · 결과 · 더 볼 곳).
요약은 그날까지의 상태이고, 정본은 각 폴더의 계획서 (`PLAN_*.md`) · 결과 문서 · `docker/README.md` 다.

- `segmentation/` — **분할 모델**: 레이어의 사진 두 장에서 결함을 화소 단위로 가르는 모델 (v1 – v9) 과 DSCNN 재구현
- `generators/` — **생성 모델**: 분할 모델의 학습 데이터를 만들려는 모델 (사진을 그리는 것 둘 · 결함 맵을 만드는 것 셋)

## 분할 모델 (`segmentation/`)

학습 데이터의 세 칸: **GT** = 사람이 칠한 정답 · **DSCNN** = ORNL 이 배포한 DSCNN 예측 (의사 라벨) · **생성** = 생성 모델이 그린 데이터.

| 폴더 | 한 줄 | GT | DSCNN | 생성 | 대표 결과 | 상태 |
|---|---|:-:|:-:|:-:|---|---|
| [v1_12cls](segmentation/v1_12cls/SUMMARY.md) | 첫 버전. 12 클래스, 2 단계 학습 | ✔ | ✔ | | 본 적 없는 소스의 사람 GT mIoU 0.111 | 끝 · 가중치 지움 |
| [v2_8cls](segmentation/v2_8cls/SUMMARY.md) | 8 클래스, 소스를 하나씩 떼는 8-fold | ✔ | ✔ | | 8 fold 평균 mIoU 0.253 | 끝 · 가중치 지움 |
| [v3_10cls](segmentation/v3_10cls/SUMMARY.md) | 10 클래스, 사람 GT 전부 학습, GPU 4 대 | ✔ | ✔ | | DSCNN 예측과의 일치 0.513 (8 클래스) | 끝 · 가중치 지움 |
| [v4_11cls](segmentation/v4_11cls/SUMMARY.md) | 11 클래스, ViT-B 백본. **원고 · 서빙의 모델** | ✔ | ✔ | | 사람 GT 결함 mIoU 0.031 | 끝 |
| [v5_gtonly](segmentation/v5_gtonly/SUMMARY.md) | DSCNN 예측을 빼고 사람 GT 만으로 | ✔ | | | `inlayer` 0.407 · 본 적 없는 장비 0.178 | 끝 |
| [v6_diva](segmentation/v6_diva/SUMMARY.md) | DIVA 의 새 클래스 10 개. **이후의 기준선** | ✔ | | | `inlayer` **0.467** | 끝 |
| [v7_aug](segmentation/v7_aug/SUMMARY.md) | v6 + 생성 레이어를 섞어 학습 | ✔ | | ✔ | 대상 클래스 평균 0.453 → 0.447 (효과 없음) | 첫 실행까지 |
| [v8_norm](segmentation/v8_norm/SUMMARY.md) | v6 + 사진의 밝기 · 조명 보정 | ✔ | | | 0.467 → 0.477 (효과 없음) | 첫 실행까지 |
| [v9_staged](segmentation/v9_staged/SUMMARY.md) | 생성 → 기존 GT → HBNU GT 를 이어 학습 | ✔ | ✔ (S1) | ✔ (S1) | 본 적 없는 HBNU 0.18 – 0.22 | fold 0 까지 |
| [dscnn](segmentation/dscnn/SUMMARY.md) | DSCNN 논문의 모델을 다시 짜서 사람 GT 로 학습 | ✔ | | | `inlayer` 0.336 – 0.398 | 끝 |

대표 결과의 수는 따로 적지 않았으면 **결함 mIoU · 원본 해상도** 다. 버전마다 클래스와 검증 레이어가 달라 이 칸끼리 그대로 견주면 안 된다 — 아래 "같은 레이어에서 견준 값" 을 본다.

`segmentation/figures/` 에는 여러 버전을 한 그림에 놓은 비교가 있다 (`compare_gt_all` · `compare_ornl_all` 등 — 저장소 루트의 `scripts/` 가 만든다).

## 생성 모델 (`generators/`)

| 폴더 | 무엇을 주면 무엇을 만드나 | 학습한 것 | 모델 | 상태 |
|---|---|---|---|---|
| [gen_photo/only_ornl_gt](generators/gen_photo/only_ornl_gt/SUMMARY.md) | 결함 맵 → 사진 두 장 | 기존 GT 87 레이어의 사진 + 주석 없는 ORNL 사진 | `fill_w256` | 끝 · 코드는 그대로 둔다 |
| [gen_photo/ornl_hbnu_gt](generators/gen_photo/ornl_hbnu_gt/SUMMARY.md) | 결함 맵 → 사진 두 장 (가장자리 없이 판 전체) | 사람 GT 324 레이어 전부 (기존 + HBNU) 의 사진 + ORNL 사진 | `fill_w256_cond_gtall` | 모델까지. 세트를 만드는 코드 없음 |
| [gen_label/only_se_rs](generators/gen_label/only_se_rs/SUMMARY.md) | 부품 배치 → 결함 맵 (RS · SE) | 사람 GT 의 라벨 맵 254 장 + DSCNN 예측의 SE 층 44 장 | `map_s512` | 모델까지. 세트를 만드는 코드 없음 |
| [gen_label/all_8_defects](generators/gen_label/all_8_defects/SUMMARY.md) | 부품 배치 → 결함 맵 (결함 8 종류) | 위와 같은 298 장 | `map_c8_s512` | 모델까지. 세트를 만드는 코드 없음 |
| [gen_label/dscnn_pretrain_gt_finetune](generators/gen_label/dscnn_pretrain_gt_finetune/SUMMARY.md) | 부품 배치 → 결함 맵 (결함 8 종류) — **두 단계로 학습** | 1 단계: DSCNN 예측 13,982 층 (B2 – B5 의 모든 층) → 2 단계: 사람 GT 의 라벨 맵 254 장 | `pretrain_dscnn_all_s512` → `finetune_gt_s512` | 두 단계 학습이 돌았다 (2026-12-13). 2 단계의 모델은 Spatter 를 `map_c8_s512` 보다 진짜에 가깝게 그린다 (큰 덩어리 0.34 → 0.00 · 부품 가까이 0.51 → 0.60). **견줄 실행 `scratch_gt_s512` 가 없어 1 단계의 효과인지는 모른다** |

폴더 이름은 `<묶음>/<판>` 이다 (2026-12-13 에 한 겹 더 갈랐다): 묶음 `gen_photo` = 결함 맵 → 사진, `gen_label` = 부품 배치 → 결함 맵.
`generators/gen_label/rules/` 는 실험이 아니라 **결함 생성 규칙** 이다 (2026-12-13 — 분류 체계의 정의와 사람 GT 측정에서 뽑은 규칙에 사용자가 준 규칙 둘 — "IS · PS 는 넓은 영역 한두 군데" · "IS 는 판의 40% 이상, PS 는 20% 이상" — 을 더한 것. `gen_label/all_8_defects` 가 맵을 그릴 때 참고한다, `--rules`. 설명은 그 폴더의 [RULES.md](generators/gen_label/rules/RULES.md)).
판의 이름은 학습한 자료 (`only_ornl_gt` = 기존 (ORNL) 사람 GT 만 · `ornl_hbnu_gt` = HBNU 사람 GT 까지) 나 만드는 결함 (`only_se_rs` = SE · RS 만 · `all_8_defects` = 여덟 종류 전부) 이나 학습하는 순서 (`dscnn_pretrain_gt_finetune` = DSCNN 예측을 먼저 · 사람 GT 를 추가로 — 2026-12-13, 지금 모델의 Spatter 의 모양이 이상해서 시작한 실험) 를 말한다.
옛 폴더 이름 (차례로 `gen_photo` · `gen_photo_hbnu` · `gen_labelmap` · `gen_labelmap_c8`) 은 산출물 폴더 (`cache · checkpoints · logs/<옛 이름>/` — 첫째만 `genaug`) 와 환경변수 · compose 의 이름에 그대로 남아 있다.

두 종류를 이으면 "부품 배치 → 결함 맵 → 사진" 이 된다. 그 이음은 점검용으로 여러 번 해 보았고 (`generators/gen_label/only_se_rs/figures/map_s512/hbnu_slicing_2026-12-03/` · `generators/figures/slicing_pipeline_*/`),
**2026-12-14 에 그것으로 학습용 생성 데이터셋을 처음 만들었다** — [generators/gen_dataset](generators/gen_dataset/README.md) (모델이 아니다 — 학습하지 않고, 학습해 둔 모델 둘 `finetune_gt_s512` · `fill_w256_cond_gtall` 과 결함 생성 규칙을 부른다):
HBNU 슬라이싱 단면 500 장 → 500 레이어, Spatter 없이. 데이터는 `Data/Generated/Generated_Dataset_slicing500_no_spatter_pbf-2026.11/` (사람 GT 데이터셋과 같은 구성), 미리보기는 `generators/gen_dataset/figures/`.
2026-12-15 에 오류 하나를 고쳤다 — IS · PS 의 범위 안에 든 부품 (125 장) 을 Super Elevation 으로 칠하고 도포 직후 사진에 드러냈다 (결함 생성 규칙 U4).
사진 모델이 사람 GT 를 전부 학습한 것이라 **이 데이터를 넣은 모델은 사람 GT 의 검증 fold 로 잴 수 없다**. 이 데이터로 학습한 분할 모델은 하나다 — v7 의 `gen500leak` (2026-12-15, 검증이 새는 것을 알고 돌린 빠른 확인: 기존 GT 22 장 0.467 → 0.482 · HBNU 43 장 0.102 → 0.148, 증거가 아니다). (생성 모델마다의 표의 "세트를 만드는 코드 없음" 은 그 폴더 안에 없다는 뜻이다.)

`generators/figures/synth_prototype/` 는 생성 모델이 아니라 규칙으로 결함을 넣어 본 시제품의 그림이다 (둘 다 repo 루트에 있다 — 계획 `docs/PLAN_RULESYNTH.md`, 스크립트 `scripts/synth_prototype/`).

## 같은 레이어에서 견준 값

결함 mIoU · 원본 해상도 · v6 의 클래스로 채점 (`segmentation/figures/compare_gt_all/`). † = 그 레이어를 학습에서 본 모델 — 다른 줄과 견주지 않는다.

| 모델 | 기존 GT 의 `inlayer` 검증 22 레이어 | HBNU 199 레이어 |
|---|---:|---:|
| DSCNN 재구현 (논문의 가중치) | 0.335 | 0.071 |
| v4 | 0.031 † | 0.076 |
| v5 (Soot → Spatter) | 0.333 | 0.067 |
| v6 | 0.467 | 0.101 |
| v7-W (생성 세트) | 0.479 | 0.097 |
| v8-B (밝기 맞춤) | 0.477 | 0.099 |
| v9-GS 의 S3 (배포 모델) | 0.137 † | 0.824 † |

- v5 는 클래스가 달라 (Powder Slumping 을 낼 수 없다) 이 표에서 낮게 나온다. v5 자신의 클래스로는 0.459 다.
- HBNU 를 배우지 않은 모델은 HBNU 에서 모두 0.1 안팎이다.
- v9 의 0.824 는 학습한 레이어의 값이다. 본 적 없는 HBNU 레이어에서는 0.18 – 0.22 다 (v9 의 fold 0).

## 용어

| 말 | 뜻 |
|---|---|
| 사람 GT | 사람이 칠한 정답. **기존 GT** = ORNL 장비의 8 소스 125 레이어 (`Data/ORNL/`), **HBNU GT** = HBNU 장비의 199 레이어 (`Data/HBNU/`, 2026-11-27) |
| DSCNN 예측 · 의사 라벨 | ORNL 이 자기 모델 (DSCNN) 로 낸 예측. ORNL 빌드 B1 – B5 의 HDF5 에 들어 있다. 사람이 확인한 정답이 아니다 |
| 생성 데이터 | 생성 모델이 그린 사진 (과 그 라벨). 코드와 옛 문서의 "합성 (synth)" 과 같은 것이다 |
| IoU · 결함 mIoU | IoU = 정답과 예측이 겹치는 넓이 ÷ 둘을 합친 넓이 (1 이면 같다). 결함 mIoU = 결함 클래스들의 IoU 평균 (정상 둘은 뺀다) |
| 원본 해상도 · 1036² | 예측을 사진의 원래 크기로 되돌려 채점한 값 (주 지표) · 모델 입력 크기 1036 × 1036 에서 채점한 값 |
| fold | 사람 GT 의 일부를 검증용으로 떼고 나머지로 학습하는 한 번의 실행 |
| `inlayer` | 소스마다 레이어 다섯 중 하나를 뗀 fold (학습 103 / 검증 22). 같은 빌드의 이웃 레이어가 학습에 있어 낙관적인 값이다 |
| `loso_L21` | 장비 L21 의 20 레이어를 통째로 뗀 fold. 본 적 없는 장비에서의 값이다 |
| EMA | 학습 중 가중치의 이동 평균. 저장하고 채점하는 것은 이 사본이다 |
| guidance | 생성 모델이 그릴 때 조건 (라벨 맵 · 스위치) 을 얼마나 세게 따르게 할지 정하는 값 |
| run 이름 | 학습 실행의 이름. 가중치는 `checkpoints/<run 이름>/`, 그림 · 수치는 그 실험 폴더의 `figures/<run 이름>/` 에 있다 |
| 클래스 약어 (v6 부터) | IS Incomplete Spreading · PS Powder Slumping · RS Recoater Streaking · RH Recoater Hopping · SE Super Elevation · SP Spatter · OM Over Melting · DB Debris |
