# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 1. Project

L-PBF powder bed 카메라 이미지(layer 당 visible/0 melt 직후 + visible/1 도포 직후 dual 입력)에서
결함을 픽셀 단위 semantic segmentation 하는 모델. **DINOv2 (frozen, weight-shared) ×2 →
per-stage `concat(f0, f1, f1−f0)` 융합 → 자체 구현 DPT decoder → class logits**.
학습 대상은 decoder/head 뿐이고 **checkpoint 에도 trainable weight 만 저장**된다
(로드 시 backbone 은 torch.hub 로 별도 로드).

**2-Stage 학습** (v1–v4 공통. v5 부터는 Stage 1 없이 사람 GT 만으로 단일 단계 학습 — §4):
- **S1 — KD pretrain**: ORNL Co-Registered HDF5 5개 빌드. 라벨은 `slices/segmentation_results`
  (DSCNN 예측 mask) argmax hard label. Build 2-5 train / **Build 1 = 고정 val·비교 빌드**.
- **S2 — GT finetune**: DSCNN_Dataset 사람 GT (재료별 native ID → ORNL 12-class 재매핑
  `MATERIAL_TO_ORNL` → 버전별 class 재매핑). S1 ckpt 에서 decoder 만 이어받고 optimizer reset.

## 2. 실행 컨텍스트 (중요)

- **모듈 실행 시 작업 디렉터리는 항상 이 repo 의 부모 폴더** (지금은 `/home/taehoon/`) 다.
  `python -m DefSeg_AM.experiments.segmentation.v4_11cls.<module>` / `torchrun ... -m DefSeg_AM.experiments.segmentation.v3_10cls.training.train_stage1` 형태로 호출.
  패키지 이름이 repo 폴더 이름 (`DefSeg_AM`) 이라 그 부모가 import 루트여야 하기 때문 (컨테이너에서는 `/workspace` — `PYTHONPATH=/workspace`).
- **repo 의 자리 (2026-12-10 에 바뀌었다)**: 이 repo 는 `3DP_VPPM/DefSeg_AM/` 에 있다가 `/home/taehoon/DefSeg_AM/` 으로 나와 VPPM 프로젝트 (`/home/taehoon/3DP_VPPM/`) 와 형제가 됐다.
  데이터도 갈랐다 — DSCNN_Dataset 둘 (`Data/ORNL/`) 과 HBNU 의 데이터 (`Data/HBNU/`) 는 **이 repo 안** 으로 옮겨 왔고 (`.gitignore` 의 `/Data/` — git 은 추적하지 않는다), ORNL Co-Registered HDF5 는 `3DP_VPPM/ORNL_Data/` 에 남았다.
  **두 폴더의 이름은 그날 한 번 더 바뀌었다** (사용자 요청): repo 로 옮겨 올 때는 `ORNL_Data/` · `HBNU_Data/` 였고, 곧 `Data/` 하나에 모으며 `_Data` 를 뗐다 — `ORNL_Data` → `Data/ORNL`, `HBNU_Data` → `Data/HBNU`. 그 아래 구성 (`DSCNN_Dataset…`, `HBNU_Dataset_pbf-2026.11` 등) 은 그대로다.
  **형제 프로젝트의 `3DP_VPPM/ORNL_Data/` 는 이름이 그대로다** (다른 프로젝트의 폴더 — HDF5 가 거기 있다). 환경변수 `ORNL_DATA_MODE` 와 설정의 변수 이름 (`HBNU_DATA_DIR` 등) 도 그대로다.
  `Vision_GT*/` · `seung_dscnn/` 도 같은 날 `3DP_VPPM/` 에서 이 repo 로 옮겨 왔고, 지금은 `reference/` 아래에 있다 (역시 `.gitignore`. 함께 옮겨 온 `dino_clustering_seung/` 은 그날 지워졌다).
  `common/config.py` 의 `PROJECT_ROOT` 는 이제 repo root (`parents[1]` — 전에는 부모 `3DP_VPPM/` 였다) 이고, HDF5 는 `VPPM_ROOT` (기본 `../3DP_VPPM`, 환경변수 `VPPM_ROOT` 로 바꾼다) 아래에서 찾는다.
  compose 는 컨테이너의 `/workspace` 를 호스트의 `/home/taehoon/` 과 같은 구성으로 만든다: `/workspace/DefSeg_AM` (repo, rw) · 그 안의 `Data/ORNL` · `Data/HBNU` (read-only 로 덮는다) · `/workspace/3DP_VPPM/ORNL_Data` (형제 프로젝트의 HDF5, read-only).
  그 전에 쓴 기록 (figures 의 스크립트 · 로그 · PLAN 의 옛 날짜 항목) 에 나오는 `3DP_VPPM/ORNL_Data/DSCNN_Dataset…` · `3DP_VPPM/HBNU_Data` · `/workspace/ORNL_Data` · `/workspace/HBNU_Data` 는 옮기기 전의 자리다.
  고치지 않은 기록 (figures 의 스크립트 · 로그, 데이터 폴더 안의 `conversion.json` · `README.txt`, 보정 세트의 `norm.json`) 에 `3DP_VPPM/` 없이 나오는 `ORNL_Data/DSCNN_Dataset…` · `HBNU_Data/…` 도 지금의 `Data/ORNL/…` · `Data/HBNU/…` 다.
- **데이터**: Stage 1 HDF5 는 repo 밖 — 형제 프로젝트의 `../3DP_VPPM/ORNL_Data/Co-Registered In-Situ and Ex-Situ Dataset/[baseline] (Peregrine v2023-11)/`.
  Stage 2 GT 는 repo 안 — `Data/ORNL/DSCNN_Dataset/`. HDF5 키/좌표/단위가 필요하면
  baseline 디렉터리의 README.md 를 먼저 읽을 것.
- v6 용 데이터: `Data/ORNL/DSCNN_Dataset_pbf-2026.11/` (repo 안) — 위 사람 GT 125 레이어를 새 클래스 체계 (`pbf-2026.11`,
  id 0–9 · 미레이블 −1) 로 옮긴 것. DIVA 내보내기 zip 과 같은 구성이다 (`visible/{0,1}/{id}.png`, `annotations/{id}.npy`,
  `index.csv`, `classes.json`). 2026-11-17 에 `experiments/segmentation/v6_diva/data/convert_legacy.py` 로 만들었다. 다시 만들 때는 `experiments/segmentation/v6_diva/docker` 에서
  `DEFSEG_V6_PHASE=convert ORNL_DATA_MODE=rw DEFSEG_V6_EXTRA=--overwrite docker compose up --build` (CPU, 약 3분 — 이 phase 만 `Data/ORNL` 을 rw 로 마운트한다).
  폴더 안의 `README.txt` 와 `conversion.json` 에 옮긴 규칙과 레이어별 화소 수가 있다.
  기존 Incomplete Spreading 주석 45 레이어는 `experiments/segmentation/v6_diva/legacy_review.csv` 의 레이어 단위 판정에 따라 IS / PS / 미레이블로 나뉜다
  (IS 9 · PS 33 · 미레이블 3 레이어. 2026-11-17 에 Claude 가 사진을 보고 정했고, L21 · 17-4 · GP 는 사용자가 준 규칙 —
  경사면이 함께 보이면 PS, 아니면 IS — 을 따랐다. 원본이 경계선만 칠한 17-4 · GP 의 7 레이어는 선이 가두는 영역 전체를 채웠다
  (판정표의 `fill` 열). 사람의 확인 전이다 — `experiments/segmentation/v6_diva/PLAN_v6.md` §2.4).
  변환 스크립트는 이 표를 기본으로 읽는다 (쓰지 않으려면 `--no-is-review`).
- HBNU 레이블 데이터 (2026-11-27 에 왔다 — DIVA 의 첫 내보내기): `Data/HBNU/` (repo 안). `diva_labels_<시각>_<id>/` 가 내보내기 zip 을 푼 원본 (200 레이어, zip 은 지웠다),
  `HBNU_Dataset_pbf-2026.11/` 가 그것을 학습용으로 옮긴 것이다 (199 레이어 · 68 공정 · 장비 `mc_id` 2 와 41. v6 의 로더가 그대로 읽는다 — 구성이 위의 v6 용 데이터와 같다).
  옮기는 스크립트는 `python -m DefSeg_AM.experiments.segmentation.v9_staged.data.convert_diva [--overwrite]` (호스트 CPU, 16초): 두 사진과 라벨을 시계 90° 돌려 리코팅 축을 가로로 맞추고 (`np.rot90(a, -1)` — 내보내기는 세로다),
  `index.csv` 에 `recoat_axis` 를 적고, 사진을 회색조 PNG 로 바꾼다. 라벨의 크기만 사진과 다른 레이어는 빼지 않고 **라벨을 사진 크기로 늘인다** (최근접. 2026-11-27 사용자 결정 — 지금 2 장, PR-2-1377 의 42 · 110 층: 라벨 1719×1651, 사진 1648×1554.
  늘인 라벨이 사진의 부품 위에 놓이는 것을 확인했다. 가로 · 세로의 비가 10% 넘게 다르면 뺀다 — `config_v9.LABEL_RESIZE_MAX_RATIO`). 늘인 것 · 뺀 것 · 꼬리표가 붙은 것 · 공정별 화소 수는 그 폴더의 `conversion.json` 에 있다.
  **꼬리표 `no_printed` 가 붙은 레이어는 데이터셋에 넣지 않는다** (2026-11-27 사용자 결정 — "학습에서 제외". `config_v9.EXCLUDE_FLAGS`, 기록은 `conversion.json` 의 `excluded`): 지금 1 장, PR-2-1377 의 110 층 — 부품 9 개가 Printed 가 아니라 Powder 로 칠해져 있다. 그래서 내보내기 200 장 가운데 199 장이 들어 있다.
  그 밖의 꼬리표 (`index.csv` 의 `flags`) 는 레이어를 빼지 않는다: `label_resized` (42 층), `mostly_unlabeled` (PR-2-1375 의 2 층), `very_dark` (PR-2-1175 의 1108 층).
  내보내기를 받았을 때의 점검 (미리보기 시트 다섯 장 · 수치) 은 `Data/HBNU/check_2026-11-27/` 에 있다. **2026-12-10 부터 `Data/HBNU` 는 repo 안에 있고 모든 compose 가 read-only 로 덮어 마운트한다** (그 전에는 v9 · gen_photo · gen_labelmap · gen_labelmap_c8 의 compose 만 마운트했다 — v5 – v8 의 실행은 지금도 이 폴더를 읽지 않는다).
  `mc_id` 가 어느 기종인지는 내보내기에 없다 — 아직 모른다.
- HBNU 슬라이싱 이미지 (2026-12-03 에 왔다 — DIVA 의 슬라이싱 내보내기, `format: diva-slice-images`): `Data/HBNU/Slicing_Img/<zip 이름>/` (repo 안) 에 zip 을 푼 그대로 둔다 (zip 은 지웠다).
  지금 하나 — `20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm/`: STL (`20260702_downskin_4_mergedstl.stl`) 을 0.04 mm 두께로 자른 단면 367 장
  (`slices/layer_00001.png` … — 2,747 × 2,357 px, 1 px = 0.05 mm, 255 = 재료 · 0 = 빈 곳, 그림의 위가 +Y) + `index.csv` (레이어마다 높이 · 넓이) + `manifest.json` + `README.txt` (좌표 규칙).
  **이 단면은 공정 `PR-2-1363` 의 배치다** (2026-12-03 에 라벨과 맞춰 확인 — 내보내기에 적혀 있지는 않다): 단면을 시계 90° 돌리면 (`np.rot90(a, -1)` — HBNU 사진을 데이터셋으로 옮길 때와 같은 회전, 리코팅 축이 가로가 된다)
  그 공정의 라벨 115 · 130 · 159 층의 부품과 겹친다 (IoU 0.93 · 0.90 · 0.84). 레이어 번호도 그대로 맞는다 (125 층까지 큰 직사각형, 126 층부터 작은 단면).
  사진 틀 (가로 1726 · 세로 1706) 에서의 자리: 사진 화소 = 돌린 단면의 화소 × (0.6254, 0.6107) + (142.8, 40.3) — 사진 1 화소 ≈ 0.080 mm (가로) · 0.082 mm (세로).
  `PR-2-1366` · `PR-2-1367` 은 배치가 닮은 다른 빌드다 (같은 맞춤에서 겹침이 낮다). 저장소에 이 폴더를 읽는 코드는 없다 (2026-12-10 부터 컨테이너에서는 `Data/HBNU` 째로 read-only 로 보인다) —
  읽은 것은 점검 스크립트 하나 (`figures/gen_labelmap/map_s512/hbnu_slicing_2026-12-03/slicing_maps.py` — 단면 10 장으로 결함 맵을 만들어 본 것, §4 의 gen_labelmap).
- 백본 (DINOv2) 은 torch hub 캐시 (`~/.cache/torch/hub/` — 저장소 `facebookresearch_dinov2_main/` 과 `checkpoints/` 의 가중치) 에서 읽는다. compose 는 이 폴더를 컨테이너에 마운트한다.
  `common/models/model.py` 가 브랜치를 적어 부른다 (`"facebookresearch/dinov2:main"`, 2026-11-28) — 적지 않으면 torch.hub 가 캐시가 있어도 매번 github.com 에 접속해 기본 브랜치를 확인하고,
  GitHub 가 5xx 를 내면 그 자리에서 죽는다 (그날 새벽 v9 의 학습이 504 로 멈췄다). 지금은 캐시가 있으면 네트워크를 쓰지 않는다. 캐시를 지우면 처음 한 번은 GitHub 에서 받는다.
- venv: `DefSeg_AM/venv` (torch 2.9.1+cu128, `requirements.txt` 고정). 호스트·컨테이너 공용
  (컨테이너에 read-only bind mount, 이미지에 pip install 안 함).
- 형제 폴더 `../3DP_VPPM/` 은 별개 프로젝트(VPPM, `Sources/vppm`)의 루트로 자체 CLAUDE.md 가 있다 (2026-12-10 전에는 이 repo 의 부모였다).
  이 repo(DefSeg_AM)는 그쪽의 ORNL Co-Registered HDF5 만 읽고 코드는 독립이다. 거꾸로 VPPM 의 `defsegam_v4` 실험은 이 repo 의 `common/` 코드를 import 한다 (그쪽 compose 가 이 repo 를 read-only 로 마운트한다).

## 3. 실행 명령

**풀런(학습 전체)은 사용자가 직접 실행한다.** Claude 는 코드/compose 작성과
스모크 검증(`--quick`, `--max-batches 2` 등)까지만.

v2·v3·v4 는 각 `experiments/segmentation/vN_<단어>/docker/` 의 compose 로 실행 (v1 은 `experiments/segmentation/v1_12cls/scripts/run_*.sh` nohup 래퍼):

```bash
cd DefSeg_AM/experiments/segmentation/v4_11cls/docker
echo "UID_GID=$(id -u):$(id -g)" > .env          # 최초 1회 (없으면 1000:1000)

DEFSEG_V4_PHASE=build_cache docker compose up -d --build   # 라벨 캐시 (~5분)
DEFSEG_V4_PHASE=stage1      docker compose up -d --build   # 4-GPU DDP 학습
DEFSEG_V4_PHASE=stage2      docker compose up -d --build
DEFSEG_V4_PHASE=confusion   docker compose up -d --build   # Build 1 confusion/IoU
DEFSEG_V4_PHASE=infer       docker compose up -d --build   # figure 생성 (TTA+후처리)
docker compose logs -f
docker compose down

# 스모크: 1 GPU + quick
DEFSEG_V4_PHASE=stage1 NPROC=1 NVIDIA_VISIBLE_DEVICES=0 DEFSEG_V4_EXTRA=--quick \
  docker compose up -d --build
```

환경변수 이름은 버전별로 `DEFSEG_V3_PHASE`/`DEFSEG_V4_PHASE` 등으로 다르다 — 각
`experiments/segmentation/vN_<단어>/docker/README.md` 참조. phase: `build_cache | stage1 | stage2 | all | confusion | infer`.

v5 는 phase 가 다르다: `DEFSEG_V5_PHASE = cv | summarize | eval | train | confusion | infer | all` (기본값 없음 — 안 주면 사용법만 출력).
`cv` = 검증 fold (`DEFSEG_V5_FOLDS`) 학습 → native 채점 → 요약, `train` = 8 소스 전수 학습. `experiments/segmentation/v5_gtonly/docker/README.md` 참조.
`DEFSEG_V5_SOOT=spatter` 를 주면 Soot 주석을 Spatter 로 배운다 (2026-11-20 추가 — 기본 `ignore` 는 기존 v5 그대로 미레이블). v6 가 Soot 를 Spatter 로 읽으므로 두 버전을 Spatter 에서 견주려는 실행이고,
run 이름에 `-soot2sp` 가 붙는다 (`vitb14_reg_dpt_dual_sz1036_11cls_v5-soot2sp`). `inlayer` fold 를 2026-11-20 에 돌렸다.

v6 는 `DEFSEG_V6_PHASE = cv | summarize | eval | baselines | review | train | trainfit | infer | ornl_compare | convert` (기본값 없음). 첫 실험 P0 는
`DEFSEG_V6_PHASE=cv DEFSEG_V6_FOLDS=inlayer` — fold 학습 → 채점 (원본 해상도 + 1036²) → 기준선 R1–R3 → 요약. `baselines` 는 학습 없이 기준선만,
`review` 는 기존 IS 판정의 검토 시트, `convert` 는 데이터셋 재변환이다. `train` 은 125 레이어 전수 학습 (`full/last.pt`),
`trainfit` 은 그 모델을 학습에 쓴 레이어에서 채점한다 (암기 정도이지 성능이 아니다 — GPU 가 없으면 `NVIDIA_VISIBLE_DEVICES=none` 으로 CPU 에서 돈다),
`ornl_compare` 는 ORNL 5 빌드에서 무작위로 뽑은 레이어 (빌드마다 20) 에서 DSCNN · v4 · v5 · v6 예측을 나란히 그린다 (사람 GT 가 없어 점수가 아니라 모델끼리의 비교다).
`DEFSEG_V6_EXTRA=--from-preds` 를 주면 모델을 다시 돌리지 않고 저장해 둔 예측 (`preds/`) 으로 그림 · 수치만 다시 만든다 (GPU 를 쓰지 않는다, 2.5분). `experiments/segmentation/v6_diva/docker/README.md` 참조.
v7 은 `DEFSEG_V7_PHASE = cv | train | eval | summarize | compare | ornl_compare | gt_compare` (기본값 없음, compose 프로젝트 이름 `defseg-v7`). 실행은 꼬리표 (`DEFSEG_V7_VARIANT`, 기본 `N` = 합성 없는 기준선) 와
seed 로 가른다 — `DEFSEG_V7_RUNS="42:inlayer 42:loso_L21"` 처럼 seed:fold 의 목록을 주면 그 순서로 돌고, 끝난 실행은 건너뛴다 (fold 의 기본값은 판정 fold 둘 — `inlayer loso_L21`).
합성 세트는 `DEFSEG_V7_SYNTH_SET=<이름>` (`cache/genaug/sets/` 아래) 과 `N` 이 아닌 꼬리표를 함께 준다 — 합성을 넣은 주 실험은
`DEFSEG_V7_PHASE=cv DEFSEG_V7_VARIANT=W DEFSEG_V7_SYNTH_SET=w600_v1 DEFSEG_V7_RUNS="42:inlayer 42:loso_L21"` 이다 (2회, 약 4시간).
`compare` 는 실행들을 fold 마다 한 표로 모아 판정을 낸다 (GPU 불필요). `ornl_compare` 는 ORNL 무작위 레이어에서 DSCNN · v4 · v5 · v6 (같은 fold · seed 의 기준선) · v7 을 나란히 그린다 (GPU 1대, 참고용 — `experiments/segmentation/v7_aug/scripts/compare_ornl_v7.py`). `gt_compare` 는 사람 GT 의 검증 레이어에서 정답과 v4 · v5 · v6 · v7 을 나란히 그린다 (`experiments/segmentation/v7_aug/scripts/compare_gt_v7.py` — DSCNN 의 열은 없다). `experiments/segmentation/v7_aug/docker/README.md` 참조.
합성 세트는 gen_photo 의 compose 가 만들고 점검한다: `cd experiments/generators/gen_photo/docker` 에서 `GENAUG_PHASE=synth` (GPU 2 · 3 으로 600 장에 70분) · `GENAUG_PHASE=check` (K1–K6, GPU 1대 약 10분). `experiments/generators/gen_photo/docker/README.md` 참조.
v8 은 `cd experiments/segmentation/v8_norm/docker` 에서 `DEFSEG_V8_PHASE = norm | check | cv | eval | compare` (기본값 없음, compose 프로젝트 이름 `defseg-v8`). 꼬리표 (`DEFSEG_V8_VARIANT`, 기본 `B`) 가 보정의 종류이자 보정 세트를 고른다 (`B` → `b115` 밝기 맞춤, `BL` → `bl115` 밝기 맞춤 + 조명 제거, `raw` → 보정 없음 — 스모크용). `norm` = 보정 세트 만들기 (CPU, 세트 하나에 약 4분 — 셋 다 2026-11-25 에 만들어 두었다), `check` = 0단계 (GPU 1대, 3분 30초 — 기준선 모델에 밝기를 옮긴 사진 · 가짜 조명을 얹은 사진을 넣어 본다), `cv` = fold 학습 → 채점 → 비교 표. 학습의 주 실행은 `DEFSEG_V8_PHASE=cv DEFSEG_V8_VARIANT=B DEFSEG_V8_RUNS="42:inlayer 42:loso_L21"` 이다 (2회, 약 4시간, GPU 4대 — 사람 GT 만 학습한다). `compare` 는 기준선 (v7 의 `N`) 과 한 표로 모은다 (GPU 불필요). `experiments/segmentation/v8_norm/docker/README.md` 참조.
DSCNN 재구현 (`experiments/segmentation/dscnn/`, 아래 §4) 은 `cd experiments/segmentation/dscnn/docker` 에서 `DSCNN_PHASE = selftest | cv | train | eval | compare | ornl_compare` (기본값 없음, compose 프로젝트 이름 `defseg-dscnn`, **GPU 1대** — 기본 2 번).
`cv` = fold (`DSCNN_FOLDS`, 기본 `inlayer`) 학습 → 채점 (원본 해상도 + 1036²). 100 epoch (155,000 step) 에 RTX 5090 한 대로 2시간 16분이 걸렸다.
클래스 가중치는 기본이 논문의 것이고, `DSCNN_TAG=sqrtw DSCNN_EXTRA="--class-weight sqrt_inv"` 를 주면 v6 의 것으로 돈다 (두 실행을 함께 돌리려면 `docker compose -p defseg-dscnn-b` 로 프로젝트 이름을 달리 준다). `compare` 는 검증 레이어에서 정답 · DSCNN 재구현 · v4 · v5 · v6 · v7 을 나란히 그리고 표를 낸다. `ornl_compare` 는 ORNL 무작위 레이어에서 DSCNN (ORNL 이 배포한 예측) · DSCNN 재구현 · v4 · v5 · v6 · v7 을 나란히 그린다 (`experiments/segmentation/dscnn/scripts/compare_ornl.py`, 참고용 — 그림은 v7 의 비교 옆 `figures/<v7 run>/v6/cv/<fold>/ornl_random20_last_dscnn_reimpl_<꼬리표>/`). `experiments/segmentation/dscnn/docker/README.md` 참조.
v9 는 `cd experiments/segmentation/v9_staged/docker` 에서 `DEFSEG_V9_PHASE = s1data | check | train | fit` (기본값 없음, compose 프로젝트 이름 `defseg-v9`). 먼저 gen_photo 의 compose 로 그려 넣기 세트를 만든다 — `cd experiments/generators/gen_photo/docker && GENAUG_PHASE=insert docker compose up -d --build` (GPU 2 · 3 으로 2시간 40분, 학습이 아니다 — 끊기면 같은 명령을 다시 준다). 그다음 `DEFSEG_V9_PHASE=train docker compose up -d --build` 가 S1 의 데이터셋을 만들고 (CPU) 세트를 점검한 뒤 (경고만) S1 → S2 → S3 을 차례로 학습한다 (GPU 4대, 약 6시간. **S1 은 생성 데이터와 DSCNN 예측을, S2 · S3 은 사람 GT 를 학습한다**). 끝난 단계는 건너뛴다 (`DEFSEG_V9_STAGES` 로 단계를 고르고 `DEFSEG_V9_FORCE=1` 로 다시 돈다). 배포할 모델은 `checkpoints/vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S3/full/last.pt` 다. `fit` 은 그 모델을 학습에 쓴 레이어에서 채점한다 (성능이 아니다). **교차검증 — 기준선 실험** 은 `DEFSEG_V9_PHASE=cv` 다 (2026-11-29): `DEFSEG_V9_FOLDS` (기본 `0`) 의 fold 마다 `DEFSEG_V9_CONFIGS` (기본 `J S GS`) 의 구성을 학습 → 그 fold 의 검증 몫 둘 (HBNU · 기존 GT) 채점 → 비교 표 (`figures/v9_compare/sz1036/cv_compare.md`). GPU 4대, fold 0 은 약 8시간 (J 2 + S 2 + GS 4), fold 1 – 4 는 각각 약 10시간 — 세 구성 모두 사람 GT 를 학습하고, 생성 데이터를 배운 것은 GS 의 S1 (전부 학습 때의 모델을 그대로 쓴다) 뿐이다. `cv_eval` = 채점 · 표만, `compare` = 표만 (GPU 불필요), `folds` = fold 목록 확인. `experiments/segmentation/v9_staged/docker/README.md` 참조.
결함 맵 생성 모델 (`experiments/generators/gen_labelmap/`, 아래 §4) 은 `cd experiments/generators/gen_labelmap/docker` 에서 `GEN_LABELMAP_PHASE = scan | pool | train | sample` (기본값 없음, compose 프로젝트 이름 `defseg-labelmap`, 기본 GPU 2 · 3). `train` = 라벨 풀이 없으면 만들고 (CPU 30초) 30,000 step 을 학습한다 (GPU 2대로 약 1시간 반 — **사람 GT 의 라벨 맵 254 장 + ORNL 빌드의 DSCNN 예측 가운데 SE 가 나온 층 44 장을 한 풀에 섞어 학습한다** (생성 데이터는 쓰지 않는다). 사람 GT 만으로는 `GEN_LABELMAP_EXTRA="--sources legacy hbnu --run-name map_s512_gt"`. 풀런 `map_s512` 는 2026-12-02 저녁에 한 번 돌았다 — 90.7분, 사용자의 요청으로 Claude 가 띄웠다. 결과는 §4). `scan` = DSCNN 예측에서 SE 가 나온 층을 다시 고른다 (CPU 1분 반 — 목록 `experiments/generators/gen_labelmap/splits/dscnn_se_v1.json` 이 저장소에 있어 규칙을 바꿨을 때만 돌린다). 2,500 step 마다 표본 시트 (`figures/gen_labelmap/map_s512/samples/`) 와 암기 수치 (`samples.csv`) 를 낸다. `sample` = 학습된 모델로 시트를 다시 그린다 (GPU 1대, 15초). `experiments/generators/gen_labelmap/docker/README.md` 참조.
결함 맵 생성 모델의 **8 클래스판** (`experiments/generators/gen_labelmap_c8/`, 아래 §4 — 2026-12-03) 은 `cd experiments/generators/gen_labelmap_c8/docker` 에서 `GEN_LABELMAP_C8_PHASE = scan | pool | train | sample` (기본값 없음, compose 프로젝트 이름 `defseg-labelmap-c8`, 기본 GPU 2 · 3). phase 의 뜻은 `gen_labelmap` 과 같다. `train` = 30,000 step (GPU 2대로 약 1시간 반 — **`gen_labelmap` 과 같은 298 장 (사람 GT 254 + DSCNN 예측의 SE 층 44) 을 한 풀에 섞어 학습한다**. 생성 데이터는 쓰지 않는다). 라벨 풀은 2026-12-03 에 만들어 두었다 (CPU 26초). **풀런 `map_c8_s512` 은 2026-12-03 밤에 돌았다** (사용자가 띄웠다, 101분 — 결과는 §4). `sample` 에 `GEN_LABELMAP_C8_EXTRA="--guidance 4"` 를 주면 그 값으로 시트를 그린다. DSCNN 층에서 받는 결함은 `GEN_LABELMAP_C8_EXTRA="--dscnn-classes …"` 로 고른다 (기본은 Spatter 를 뺀 RS · RH · SE · OM · DB). 스모크는 `docker compose -p defseg-labelmap-c8-smoke up --build --exit-code-from defseg-am-labelmap-c8`. `gen_labelmap` 의 학습과 함께 띄우지 않는다 (둘 다 GPU 2 · 3 에 한 대당 16 GB). `experiments/generators/gen_labelmap_c8/docker/README.md` 참조.
v5 와 v6 의 compose 는 프로젝트 이름이 같아 (`docker`) `up` 할 때 orphan 컨테이너 안내가 나온다 — `--remove-orphans` 를 붙이면 상대 버전의 컨테이너와 로그가 지워지므로 붙이지 않는다.

GPU 선택 주의 (2026-11-16 확인): v3 · v4 의 compose 는 `deploy.resources.reservations.devices (count: all)` 블록 때문에
`NVIDIA_VISIBLE_DEVICES` 를 무엇으로 주든 컨테이너에 GPU 4개가 다 보이고 프로세스가 GPU 0 부터 올라간다. v5 · v6 compose 는 그 블록을 빼서
지정이 실제로 먹는다. GPU 0·1 에는 서빙 컨테이너 (`defsegam-api-v4`, `diva-sam-service`) 가 떠 있으므로 스모크는 GPU 2·3 에서 돌린다.

버전 간 비교 figure 는 repo 루트 `scripts/` 에서:
`python -m DefSeg_AM.scripts.compare_v3_v4_multi_build` 등 (역시 CWD = repo 의 부모 폴더).
**모든 버전을 한 그림에 놓는 비교 둘** (2026-11-29, 저장소 루트의 `scripts/` — DSCNN 재구현 · v4 · v5 · v6 · v7 · v8 · v9 의 열. 모델을 고르는 인자는 둘이 같다: fold 로 배운 모델은 `--fold inlayer` 의 것, v9 는 `--v9-stages S3`,
`--dscnn-tags "" sqrtw` · `--v9-stages S2 S3` 로 열을 더한다. GPU 한 대):
- `python -m DefSeg_AM.scripts.compare_gt_all [--data legacy|hbnu]` — **사람 GT 와 나란히**. `legacy` (기본) = 기존 GT 의 `inlayer` 검증 22 레이어 (40초. `experiments/segmentation/dscnn/scripts/compare_gt.py` 에 v8 · v9 의 열을 더한 것 — 같은 모델의 수치는 그쪽과 같다),
  `hbnu` = HBNU GT 199 레이어 전부 (약 6분, 40쪽). 결과는 `figures/compare_gt_all/{inlayer_val22_last, hbnu_all199_last}/{pages/, overview.png, summary.md, summary.json}`.
  **이 레이어를 학습에서 본 모델은 표에 † 로 적힌다** — legacy 는 v4 와 v9 (S3), hbnu 는 v9 (S3) 뿐이다 (나머지는 HBNU 를 배운 적이 없다).
- `python -m DefSeg_AM.scripts.compare_ornl_all` — **ORNL 빌드의 무작위 레이어** (빌드마다 4 장, 사람 GT 가 없다) 에서 ORNL 이 배포한 DSCNN 예측을 기준 열로 놓고 나란히 그린다 (`experiments/segmentation/dscnn/scripts/compare_ornl.py` 에 v8 · v9 의 열을 더한 것, 같은 레이어).
  점수가 아니라 모델끼리의 비교다 — DSCNN (ORNL) 과의 화소 일치 · 클래스별 비율 · CAD 겹침을 낸다. 결과는 `figures/compare_ornl_all/inlayer_random20_last/`.
- 입력: v8 의 열에는 밝기를 맞춘 사진을 넣는다 (legacy 는 보정 세트의 사진, hbnu · ORNL 은 장비 · 빌드마다 중앙값을 115 로 옮긴 것). DSCNN 재구현은 hbnu 에서 ū = 장비의 사진 평균, 타일 = 225 × 긴 변 / 1834 (여기서 정한 값), ORNL 에서 타일 178.

테스트/린트 설정은 현재 없다.

## 4. 버전 구조 (v1 → v6 실험 계보)

```
common/     # 모든 버전 공유: config.py(경로·ORNL 12-class·MATERIAL_TO_ORNL), models/(DefSegModel·losses),
            # data/(image_utils·DistributedWeightedSampler), training/dist_utils.py, utils/log.py
experiments/segmentation/   # ── 분할 모델: 버전 v1 – v9 와 DSCNN 재구현 `dscnn/` (2026-12-10 · 11 에 한 폴더로 묶었다 — 아래 "폴더 묶음"). 아래 아홉 항목과 이 나무 끝의 `dscnn/` 이 이 폴더 안의 것이다
  v1_12cls/   # 12-class (ORNL native), ViT-S/14, 1 GPU
  v2_8cls/    # 8-class (Recoater 통합+3종 제거), 8-fold leave-one-source-out CV, D4+cyclic+DSCNN aug
  v3_10cls/   # 10-class 복원, CV 없음(8 source 전수 train + Build 1 평가), 4-GPU DDP, 휴리스틱 후처리
  v4_11cls/   # 11-class (+Under Melting), ViT-B/14_reg, class-aware sampler, Copy-Paste aug, 후처리 2규칙
  v5_gtonly/  # 11-class (v4 와 같음) + 사람 GT 전용: Stage 1 없음, decoder 무작위 초기값에서 단일 단계 (step 기준, EMA 0.999),
            # 검증은 사람 GT 를 떼어 둔 fold (leave-one-source-out). DSCNN 예측은 학습·선정에 쓰지 않고 참고 평가에서만 읽는다
  v6_diva/    # DIVA 레이블 체계 pbf-2026.11 10-class + 사람 GT 전용 (v5 의 학습 방식 그대로). 변환해 둔 데이터셋의 라벨을 그대로 읽는다 (번호를 바꾸는 단계가 로더에 없다).
            # 2026-11-17 현재 P0 까지 구현 · 스모크 확인: Peregrine 주석만으로 학습 · 채점 · 기준선 (복사 기준선, v4 · v5 예측을 새 id 로 옮겨 채점) · 요약. P0 풀런은 2026-11-17 에 끝났다 (결함 mIoU 0.533 @ 1036² · 0.467 @ 원본 해상도, 복사 기준선 0.264).
            # 전수 학습 (`full/last.pt`, 114분) 과 ORNL 5 빌드 무작위 100 레이어 비교 (`figures/<run>/v6/full/ornl_random100_last/`) 도 2026-11-18 에 끝났다. 결과와 읽는 법은 `experiments/segmentation/v6_diva/RESULTS_v6.md` (§1 P0 · §2 전수 학습 · §3 ORNL 비교).
            # 첫 실험 P0 = inlayer (v5 inlayer fold 와 같은 22 레이어를 검증으로 — experiments/segmentation/v6_diva/splits/legacy_inlayer_v1.json). v5 와 달라진 것은 클래스 체계와 Copy-Paste 의 위치 규칙.
            # DIVA 내보내기를 읽는 쪽 (diva_export · build_cache · split) 은 내보내기가 온 뒤 P1 에서 만든다 — 아직 없다
  v7_aug/     # v6 + 학습 데이터에 "합성 레이어" 도메인 하나 (PLAN_v7.md). 합성 레이어 = gen_photo 의 생성 모델이 라벨 맵으로 그린 사진 두 장 (대상 클래스 RS · DB · SE · RH).
            # **v6 를 복사하지 않고 임포트한다** (2026-11-18 사용자 결정 — 아래 의존 규칙의 예외). v7 에 있는 것은 더하는 것뿐이다: config_v7.py, data/synth_domain.py,
            # training/train.py (v6 의 train.py 를 복사해 고친 하나뿐인 사본), scripts/compare_runs.py, docker/. 채점 · 요약은 v6 의 모듈을 --run-name 으로 부른다.
            # 2026-11-19 현재: 합성 없는 기준선 다섯 번이 끝났다 (`inlayer` seed 42 · 43 · 44 의 T 0.453 · σ 0.0042, `loso_L21` seed 42 · 43 · 44 의 T 0.173 · σ 0.0149 — `figures/v7_compare/sz1036/`).
            # 합성 세트 `cache/genaug/sets/w600_v1` (600 장) 도 그날 만들었다 (관문 K2 – K4 통과, K1 의 사용자 확인이 남았다 — PLAN_v7 의 "구현 상태"). 합성을 넣은 풀런 (꼬리표 W, seed 42) 도 그날 두 fold 에서 끝났다: T 는 두 fold 모두 기준선과 같다 (`inlayer` 0.447, `loso_L21` 0.171). `inlayer` 에서 RS 가 올랐고 (0.260 → 0.306) DB 가 내렸으며,
            # `loso_L21` 에서는 SP 가 0.196 → 0.064 로 내려가 부작용 판정이다 (PLAN_v7 의 "구현 상태 → 주 실험의 결과"). 다음 실행은 정하지 않았다.
            # 판정은 사람 GT 의 두 fold — inlayer 와 loso_L21 — 로 한다 (2026-11-19 사용자 결정, PLAN_v7 §7 의 V12. 2026-11-18 에는 inlayer 만 쓰기로 했다가 바꿨다). 그 밖의 fold 에는 합성 세트를 넣을 수 없다
            # (세트의 manifest.json 의 valid_folds 를 학습 스크립트가 확인하고 멈춘다). gen_photo 를 임포트하지 않고 합성 세트 폴더만 읽는다. run 이름은 …_10cls_v7-<꼬리표>-s<seed>, 그림은 figures/<run>/v6/… 에 쌓인다 (v6 코드가 폴더를 만든다)
  v8_norm/    # v6 + 입력 사진의 전처리 둘 — 소스 (장비) 마다 밝기를 115 로 옮기는 것 (꼬리표 B) 과 조명 얼룩을 지도로 나누는 것 (꼬리표 BL) (PLAN_v8.md). 생성 데이터는 쓰지 않는다.
            # **v6 · v7 을 임포트한다** (PLAN_v8 §7 의 D1 — 사용자의 확인 전). 학습 · 채점 코드에 변환을 끼워 넣지 않고, 보정한 사진을 **보정 세트** (`cache/v8_norm/<이름>/`) 로 저장해 두고
            # 얇은 껍데기 (`experiments/segmentation/v8_norm/training/train.py`, `experiments/segmentation/v8_norm/inference/evaluate.py`) 가 v6 설정의 `LEGACY_PBF_ROOT` 를 그 프로세스 안에서만 보정 세트로 바꾼 뒤 v7 의 학습 · v6 의 채점을 그대로 부른다.
            # 통계 (소스의 화소 중앙값, 도포 직후 사진으로 구한 2차식 조명 지도) 는 라벨 없이 구한다 (`experiments/segmentation/v8_norm/data/photo_norm.py`). 조명 지도는 안전 장치 셋 (레이어 10 장 · 크기 1% · 매끄러움 0.70) 을 지난 소스에만 쓴다 — 지금은 L21 · BJ21 뿐이다.
            # 2026-11-25 에 코드 · compose · 보정 세트 셋 (`b115` · `bl115` · `raw`) · 스모크 (보정 없는 세트 `raw` 로 돌리면 v7 의 N 실행과 loss 가 같다) · 0단계 (학습 없는 민감도 점검) 를 끝냈고, 2026-11-26 에 `B` 의 풀런 (seed 42, 두 fold) 이 끝났다.
            # 0단계의 결과 (`figures/v8_check/sz1036_s42/`, PLAN_v8 §9.3): `loso_L21` 은 밝기를 −40 … +60 단계 옮겨도 결함 mIoU 가 0.157 – 0.177 (seed 의 흔들림 안) — L21 의 낮은 점수는 밝기 탓이 아니다.
            # `inlayer` 는 밝게 하면 +0.018 까지 오르지만 거의 OM 한 클래스다. 가짜 조명은 최대 − 최소 10% 까지 점수를 움직이지 않는다 — 미리 정한 규칙대로 `BL` 은 돌리지 않았다.
            # **`B` 의 결과 (PLAN_v8 §9.5, `figures/v8_compare/sz1036/`): 밝기를 맞춰도 오르지 않았다** — 결함 mIoU `inlayer` 0.467 → 0.477 (문턱 0.487 아래), `loso_L21` 0.169 → 0.161 (문턱 안).
            # `inlayer` 에서는 OM 이 오르고 (0.181 → 0.348) DB 가 내렸다 (0.466 → 0.379 — BJ21 에서 PS 와 헷갈린다. 부작용 판정). 1036² 에서는 차이가 없다. seed 43 은 돌리지 않았다 — 다음은 정하지 않았다 (권한 것은 여기서 멈추는 것)
  v9_staged/  # (PLAN_v9.md, 2026-11-27 — 사용자가 조건 여섯을 주었다) 세 단계를 이어 학습한다: S1 생성 세트 (ORNL B2 – B5 의 진짜 사진에 소수 클래스 SE · DB · RH 만 그려 넣고,
            # 나머지 화소는 **ORNL 이 배포한 DSCNN 예측으로 라벨** 한다) → S2 기존 사람 GT → S3 HBNU 사람 GT (맨 마지막). 클래스 체계는 v6 와 같다 (`pbf-2026.11` = 정상 2 + 결함 8).
            # **S1 은 "DSCNN 예측은 학습에 쓰지 않는다" 는 v5 – v8 의 원칙을 사용자의 결정으로 뒤집는다** — S1 에서만이고, B1 은 비교용으로 학습에서 뺀다.
            # **사람 GT 는 둘 다 전부 학습에 쓰고, 떼어 두는 시험 몫 없이 교차검증으로 잰다** (2026-11-27 사용자 결정): HBNU 199 레이어는 공정 단위 5-fold (`splits/hbnu_cv5_v1.json` — 검증 43 · 42 · 39 · 38 · 37 레이어),
            # 기존 GT 125 레이어는 v6 의 소스 안 5-fold (`inlayer` · `inlayer_k0` – `k3`, 125 레이어를 겹치지 않게 나눈다). v9 의 fold f 는 두 데이터의 fold f 를 함께 뗀다 (`config_v9.LEGACY_CV_FOLDS`). fold 0 의 기존 GT 쪽이 v6 – v8 기준선의 22 레이어다.
            # 비용: fold 하나에 세 구성 (J · S · GS) 10시간, 다섯 fold 50시간 (GPU 4대). 권고는 fold 0 부터 (PLAN_v9 §6.2, D13). 고른 구성을 199 + 125 레이어 전부로 다시 학습한 것이 최종 모델이다 — 그 모델에는 자기 점수가 없다 (§6.3).
            # HBNU 는 생성 (모양 · 생성 모델) 에 쓰지 않는다 — 그래서 S1 은 fold 와 무관하게 한 번만 학습한다.
            # **2026-11-27 밤 — 전부 학습 (배포할 모델) 을 돌릴 수 있게 구현했다** (사용자 결정: 시간이 없어 사람 GT 를 전부 학습한 모델을 먼저 만들고, 기준선 · 교차검증은 나중에 따로).
            # 구성은 GS (S1 → S2 → S3) 다. S1 = 그려 넣기 세트 `ins_v1` 2,523 장 + DSCNN 라벨, S2 = 기존 GT 125 레이어, S3 = HBNU 199 레이어. 단계마다 10,000 step, 앞 단계의 `full/last.pt` 가 다음 단계의 출발 가중치다.
            # 학습 · 채점은 **v7 · v6 의 코드를 그대로 부르는 얇은 껍데기** 다 (v8 과 같은 방식): `training/train.py` 가 v6 설정의 `LEGACY_PBF_ROOT` 를 그 단계의 데이터셋으로 바꾸고,
            # v7 의 학습이 모델을 만드는 자리에 "만든 뒤 앞 단계의 가중치를 읽어 넣는" 함수를 끼운다. `data/dscnn_rest.py` 가 S1 의 데이터셋 (`cache/v9_s1/<세트>__dscnn/`) 을 만든다.
            # 그 밖의 코드: `config_v9.py`, `data/{convert_diva, split_hbnu, stage_data}.py`, `inference/evaluate.py` (채점 껍데기), `scripts/check_insert_set.py` (세트 점검 I2 · I3), `docker/`.
            # 스모크까지 확인했다 (세 단계가 이어진다 · 출발 가중치가 앞 단계의 것과 같다 — `experiments/segmentation/v9_staged/docker/README.md`). **2026-11-28 새벽 — 세트 `ins_v1` 을 만들었다** (사용자가 GPU 4대로 띄웠다, 72분. 2,523 장 · 창 28,598 개 · 다시 그린 화소 5.2%) **· S1 의 데이터셋과 세트 점검도 끝났다**
            # (I4 네 빌드 모두 0.99 이상. I2 — 기준선 모델이 넣은 결함을 그 클래스로 읽는 비율 — RH 0.84 · SE 0.81 · DB 0.77, 기준 0.60 에 못 미친 것은 B4 의 DB 0.50 하나. I3 — 빈 그리기를 결함이라 부르는 비율 2.11%, 그리기 전 2.73% — 오르지 않았다. `figures/v9_checks/ins_v1/insert_check.md`).
            # **세 단계 학습의 풀런은 2026-11-28 아침에 끝났다** (03:45 – 09:30, 단계마다 114분. 첫 시도 03:31 은 GitHub 의 504 로 백본을 읽다가 멈췄다 — §2 의 백본 항목).
            # 2026-11-29 에 단계별 모델을 두 사람 GT 에서 채점했다 (`experiments/segmentation/v9_staged/docker/README.md` 의 "풀런"). 결함 mIoU, 원본 해상도: **S3 (배포할 모델) 은 HBNU 0.824 — 학습한 레이어라 성능이 아니다 — 이고 기존 GT 0.153 이다 (S2 뒤에는 0.809 — S3 을 거치며 기존 GT 를 거의 잊었다. 사실상 HBNU 장비의 모델이다).**
            # HBNU 를 보지 않은 모델은 HBNU 에서 0.10 이다 (S2 0.101 · S1 없는 v6 전수 0.106 — S1 의 효과는 보이지 않는다. S1 만으로는 0.060). 채점 결과는 `figures/<run>/v6/full/{fit-hbnu, fit-legacy, unseen-hbnu, nogt-legacy}_{native,resized}_last/`, 로그는 `logs/v9/`.
            # **2026-11-29 — 교차검증 (기준선 실험) 을 구현했다** (사용자 요청). 구성 셋: J (두 사람 GT 를 섞어 한 번에) · S (S2 → S3) · GS (S1 → S2 → S3). `config_v9.CONFIGS` 가 구성마다의 단계 순서를 갖는다.
            # fold k 는 `splits/cv5_v1/{legacy,hbnu,joint}_f<k>.json` 의 검증 목록을 뗀다 (`data/fold_lists.py` — v6 의 다섯 fold 와 `hbnu_cv5_v1.json` 을 v6 의 로더가 읽는 형식으로 옮겨 적은 것). 학습 껍데기 (`training/train.py --fold k`) 가 그 목록을 v6 의 fold 표에 `f<k>` 로 올리고 v7 의 학습을 부른다 — 실행은 `checkpoints/<run>/cv/f<k>/`.
            # J 는 v7 의 학습이 표본을 나열하는 함수를 "두 폴더를 이어 붙인 것" 으로 바꿔 넣는다 (HBNU 의 도메인 = `diva` — v6 의 두 도메인 추출 규칙이 그대로 걸린다). 구성 S 의 fold 0 의 S2 는 v6 의 `inlayer` 모델로 가는 링크다 (`--reuse`, 같은 학습).
            # 채점은 `inference/evaluate_cv.py` (v6 의 채점 함수 · 표본만 fold 목록에서), 표와 판정은 `scripts/compare_runs.py` (fold 를 합친 값 · 0.02 문턱 · 6 클래스 · 부작용). compose 스모크까지 확인했다. **풀런은 아직 돌지 않았다** — fold 0 부터 사용자가 띄운다.
            # 미리 채점한 것 (fold 0, 원본 해상도): S 의 S2 (= v6 `inlayer`) 가 기존 GT 0.467 (v6 의 값 그대로) · HBNU 0.10, GS 의 S1 이 기존 GT 0.04 · HBNU 0.05.
            # **2026-11-30 — fold 0 의 교차검증이 끝났다** (사용자가 띄웠다, 8시간 15분. `figures/v9_compare/sz1036/cv_compare.md`, 읽는 법은 `experiments/segmentation/v9_staged/docker/README.md` 의 "fold 0 의 결과"). 결함 mIoU · 원본 해상도 · 본 적 없는 레이어:
            # **HBNU 검증 43 레이어 — J 0.218 · S 0.179 · GS 0.181. 기존 GT 검증 22 레이어 — J 0.471 · S 0.092 · GS 0.139.** 잠정 판정 (fold 하나 · seed 하나): 생성 단계의 효과 없음 (GS − S = +0.002),
            # 섞어 학습 (J) 이 나눠 학습보다 HBNU 에서 높고 (+0.039 — IS · PS · SE) 기존 GT 도 지킨다 (v6 의 0.467 과 같다). **HBNU 의 본 적 없는 공정에서는 어느 구성이든 0.2 안팎이다 — 전부 학습한 모델 (GS) 의 0.824 는 성능이 아니었고, 그 구성의 본 적 없는 레이어 점수는 0.181 이다.**
            # S3 학습 중의 HBNU 검증 점수는 1,000 step 에 닿은 0.18 에서 오르지 않았다. 권한 것: J 로 전부 학습한 모델을 배포용으로 만든다 (`DEFSEG_V9_PHASE=train DEFSEG_V9_VARIANT=J DEFSEG_V9_STAGES=J`, 2시간 — 스모크 확인, 아직 돌지 않았다), J 만 fold 1 – 4 를 돌아 199 레이어 전부의 점수를 낸다 (8시간). 사용자의 답 전이다.
            # **2026-12-01 — 생성 데이터를 사람 GT 와 섞는 구성 둘을 더했다** (사용자 제안: "생성 데이터와 GT 를 모두 섞어서 학습해보는 건 어떨까"). `JGU` · `JGD` = J 에 그려 넣기 세트를 v7 의 합성 도메인으로 더 섞는다 (몫 0.3, 단계는 J 하나).
            # JGU 는 세트의 라벨 가운데 넣은 자리만 (`cache/v9_s1/ins_v1__none/` — 라벨이 2,000 화소에 못 미치는 951 장을 뺀 1,572 장), JGD 는 나머지 화소를 DSCNN 라벨로 채운 것 (`…__dscnn/`, S1 의 데이터셋) 을 쓴다.
            # `DEFSEG_V9_PHASE=cv DEFSEG_V9_CONFIGS="JGU"` (fold 0, 약 2시간) — fold 0 의 J 와 견준다. compose 스모크 확인, **풀런은 아직 돌지 않았다**. 스모크에서 "라벨 없는 장만 모인 배치의 loss 가 nan" 을 잡아 `dscnn_rest --rest none` 이 그런 장을 빼게 했다 (`config_v9.S1_MIN_LABELED_PX`).
            # 내 예상은 "효과가 작을 것" 이다 (v7 의 W 와 v9 의 GS 가 둘 다 그대로였고, 세트의 배경이 ORNL 장비라 HBNU 의 공정 다양성을 늘리지 않는다) — 권한 것은 JGU 하나.
            # **아직 없는 것**: fold 1 – 4, J 의 전부 학습, JGU · JGD 의 풀런, GS-U.
experiments/generators/ # ── 생성 모델 셋 (2026-12-10 · 11 에 한 폴더로 묶었다). 아래 세 항목은 이 폴더 안의 것이다
  gen_photo/  # (**옛 이름 `genaug/`** — 2026-12-01 에 바꿨다. 아래의 `experiments/generators/gen_labelmap/` 과 헷갈리지 않게, 사용자 요청) **결함 맵 → 사진 두 장** 을 그리는 생성 모델.
            # 버전이 아니다 — 결함 인페인팅 확산 모델로 학습 데이터를 늘리는 실험 (PLAN_GENAUG.md). 의존은 common 뿐, 새 패키지 없음 (torch 만).
            # **바뀐 것은 폴더 이름과 그것을 가리키는 모듈 · 경로뿐이다** — `python -m DefSeg_AM.experiments.generators.gen_photo.…`, `cd experiments/generators/gen_photo/docker`.
            # **그대로 `genaug` 인 것**: 산출물 폴더 (`cache/genaug/sets/`, `checkpoints/genaug/`, `figures/genaug/`), 환경변수 (`GENAUG_PHASE` · `GENAUG_EXTRA`), compose 의 프로젝트 · 서비스 · 이미지 이름 (`defseg-genaug`),
            # 폴더 안의 파일 이름 (`config_genaug.py`, `PLAN_GENAUG.md`), 로그의 머리말 `[genaug]`. v7 의 코드 (`experiments/segmentation/v7_aug/*.py` · compose) 의 주석에 남은 "genaug" 도 고치지 않았다 (v7 의 코드는 건드리지 않는다).
            # 2026-11-18 현재 생성 모델의 풀런까지 끝났다 (`checkpoints/genaug/fill_w256/`, 100,000 step). 결과 점검은 `figures/genaug/fill_w256/check_2026-11-18/` (저장소 코드가 아닌 스크립트로 한 것).
            # 합성 세트를 만드는 단계 (`synth/` — 라벨 맵 규칙 · 레이어 그리기 · 세트 저장) 와 점검 (`checks/{synth_sheet, seam, recognition, probe}.py`) 은 2026-11-19 에 만들었다 (GENAUG_PHASE=synth · check).
            # 방식은 "라벨 맵 → 레이어" 다 (experiments/segmentation/v7_aug/PLAN_v7.md §2): ORNL B3 · B4 · B5 의 CAD 배치 위에 RS · RH · SE · DB 를 규칙대로 얹고, 사진의 바깥 5% 만 진짜로 둔 채 안쪽을 그린다. 분할 모델 실험은 v7 계획으로 옮겼다.
            # 사람 GT 가운데 splits/holdout_v1.json 의 38 레이어 (inlayer 검증 22 + L21 20) 는 읽지 않는다. compose 는 experiments/generators/gen_photo/docker (GENAUG_PHASE, 기본 GPU 2 · 3)
            # **2026-12-01 — 생성 모델의 학습에 HBNU 를 넣을 수 있게 했다** (사용자 결정: 그려 넣기 세트의 표본을 보고 "생성이 이상하다 — HBNU 까지 넣어 생성 모델을 재학습하고 싶다". 그 전까지는 HBNU 를 생성에 쓰지 않기로 했었다).
            # `--holdout` 의 종류가 읽는 출처도 정한다 (`config_genaug.HOLDOUT_SPECS`): `hbnu_f0` = 기존 GT 87 + HBNU 156 레이어 (v9 의 fold 0 검증 43 레이어를 뺀다 — `splits/holdout_v2.json`), `hbnu_all` = 기존 GT 87 + HBNU 199 전부.
            # 결함 객체는 SE 314 → 1,415 · SP 1,304 → 2,980 · OM 70 → 535 · RS 192 → 1,089 · IS 8 → 144 로 늘고, RH (3,984 → 3,991) 와 DB (428 → 444) 는 거의 그대로다 (HBNU 에 적다).
            # 재학습 명령: `cd experiments/generators/gen_photo/docker && GENAUG_PHASE=train GENAUG_EXTRA="--holdout hbnu_f0 --run-name fill_w256_hbnu" docker compose up -d --build` (GPU 2 · 3, 100,000 step, 약 8시간). gen_photo 의 compose 도 이제 `Data/HBNU` 를 마운트한다.
            # 같은 날 사용자가 "HBNU GT 뿐만 아니라 ORNL GT 도 전부 학습하고 싶다" 고 해서 **`gt_all` = 기존 GT 125 + HBNU 199 = 324 레이어, 아무것도 빼지 않는 종류** 를 더했다:
            # `GENAUG_EXTRA="--holdout gt_all --run-name fill_w256_gtall"` (약 8시간). **배포만을 위한 생성 모델이다** — 모든 검증 레이어를 보므로 이 모델이 그린 데이터는 어느 판정 fold 에도 넣을 수 없다
            # (`config_genaug.VALID_FOLDS["gt_all"] = []`. v9 의 학습 껍데기도 그런 세트를 fold 실행에 섞으려 하면 멈춘다 — `config_v9.GEN_HOLDOUT_SEES_ALL_HBNU`). 결함 객체: SE 1,865 · SP 5,807 · OM 707 · RS 1,506 · IS 204 · RH 5,614 · DB 747.
            # compose 스모크 확인, **풀런은 아직 돌지 않았다**. 기존 모델 `fill_w256` 과 세트 `ins_v1` 은 그대로 있다. 새 모델로 세트를 다시 만드는 것 · 배경을 HBNU 사진으로 할지 · 모양을 자르는 법은 정하지 않았다.
            # 그려 넣기 세트의 표본 시트 (I1): `python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.insert_sheet` → `figures/v9_checks/ins_v1/samples/` (2026-12-01).
            # **2026-12-03 — 가장자리까지 그리는 모델로 다시 만들기로 했다** (사용자 결정: "가장자리 바깥 5% 없애는 로직 지우고 다시 gen_photo 모델을 만들어야"). `fill_w256` 은 레이어를 그릴 때 진짜 사진의 가장자리 5% 를 받아 안쪽만 그린다 —
            # 라벨 맵에 "어느 장비인가" 가 없어 그 화소가 밝기의 기준이었다. 그래서 진짜 사진이 없는 배치 (슬라이싱 단면) 는 그릴 수 없고, 본 적 없는 HBNU 의 가장자리를 줘도 밝기를 못 따라간다.
            # 바꾼 것 셋 (풀런은 그날 밤에 돌았다 — 이 묶음의 끝): ① 학습 인자 `--cond` = **장비 · 밝기 입력** (장비 = 이름표 — 기존 GT 의 소스 8 · `hbnu_mc2` · `hbnu_mc41` · `ornl_B3 – B5`, 표는 ckpt 의 `config["sources"]`.
            # 밝기 = 레이어의 사진 두 장의 화소 중앙값 — 같은 장비 안에서도 공정마다 다르다 (HBNU 장비 2 번: 11 – 98). 둘 다 10% 는 "모름" 으로 학습한다), ② `--edge-frac` (기본 0) — 주석 없는 ORNL 창을 바깥 5% 에 놓지 않던 규칙을 없앴다
            # (그 띠의 정상 라벨은 "모름" 으로 둔다. **사람 GT 의 창에는 처음부터 그 규칙이 없었다** — 설정의 옛 주석만 보고 "가장자리를 배운 적이 없다" 고 하면 틀린다), ③ `gen_photo.synth.layer.draw_layers(frame=False, source=…, bright=…)` — 진짜 화소 없이 1036² 전체를 그린다 (창 36 개).
            # 풀런 명령: `cd experiments/generators/gen_photo/docker && GENAUG_PHASE=train GENAUG_EXTRA="--holdout gt_all --cond --run-name fill_w256_cond_gtall" docker compose up -d --build` (GPU 2 · 3, 100,000 step, 약 8시간 — 사람 GT 324 레이어의 사진을 학습한다. 배포만을 위한 모델).
            # `--cond` 없는 모델과 옛 방식 (`frame=True` — 기본값) 은 그대로다: 고친 코드로 `fill_w256` 을 다시 그린 20 장이 고치기 전과 화소 하나 다르지 않다. `synth` · `insert` phase 는 아직 옛 방식이다. 자세한 것은 `experiments/generators/gen_photo/docker/README.md` 의 "가장자리까지 그리는 모델".
            # **풀런 `fill_w256_cond_gtall`** (2026-12-03 22:33 – 2026-12-04 07:08, 사용자가 띄웠다 — 100,000 step · GPU 2 · 3 · 515분. 모델 `checkpoints/genaug/fill_w256_cond_gtall/last.pt`, 로그 `logs/genaug/train_fill_w256_cond_gtall_2026-12-03.log`. 장비 표 13 개 —
            # 순번은 0 `hbnu_mc2` · 1 `hbnu_mc41` · 2 `v2021_BJ` · 3 `v2021_LPBF` · 4 `v2022_17-4PH` · 5 `v2022_BJ_H13` · 6 `v2022_GammaPrint` · 7 `v2022_Inc718_1` · 8 `v2022_Inc718_2` · 9 `v2022_Maraging` · 10 – 12 `ornl_B3 – B5`).
            # 2026-12-04 에 진짜 화소 없이 (`frame=False`) 레이어 24 장을 그려 진짜 사진과 견줬다 (`figures/genaug/fill_w256_cond_gtall/noframe_check_2026-12-04/summary.md` — 시트 · 수치 · 스크립트. **사람 GT 는 전부 학습에서 본 것이라 성능이 아니다**):
            # **판 전체가 그려지고 장비마다 그 장비의 사진처럼 나온다** (v2021_LPBF · 17-4PH · GammaPrint · Inc718 · ORNL 은 진짜와 비슷하다). HBNU 의 슬라이싱 단면도 그려진다.
            # **밝기 입력은 따르지만 100 안팎으로 끌린다** — 어두운 HBNU 공정의 분말 38 → 50 – 54 (+10 – 16), Maraging 54 → 69, 17-4PH 159 → 144. guidance 와 무관하다.
            # **HBNU 의 부품이 진짜의 두 배쯤 밝다** (PR-2-1363: 진짜 58 – 68 · 그린 것 107 – 140) — **절반은 guidance 2 탓이다**: guidance 1 로 그리면 87 – 88 이고 결이 살아난다 (밝은 공정 PR-2-570 은 146 → 149 로 맞는다. 어두운 공정은 여전히 밝다).
            # guidance 는 라벨 맵에만 걸리고, 기본값 2 는 둘레에 진짜 화소가 있는 그리기에 맞춘 값이다. `v2022_BJ_H13` (학습 7 레이어) 은 부품이 뒤집힌다 (진짜는 분말보다 어둡고 그린 것은 밝다).
            # 분말의 결은 진짜의 0.5 – 0.65 배 · 창을 이은 자리의 네모난 얼룩은 그대로다. 그리는 시간은 GPU 한 대로 장당 20초 (guidance 1 이면 11초).
            # 재지 않은 것: 결함의 모양 (분할 모델이 그 클래스로 읽는가), 밝기 입력을 낮춰 주는 보정, guidance 1 에서의 결함의 선명도. 세트를 만드는 코드 (`synth` · `insert` 를 새 방식으로) 는 아직 없다.
  gen_labelmap/  # (2026-12-02 — **풀런까지 끝났다. 맵 세트를 저장하는 단계는 아직 없다**. `PLAN_LABELMAP.md`) **부품 배치 → 결함 맵 (라벨 맵)** 을 만드는 생성 모델. 사용자의 제안이다: 지금은 결함의 자리 · 모양을 규칙으로 임의로 놓아
            # 생성 데이터가 어색하다 → 라벨 맵 자체를 사람 GT 에서 배운 모델이 만들게 한다. 버전이 아니다. 의존은 `common` 뿐 (v1 – v9 · `gen_photo` 를 임포트하지 않는다 — U-Net · 확산 코드는 `gen_photo` 의 것을 복사해 고쳤다).
            # **사용자가 정한 것 (2026-12-02)**: 학습 자료 = **사람 GT 의 라벨 맵, HBNU · ORNL 모두** (사진 · DSCNN 예측 · 생성 데이터는 읽지 않는다), **부품 배치는 라벨에서 뽑는다** (사람 GT 에 CAD 가 없다),
            # **만드는 맵의 클래스는 넷 — 정상 둘 (Powder · Printed) + 결함은 Super-Elevation 과 Recoater Streaking 만**, 검증용을 조금 빼 둔다, 장비 조건은 주지 않는다, 맵은 사실적으로 (스위치를 자료의 빈도대로 — Claude 가 읽은 뜻), 512², 맵을 만들 부품 배치는 ORNL 의 CAD 먼저.
            # (학습 자료는 한 번 바뀌었다 — 처음 고른 "ORNL 5 빌드의 CAD + DSCNN 예측" 은 그 라벨 15,825 층에 결함이 사실상 Spatter 3.93% 와 RS 1.10% 뿐이고 SE 가 6 층뿐이라는 집계를 보고 접었다.)
            # **같은 날 오후 — DSCNN 예측 가운데 SE 가 나온 층만은 더했다** (사용자 결정: "ORNL 의 DSCNN 예측 데이터 중에서도 SuperElevation 이 나온 이미지들만 골라서 학습하도록 추가 · 데이터는 섞어서 학습").
            # `data/dscnn_se.py` 가 B2 – B5 의 HDF5 14,007 층을 훑어 (CPU 78초) SE 가 30 화소 이상 (1036² 환산) 이고 그 절반 이상이 CAD 의 부품 위인 층을 고른다 → **44 층** (B2 28 · B3 6 · B4 6 · B5 4, 목록 `splits/dscnn_se_v1.json`.
            # 판의 모서리를 SE 라 한 초반 층 6 개는 뺐다. B1 은 비교용 빌드라 훑지 않는다 — B1 의 SE 는 2 화소뿐이다). 이 층의 부품 배치는 라벨이 아니라 **CAD** (`slices/part_ids > 0`) 다 (Claude 가 정했다), RS · SE 는 DSCNN 의 것 그대로.
            # **SE 가 큰 층은 넷뿐이다** (B5 의 659 · 660 · 1038 층 — 부품 전체가 SE, B3 의 7 층). 나머지 40 층은 부품 모서리의 작은 점 (30 – 177 화소, 사람 GT 의 SE 는 한 장에 중앙값 800 – 2,500 화소). 38 층에는 DSCNN 의 RS (판을 가로지르는 가는 줄) 도 있어 함께 학습된다.
            # 학습은 세 출처 298 장 (기존 GT 99 · HBNU 155 · DSCNN 44) 을 한 풀에 넣고 묶음마다 무작위로 뽑는다 (`--sources` 로 출처를 고른다). **맵을 만들 때의 스위치 빈도표는 사람 GT 의 레이어로만 센다** (DSCNN 층은 SE 로 고른 것이라 넣으면 SE 의 빈도가 부풀려진다).
            # 층을 고르며 본 그림은 `figures/gen_labelmap/dscnn_se_2026-12-02/`. compose 스모크 (GPU 두 대 · `sample`) 를 다시 통과했다. **gen_labelmap 이 DSCNN 예측을 읽는 곳은 `data/dscnn_se.py` 하나다.**
            # **계획의 범위는 결함 맵 모델을 만드는 데까지다** ("gen_photo 내용은 나중에") — 만든 맵으로 사진을 그리는 일과 분할 모델의 실험은 계획에 없다.
            # 구조: diffusion (1,000 단계 cosine · v-prediction, DDIM 50 단계 · guidance 2.0), 레이어 전체를 512² 로, 출력 3 채널 (결함 없음 · RS · SE — Powder · Printed 는 부품 배치에서 그대로), 조건 = 그림 4 채널 (부품 배치 · 라벨 있음 · 좌표 둘) + 스위치 둘 (RS · SE 를 넣을까). U-Net 2,090 만 파라미터.
            # 자료: 라벨 풀 `cache/gen_labelmap/pool/pool_v2_s512.{npz,json}` (두 GT 324 장 가운데 라벨이 절반도 안 되는 5 장을 뺀 319 장 + DSCNN 예측의 SE 층 44 장 = 363 장을 512² 의 넓이 비율 그림으로 — `data/label_pool.py`, CPU 30초). 학습 298 장 (기존 GT 99 + HBNU 155 + DSCNN 44), 뺀 것 65 장 = v9 의 fold 0 의 검증 몫 (`splits/holdout_f0_v1.json` — 사람 GT 만).
            # 부품 자리의 규칙: `Printed ∪ SE ∪ OM` + 분말이 5% 미만인 구멍 + 부품을 가로지르는 RS 화소 (위 · 아래 12 px 안에 부품). **구멍을 다 메우면 안 된다** (속이 빈 단면이 많다). 다른 결함 (IS · PS · RH · SP · OM · DB) 은 "결함 없음" 으로 읽는다. 줄일 때의 문턱은 넓이 비율 0.35.
            # 손실은 가중 없는 제곱 오차다 — 결함 칸에 10 배를 줬더니 3,000 step 시험에서 결함이 굵게 번져서 뺐다 (`config_labelmap.DEFECT_LOSS_WEIGHT = 0`).
            # 스모크 (GPU 한 대 · 두 대, `sample`) 통과. 실제 크기에서 GPU 한 대 6.1 step/s · 15.3 GB → 30,000 step 은 GPU 2대로 약 1시간 반. 3,000 step 시험의 시트 (`figures/gen_labelmap/map_s512_probe_w0/samples/`) 에서는 RS 가 짧은 가로 토막 · SE 가 작은 조각이고 판을 가로지르는 긴 줄은 아직 없다 (이 시험은 사람 GT 254 장만으로 돌린 것이다 — DSCNN 층을 더한 뒤에는 스모크만 했다).
            # **2026-12-02 저녁 — 풀런 `map_s512` 이 끝났다** (298 장 · 30,000 step · GPU 2 · 3 · 90.7분. 사용자가 "너가 실행해줘" 라 해서 Claude 가 띄웠다 — 그때 한 번의 허락이다). 모델 `checkpoints/gen_labelmap/map_s512/last.pt`, 로그 `logs/gen_labelmap/train_map_s512_2026-12-02.log`.
            # 암기는 없다 (가장 닮은 학습 맵과의 겹침 평균 0.28 · 최대 0.51). RS 가 판을 가로지르는 가는 줄로 나오고 SE 는 부품 위에 놓인다 (99.5%).
            # **그런데 기본 설정 (EMA 사본 · guidance 2) 은 결함을 진짜의 1/5 쯤만 그린다** — 뺀 65 레이어의 배치 · 스위치로 맵을 만들어 칸 수를 견주면 SE 0.16 배 · RS 0.24 배, 긴 RS 줄이 있는 맵 0.32 (진짜 0.89).
            # guidance 를 올리면 는다 (EMA 사본: 8 → SE 0.57 · RS 0.41, 12 → 0.87 · 0.51, 16 → 1.16 · 0.63. 12 부터 끈 결함이 나오지 않는다). 학습용 가중치는 guidance 2 에서 SE 0.91 · RS 0.65 인데 끈 결함을 36 – 50% 의 맵에 그린다 (`sample` phase 의 `--weights train` 으로 그려 볼 수 있다).
            # 10,000 step 의 EMA 사본은 거꾸로 진짜의 두 배를 그리고 스위치를 듣지 않는다 — **얼마나 그리는가가 사본마다 다르다** (까닭은 확인하지 못했다). 수치 · 스크립트: `figures/gen_labelmap/map_s512/held_check_2026-12-02/summary.md`, 그림: `figures/gen_labelmap/map_s512/samples/`.
            # DSCNN 예측의 층을 더한 것의 효과는 알 수 없다 (사람 GT 만으로 돌린 실행 `map_s512_gt` 이 없다). 맵을 만들 때의 guidance 는 정해지지 않았다 (사용자의 답 전).
            # 2026-12-03 — guidance 1 – 16 을 같은 배치 · 같은 잡음으로 나란히 그린 시트 (`figures/gen_labelmap/map_s512/guidance_sheets_2026-12-03/`, 배치 12 개): 위의 "양" 은 합친 값이고 배치마다 고르지 않다 —
            # 어떤 배치는 진짜의 8 배를 그리고 (guidance 12) 어떤 배치는 어느 값에서도 거의 그리지 않는다. SE 는 부품 한두 개에만 놓이고 굵은 RS 띠는 나오지 않는다. **guidance 를 올리는 것만으로는 풀리지 않는다.**
            # 같은 날 — **HBNU 의 슬라이싱 단면 (§2) 10 장을 부품 배치로 넣어 맵 40 장을 만들어 봤다** (사용자 요청. `figures/gen_labelmap/map_s512/hbnu_slicing_2026-12-03/` — 시트 두 장 · 1036² 의 라벨 맵 `label_maps_1036.npz` · `maps/` · `maps.json` · 스크립트. RS · SE 를 둘 다 켜고 guidance 8 · 12, 처음 잡음 둘).
            # 베끼지 않는다 (가장 닮은 학습 맵과의 겹침 평균 0.28 · 최대 0.51 — 같은 배치인 PR-2-1363 의 학습 레이어를 닮은 것이 아니다), SE 는 부품 위 (99.6%). 같은 빌드의 진짜 라벨 (115 · 130 · 159 층) 과 견주면
            # RS 는 진짜의 0.2 – 0.6 배이고 (130 · 159 층의 진짜는 판을 가로지르는 줄이 9 – 20 개, 만든 맵은 1 – 4 개), SE 는 양은 비슷한데 놓이는 자리가 다르다 — 진짜는 **모든 부품의 같은 쪽 모서리** 에 있고 만든 맵은 몇 개의 부품에 제각각 (부품을 통째로 칠하기도 한다).
            # 이어서 **그 라벨 맵 10 장을 사진 생성 모델 (`gen_photo` 의 `fill_w256`) 에 넣어 사진을 그려 봤다** (사용자 요청. 같은 폴더의 `slicing_photos.py` · `photo_sheet_{ornl,hbnu}_*.png` · `photos_fill_w256/` · `photos.json`. `gen_photo.synth.layer.draw_layers` 를 기본 설정으로 — GPU 한 대로 10 장에 139초).
            # 진짜 사진의 가장자리 5% 를 ORNL B3 의 것으로 주면 ORNL 사진처럼 나온다 (분말의 밝기 104 · 진짜 102, SE 는 도포 뒤 사진의 밝은 조각 · RS 는 가는 어두운 줄. 부품의 밝기가 층마다 뒤집히고 네모난 얼룩이 보이는 층이 있다).
            # **HBNU PR-2-1363 의 가장자리를 주면 HBNU 사진처럼 나오지 않는다** (안쪽 분말 60 – 86 · 진짜 39, 부품을 어둡게 그린다 — 진짜는 밝다). `fill_w256` 이 HBNU 를 배운 적이 없어서다 — HBNU 의 사진을 그리려면 위 `gen_photo` 의 재학습 (`--holdout hbnu_f0 | gt_all`, 아직 돌지 않았다) 이 먼저다.
            # **아직 없는 것**: 맵 세트를 저장하는 `sampling/write_maps.py`, 점검 M3 · M4, 사람 GT 만의 비교 실행. Claude 가 정한 값들은 계획서 §9 에 모았다 (사용자의 확인 전).
            # 같은 날 **CAD 와 라벨 맵의 정합 점검** 을 했다 (사용자 요청. `figures/gen_labelmap/cad_check_2026-12-02/` — `summary.md` · `sheets/` · 스크립트 둘. ORNL 무작위 100 층, 원본 해상도, 라벨 맵 = DSCNN 과 v6 의 예측. 사람 GT 에는 CAD 가 없어 직접 견줄 수 없다):
            # 위치는 맞는다 (라벨이 CAD 보다 위로 1.5 px · 왼쪽으로 1.0 px, 다섯 빌드 · 두 라벨 맵이 같은 값 — 약 0.2 mm), 빠진 파트가 없다, 경계는 78% 가 2 px 안. 넓이의 IoU 는 0.78 – 0.80 (파트가 가늘고, CAD 파트 화소의 12 – 17% 를 라벨이 Spatter · Powder 라 한다).
            # ORNL 의 파트는 속이 빈 단면이 많아 (CAD 의 구멍이 CAD 넓이의 81%) 라벨의 구멍을 다 메우면 IoU 가 0.80 → 0.56 으로 내려간다 — 위의 부품 자리 규칙이 여기서 나왔다.
  gen_labelmap_c8/  # (2026-12-03 — 코드 · compose · 라벨 풀 · 스모크. **풀런은 그날 밤에 돌았고 2026-12-04 에 점검했다 — 아래 끝의 "풀런"**. 맵 세트를 저장하는 단계는 아직 없다. `PLAN_LABELMAP_C8.md`) 위 `experiments/generators/gen_labelmap/` 의 **8 클래스판** — 부품 배치 → **결함 여덟 종류 (IS · PS · RS · RH · SE · SP · OM · DB) 의 맵**.
            # 사용자의 요청이다 ("gen_labelmap_c8 폴더를 하나 더 만들어서 8 개 클래스맵을 전부 생성하는 버전도 · 사람 GT + ORNL 의 DSCNN 결과 일부 학습"). `experiments/generators/gen_labelmap/` 은 그대로 있다 (고치지 않았다).
            # **`experiments/generators/gen_labelmap/` 을 복사해 고친 것이다 — 임포트하지 않는다** (의존은 `common` 뿐). 모델 (같은 U-Net, 출력 9 채널 · 스위치 8) · 확산 과정 · 학습 설정 · 뺀 검증 몫 65 장 · DSCNN 층의 목록 44 개는 그쪽과 같다.
            # 산출물은 따로다: `cache · checkpoints · figures · logs/gen_labelmap_c8/`, run 이름 `map_c8_s512`, 설정 `config_labelmap_c8.py`, 환경변수 `GEN_LABELMAP_C8_PHASE · _EXTRA`, 로그의 머리말 `[labelmap-c8]`.
            # 달라진 것 (전부 Claude 가 정했다 — 계획서 §6, 사용자의 확인 전): ① 부품을 가로지르는 결함의 규칙을 모양마다 — RS 는 위 · 아래 (그대로), RH 는 왼쪽 · 오른쪽 (HBNU 의 RH 화소의 8.4%), IS · PS · SP · DB 는 네 방향 모두 (0.0 – 0.7%).
            # ② SE 뿐 아니라 OM 도 부품 위의 결함으로 묶는다 (사람 GT 에서 둘 다 화소 전부가 부품 영역 안). ③ 한 칸에 결함이 겹치면 가장 넓게 덮은 것. ④ DSCNN 층의 12-class 를 v9 의 표 (`ORNL12_TO_NEW` 를 옮겨 적었다) 로 읽는다 —
            # 대응이 없는 넷 (Incomplete Spreading · Swelling · Misprint · Under Melting) 은 라벨 없음이라 **IS · PS 는 DSCNN 층에서 오지 않는다**.
            # **⑤ DSCNN 층의 Spatter 는 기본으로 받지 않는다**: 그 44 층에서 DSCNN 의 Spatter 가 판의 9.2% (한 층에 중앙값 10 만 화소 — 사람 GT 는 2,300) 라, 받으면 학습 자료의 Spatter 본보기의 58% 가 DSCNN 의 것이 된다.
            # 풀에는 대응되는 결함이 다 들어 있고 학습할 때 고른다 (`--dscnn-classes RS RH SE SP OM DB` = Spatter 까지, `RS SE` = gen_labelmap 처럼).
            # 사람 GT 319 장에서 잰 클래스별 양 (있는 레이어): SE 187 · RS 183 · SP 175 · OM 89 · PS 64 · IS 50 · DB 40 · RH 28 — **RH (HBNU 4 장) · DB (HBNU 7 장) · IS (기존 GT 9 장) 는 본보기가 적고 한쪽 장비에 몰려 있다**.
            # 512² 로 줄이는 문턱 0.35 는 여덟 종류에 다 맞는다 (가장 나쁜 것이 RH — 넓이 1.16 배 · 포함률 0.87). 측정 · 학습 맵의 그림: `figures/gen_labelmap_c8/pool_check_2026-12-03/` (`summary.md`).
            # 확인한 것 (compose, 로그 `logs/gen_labelmap_c8/`): 라벨 풀 363 장 (`cache/gen_labelmap_c8/pool/pool_v1_s512.*`) · 스모크 (GPU 한 대 · 두 대 · `sample` · `--resume`) · 실제 크기 200 step (GPU 한 대 6.0 step/s · 16.1 GB).
            # **풀런 `map_c8_s512`** (2026-12-03 22:28 – 2026-12-04 00:09, 사용자가 띄웠다 — 30,000 step · GPU 2 · 3 · 101.3분. 모델 `checkpoints/gen_labelmap_c8/map_c8_s512/last.pt`, 로그 `logs/gen_labelmap_c8/train_map_c8_s512_2026-12-03.log`).
            # 2026-12-04 에 뺀 65 레이어의 배치 · 스위치로 맵을 만들어 칸 수를 진짜와 견줬다 (`figures/gen_labelmap_c8/map_c8_s512/held_check_2026-12-04/summary.md` — 스크립트 · 표. 4 클래스 모델의 점검과 같은 방법):
            # **기본 설정 (EMA 사본 · guidance 2) 에서 RS 는 진짜만큼 나온다** (0.98 배, 긴 줄이 있는 맵 0.89 = 진짜) — 4 클래스 모델의 1/5 과 다르다. 나머지는 절반 안팎 (RH 0.78 · SP 0.60 · DB 0.54 · SE 0.53 · PS 0.47), IS 0.17 · OM 0.20.
            # **guidance 4 가 가장 고르게 맞는다** (PS 0.73 · SE 0.85 · SP 1.01 · DB 1.06 · RS 1.38 · RH 1.39, 끈 결함이 나오는 비율 8% 이하 — guidance 2 에서는 SE 31% · RS 21%). **IS · OM 은 어느 값에서도 적다** (guidance 4 에서 0.38 · 0.27 —
            # 진짜는 판 한쪽을 덮는 IS · 부품을 넓게 덮는 OM 이 몇 장에 몰려 있고 모델은 작은 조각 여럿으로 그린다. guidance 8 로 IS 를 맞추면 다른 종류가 두 배 가까이 나온다).
            # EMA 사본이 이번에는 고르게 자랐다 (RS: 10,000 step 0.55 → 20,000 0.84 → 30,000 0.98). 학습용 가중치는 EMA 보다 적게 그린다 (4 클래스 모델과 반대). 암기는 없다 (겹침 평균 0.24 · 최대 0.53).
            # 그림 (`samples/step_030000.png` = guidance 2, `samples/sheet_step030000_seed42_g4.png` = guidance 4): **양은 맞아도 놓이는 자리의 규칙은 진짜와 다르다** — 진짜의 OM · SE 는 모든 부품의 같은 쪽 끝이나 큰 부품의 안쪽을 넓게 덮고,
            # 만든 맵은 부품마다 제각각인 작은 조각이다. RS 는 진짜가 긴 줄 2 – 3 개인 배치에 10 개 넘게 그리기도 한다 (guidance 4). 배치마다의 고르기 · DSCNN 층을 뺀 비교 실행은 재지 않았다.
            # **아직 없는 것**: 맵 세트를 저장하는 단계, 맵을 만들 때의 guidance 의 결정 (권한 것은 4 — 사용자의 답 전).
experiments/segmentation/dscnn/      # 버전이 아니다 — **DSCNN 의 재구현** (Scime et al. 2020 의 표 3 – 6: global · regional U-Net · localization 세 갈래, 1,400만 파라미터) 을 사람 GT 만으로 학습해
            # DefSeg-AM 과 같은 검증 레이어에서 견주는 실험 (2026-11-23). ORNL 이 배포한 DSCNN 예측 (HDF5 의 segmentation_results) 과는 다른 것이다 — 그 모델의 가중치는 공개되지 않았다.
            # 클래스 · 데이터셋 · fold · 채점은 **v6 를 임포트해** 그대로 쓰고 (비교 그림은 v7 의 `compare_gt_v7` 의 함수도 부른다), 모델 · 타일 데이터 · 학습만 새로 썼다.
            # 학습 방식은 논문을 따른다 (원본 해상도 타일, Adam 1e-4, EMA 0.9999, 중앙값 빈도 가중치, 잡음 · 밝기 이동 9 가지, 회전 · 반전 없음, 100 epoch).
            # 논문에 없어 정한 것 (8 소스를 한 모델로, 한 배치에 여러 소스를 섞는 것, 2022 판 소스의 타일 크기 등) 은 `experiments/segmentation/dscnn/config_dscnn.py` 의 "정함" 과 `experiments/segmentation/dscnn/docker/README.md` 에 있다. compose 는 experiments/segmentation/dscnn/docker (DSCNN_PHASE, GPU 1대)
            # 2026-11-23 에 `inlayer` 의 100 epoch 풀런 둘이 끝났다 (seed 42, 각 136분). 결함 mIoU (원본 해상도 / 1036², `last.pt`): 논문의 가중치 0.336 / 0.367 (`dscnn_native_10cls_gt-s42`),
            # v6 의 가중치 0.398 / 0.448 (`…-sqrtw-s42`) — v6 는 0.467 / 0.533. v6 의 가중치를 쓴 쪽은 epoch 13 쯤부터 오르지 않았다 (10 epoch 시험 실행이 0.410). 표와 읽는 법은 `experiments/segmentation/dscnn/docker/README.md` 의 "풀런".
```

- **폴더 묶음 (2026-12-10 · 11, 사용자 요청 — "폴더가 너무 많아서 헷갈린다, 같은 종류끼리 한 폴더로")**: 루트의 폴더를 종류별로 묶었다.
  실험 코드는 전부 `experiments/` 아래다: `experiments/segmentation/` = 분할 모델 — v1 – v9 와 `dscnn` (DSCNN 재구현), `experiments/generators/` = `gen_photo` · `gen_labelmap` · `gen_labelmap_c8`.
  `reference/` = `Vision_GT` · `Vision_GT_HDF5_DSCNN` · `Vision_GT_Stage2` · `seung_dscnn` (참고 자료 — `.gitignore`), `Data/` = `ORNL` · `HBNU` (§2).
  RuleSynth 의 계획서는 `docs/PLAN_RULESYNTH.md` 로 옮겼다 (옛 `rulesynth/` 폴더는 없다). `dino_clustering_seung/` 은 2026-12-10 에 지워졌다.
  루트에 남은 폴더: `Data` · `common` · `experiments` · `scripts` · `docs` · `paper` · `reference` · `cache` · `checkpoints` · `figures` · `logs` · `venv`.
  (이틀에 걸쳐 두 번 옮겼다 — 2026-12-10 에는 루트에 `versions/` (v1 – v9) · `generators/` 를 만들고 `dscnn/` 은 루트에 두었다. 2026-12-11 에 사용자가 이름을 다시 골라 지금의 `experiments/{segmentation, generators}` 가 됐고 `dscnn` 도 `segmentation/` 으로 들어갔다.
  그 하루 사이의 기록 — `logs/grouping_smoke_2026-12-10/` 의 로그 — 에 나오는 `versions/…` · `generators/…` · 루트의 `dscnn/…` 는 지금의 `experiments/segmentation/…` · `experiments/generators/…` · `experiments/segmentation/dscnn/…` 다.)
  **바뀐 것**: 모듈 이름 (`python -m DefSeg_AM.experiments.segmentation.v6_diva.…`, `python -m DefSeg_AM.experiments.segmentation.dscnn.…`, `python -m DefSeg_AM.experiments.generators.gen_photo.…`),
  compose 의 자리 (`cd experiments/segmentation/v9_staged/docker`, `cd experiments/segmentation/dscnn/docker`, `cd experiments/generators/gen_photo/docker`),
  실험 폴더 안에서 `common` 을 부르는 상대 임포트의 점 (`from .....common.models.model import …` — 하위 폴더에서 다섯, 패키지 바로 아래의 `config_vN.py` · `config_dscnn.py` 에서 넷),
  `dscnn` 이 버전을 부르는 임포트 (같은 `segmentation/` 안이라 `from ...v6_diva import …`), 루트 `scripts/` 가 실험 코드를 부르는 임포트 (`from ..experiments.segmentation.v6_diva import …`, `from ..experiments.segmentation.dscnn… import …`),
  compose 의 볼륨 경로 (`../../../..` 가 repo), 파일 자리로 repo root 를 찾는 곳 (`config_vN.py` · `config_dscnn.py` 의 `OUTPUT_DIR = parents[3]`), v1 – v4 의 `scripts/run_*.sh`.
  **그대로인 것**: 폴더 이름 자체 (`v6_diva`, `gen_photo`, `dscnn` …), 버전끼리의 임포트 (`from ...v6_diva import config_v6` — 같은 `experiments/segmentation/` 안이라 그대로 풀린다), `common/` · 루트 `scripts/` 의 자리 (VPPM 이 `DefSeg_AM.common` 을 임포트한다),
  산출물 폴더 (`cache/` · `checkpoints/` · `figures/` · `logs/` 와 그 안의 이름 — `cache/gen_labelmap/`, `cache/v8_norm/`, `logs/dscnn/`, `figures/<run>/v6/…`), run 이름, 환경변수, compose 의 프로젝트 · 서비스 · 이미지 이름.
  **고치지 않은 기록**: `figures/` · `logs/` 안의 스크립트 · md · json 에 적힌 `DefSeg_AM.v6_diva…` · `DefSeg_AM.dscnn…` · `v9_staged/…` · `gen_photo/…` 는 묶기 전의 이름이다 — 그 스크립트를 다시 돌리려면 임포트를 새 이름으로 고쳐야 한다.
  아래의 설명에서 `v6_diva/…` 처럼 폴더를 적은 곳은 `experiments/segmentation/` · `experiments/generators/` 를 앞에 붙여 적었다. 붙지 않은 맨 이름 (`gen_photo` 의 compose, `dscnn` 등) 은 그 묶음 안의 폴더를 가리킨다.
- **폴더 이름은 `vN_<한 단어>` 다** (2026-11-27 에 붙였다 — 폴더만 보고 무슨 실험인지 알 수 있게. 단어는 Claude 가 골랐다):
  `v1_12cls` · `v2_8cls` · `v3_10cls` · `v4_11cls` (클래스 수) · `v5_gtonly` (사람 GT 전용) · `v6_diva` (DIVA 레이블 체계 pbf-2026.11) ·
  `v7_aug` (생성 레이어 · 증강) · `v8_norm` (밝기 · 조명 보정) · `v9_staged` (단계를 이어 학습). 문서에서 버전을 부를 때는 그대로 v6, v7 이라 한다.
  바뀐 것은 폴더 이름과 그것을 가리키는 임포트 · 경로뿐이다 — 모듈은 `python -m DefSeg_AM.experiments.segmentation.v6_diva.…`, 임포트는 `from ...v6_diva import config_v6`.
  **그대로 `vN` 인 것**: 실행 이름 (`…_10cls_v6`), 환경변수 (`DEFSEG_V6_PHASE`), compose 의 서비스 · 이미지 · 프로젝트 이름, 폴더 안의 파일 이름 (`config_v6.py`, `PLAN_v6.md`),
  산출물 폴더 (`figures/<run>/v6/…`, `cache/v8_norm/`, `cache/resized_sz1036_v4/`). `figures/` 안의 결과 기록 (md · json) 에 적힌 옛 경로도 고치지 않았다.
- 의존 방향: **vN → common 만**. 버전끼리는 서로 임포트하지 않고, 새 버전은 이전 버전
  코드를 **복사 후 수정**한다 (예: `experiments/segmentation/v4_11cls/models/losses_v4.py` 는 v3 코드의 자체 사본).
  새 실험 추가 시 이 패턴을 따를 것: `experiments/segmentation/vN_<단어>/{config_vN.py, data/, models/, training/, inference/, scripts/, docker/}` + `PLAN_vN.md`.
  **예외 — v7 은 v6 를 임포트한다** (`from ...v6_diva import config_v6` 등. 2026-11-18 사용자 결정): 클래스와 학습 방식이 v6 와 같은 덧붙임이라 나머지가 v6 와 같아야 하기 때문이다.
  그래서 `experiments/segmentation/v6_diva/` 를 고치면 v7 의 동작도 바뀐다 — v6 를 고친 뒤에는 "합성 세트 없이 돌린 v7 = v6" 스모크 (`experiments/segmentation/v7_aug/docker/README.md`) 를 다시 확인한다.
  `experiments/segmentation/dscnn/` 도 v6 를 임포트한다 (데이터 읽기 · fold · 채점. 같은 까닭 — 견주는 조건이 v6 와 같아야 한다). v6 · v7 은 dscnn 을 임포트하지 않는다.
  `experiments/segmentation/v8_norm/` 은 v6 와 v7 을 임포트한다 (v7 의 학습 · v6 의 채점을 그대로 부른다 — 기준선이 v7 의 `N` 실행이라서). v6 나 `experiments/segmentation/v7_aug/training/train.py` 를 고친 뒤에는 "보정 없는 세트 `raw` 로 돌린 v8 = v7 의 N" 스모크 (`experiments/segmentation/v8_norm/docker/README.md`) 도 다시 확인한다. v6 · v7 은 v8 을 임포트하지 않는다.
- 각 버전의 클래스 공간이 다르다. 재매핑 테이블은 각 `config_vN.py`
  (예: v4 의 `ORNL_12_TO_NEW_11_V4`). DSCNN GT 는 native → ORNL 12 → 버전 class 의 2-step.
  `IGNORE_INDEX = -1` 은 loss 에서 제외.
- imports 는 상대 경로다. 실험 폴더 (버전 · `dscnn` · 생성 모델) 의 하위 폴더에서 `common` 은 점 다섯 (`from .....common.models.model import DefSegModel`), 같은 묶음의 다른 버전은 점 셋 (`from ...v6_diva import config_v6`).

## 5. 캐시 의존 (중요)

이미지 캐시는 **v1 이 생성한 것을 v3/v4 가 재사용**하고, 버전별 build_cache 는 라벨만 재매핑한다:

```
v1 build_cache_stage1 → cache/resized_sz1036/<build>/visible_{0,1}.npy   ← 이미지 (v1·v3·v4 공용)
v3 build_cache_v3     → cache/resized_sz1036_v3/<build>/label_v3.npy     ← 라벨만
v4 build_cache_v4     → cache/resized_sz1036_v4/<build>/{label_v4, pix_per_layer}.npy
                        + rare_class_supplier.json                        ← Copy-Paste supplier
```

v1 이미지 캐시가 없으면 v3/v4 학습 불가. compose 의 `command:` 시작부에 사전조건 체크가 있어
누락 시 FATAL 로 종료한다.

v5 는 캐시를 만들지 않는다 (사람 GT 125 레이어를 시작할 때 RAM 에 올린다). `confusion` phase 만 기존 캐시를 읽는다 —
이미지는 v1, 라벨은 v4 (`resized_sz1036_v4`, 클래스 공간이 같다).

v6 도 P0 에서는 캐시를 만들지 않는다 (변환해 둔 데이터셋 125 레이어를 시작할 때 RAM 에 올린다). ORNL HDF5 는 `infer` (참고 figure) 만 읽고,
사진 밝기를 원본 그대로 넣는다 — v1 캐시와 v4 · v5 의 infer 는 레이어마다 밝기를 늘린다 (사람 GT 만으로 배운 모델에는 맞지 않는 입력이다).

`cache/ornl_canvas_sz1036/<build>/{visible_0, visible_1, part_mask}.npy` + `meta.npz` 는 주석 없는 ORNL 사진의 **공용 배경 캐시**다
(2026-11-17, `python -m DefSeg_AM.experiments.generators.gen_photo.data.build_canvas_cache`, 다섯 빌드 · 5층마다 1층 · 3,167 레이어 · 9.5 GB · CPU 21분).
사진은 **원본 밝기** (v1 캐시와 다르다), 마스크는 CAD (`slices/part_ids`) 이고 DSCNN 예측은 읽지 않는다. GenAug 가 읽고, RuleSynth (`docs/PLAN_RULESYNTH.md` §2.3) 가 같은 캐시를 쓰기로 되어 있다.

`cache/v8_norm/<이름>/` 는 v8 의 **보정 세트**다 (v8 의 `norm` phase 가 만들고 v8 의 학습 · 채점이 읽는다). 변환한 사람 GT 데이터셋과 같은 구성인데 사진만 보정한 것이고, `annotations` 는 원본 (`Data/ORNL/DSCNN_Dataset_pbf-2026.11/annotations`) 으로 가는 상대 링크다 (`../../../Data/ORNL/…` — 2026-12-10 에 데이터 폴더가 repo 안으로 들어오고 `Data/ORNL` 로 이름이 바뀌면서 링크를 다시 걸었다. 세트의 `norm.json` 에 적힌 링크 · 원본의 경로는 만들 때의 것이다) — repo 안에서 풀리므로 호스트와 컨테이너에서 같다. `norm.json` 에 소스마다의 대표 밝기 · 더한 값 · 조명 지도의 계수 · 안전 장치의 결과가 있다. 원본을 다시 변환하면 (`conversion.json` 의 `created_at` 이 바뀌면) 학습 · 채점이 FATAL 로 멈추므로 세트도 다시 만든다. `b115` · `bl115` · `raw` 가 있다 (2026-11-25, 각 437 MB).

`cache/genaug/sets/<이름>/` 는 **합성 세트**다 (gen_photo 의 `synth` phase 가 만들고 v7 이 읽는다). 구성은 변환한 사람 GT 데이터셋과 같고 (`visible/{0,1}/{id}.png`, `annotations/{id}.npy`, `index.csv`, `classes.json`)
`meta/` · `set_config.json` · `manifest.json` 이 더 있다. **레이어를 통째로 그린 세트는 지금 하나도 없다** (아래의 그려 넣기 세트 `ins_v1` 만 있다) — 첫 세트 `w600_v1` (2026-11-19, 600 장 — B3 · B4 · B5 200 장씩) 과 스모크용 `smoke24_v0` 을
2026-11-27 에 지웠다 (사용자 요청 — v9 의 조건으로 다시 만들기로 했다). 그래서 §3 의 v7 주 실험 명령 (`DEFSEG_V7_SYNTH_SET=w600_v1`) 과 gen_photo 의 `check` 는 지금 돌지 않는다.
`w600_v1` 을 만든 설정은 `figures/genaug/sets/w600_v1/deleted_set_{config,manifest}.json` 에 남겼다 (같은 명령이면 같은 세트가 나온다 — GPU 2대 70분). 생성 모델의 가중치와 v7 의 W 실행 결과는 그대로 있다.
같은 폴더에 **그려 넣기 세트** (`ins_v1` — gen_photo 의 `insert` phase, `experiments/generators/gen_photo/synth/{insert, write_insert_set}.py`) 가 놓인다 (2026-11-28 에 만들었다 — 2,523 장, 4.8 GB. `manifest.json` 의 `created` 는 9시간 이르게 적혀 있다 — 컨테이너의 시계가 UTC 인데 +09:00 을 붙였다. 코드는 고쳤고 이 세트의 값은 그대로 두었다). 레이어를 통째로 그린 세트와 다르다: 사진은 진짜 ORNL 사진이고 결함을 놓은 자리와 둘레 6 px 만 다시 그린다 (`touched/{id}.npz` 가 다시 그린 화소, 그 밖은 원본과 값이 같다). `annotations` 에는 **넣은 것만** 적혀 있다 (나머지 −1) — v7 의 `--synth-set` 으로 읽는 세트가 아니다. v9 가 `cache/v9_s1/<세트>__dscnn/` 로 옮겨 쓴다 (사진은 세트로 가는 상대 링크, 라벨은 넣은 것 + 나머지 화소의 DSCNN 라벨. `s1_labels.json` 에 대응표와 점검). **분할 모델의 학습 라벨로 DSCNN 예측 (v1 캐시의 `label.npy`) 을 읽는 것은 이 폴더를 만드는 `experiments/segmentation/v9_staged/data/dscnn_rest.py` 하나뿐이다.** (결함 맵 생성 모델 `gen_labelmap` 은 2026-12-02 부터 DSCNN 예측 가운데 SE 가 나온 44 층의 라벨 맵을 HDF5 에서 읽어 학습한다 — `experiments/generators/gen_labelmap/data/dscnn_se.py`, §4. 분할 모델의 학습이 아니다. 그 8 클래스판 `gen_labelmap_c8` 도 같은 44 층을 읽는다 — `experiments/generators/gen_labelmap_c8/data/dscnn_se.py`, 2026-12-03.)

## 6. 산출물 규약

`cache/ checkpoints/ figures/ logs/ venv/` 는 gitignore 이며 전 버전이 공유하되
**run-name 으로 구분**: `<backbone>_dpt_dual_sz<img>_<n>cls_v<N>`
(예: `vitb14_reg_dpt_dual_sz1036_11cls_v4`). ckpt 는
`checkpoints/<run-name>/{stage1_best, stage2_best}.pt`, figure 는 `figures/<run-name>/...`.
v5 는 단계가 없어 `checkpoints/<run-name>/full/{last, last_raw}.pt` (전수 학습) 와 `checkpoints/<run-name>/cv/<fold>/{best, last}.pt` (검증 fold) 다.
기존 v5 (`…_11cls_v5`) 의 전수 학습 가중치는 2026-11-23 에 지웠다 (사용자 요청 — fold 의 것은 남아 있다). 그래서 v5 의 `infer` · `confusion` 과, v6 의 `ornl_compare` 를 `--from-preds` 없이 다시 돌릴 때의 v5 열은 지금 나오지 않는다.
v6 도 같은 배치다 (run-name `vitb14_reg_dpt_dual_sz1036_10cls_v6`, figure 는 `figures/<run-name>/v6/…`). fold 폴더 안의 `eval_{native,resized}_last` 가 v6 모델의 채점,
`ref_copy_resized` · `ref_v5_*` · `ref_v4_*` 가 기준선이고, `figures/<run-name>/dataset_checks/` 에 데이터셋 미리보기와 검토 시트가 있다.
v8 의 run-name 은 `…_10cls_v8-<꼬리표>-s<seed>` 이고 배치는 v7 과 같다 (`figures/<run>/v6/cv/<fold>/…`. `norm_set.json` 이 더 있다 — 어느 보정 세트로 학습했는가). **v8 의 ckpt 에는 같은 보정을 건 사진을 넣어야 한다** — v8 의 채점 껍데기는 이것을 확인하지만, 사진을 직접 읽는 v6 · v7 의 `infer` · `ornl_compare` · `gt_compare` 는 보정을 걸지 않는다. 보정 세트의 점검은 `figures/v8_norm/<세트>/`, 0단계는 `figures/v8_check/sz1036_s42/`, 비교 표는 `figures/v8_compare/sz1036/` 에 있다.
DSCNN 재구현의 run-name 은 `dscnn_native_10cls_gt[-<꼬리표>]-s<seed>` 이고 배치는 `checkpoints/<run-name>/cv/<fold>/{last, best, last_raw}.pt`,
`figures/<run-name>/cv/<fold>/{run.json, curve.csv, eval_{native,resized}_last/, gt_val22_last/}` 다 (`experiments/segmentation/v6_diva/` 폴더가 끼지 않는다. `metrics.json` 의 형식은 v6 와 같다).
`figures/<run-name>/v6/full/ornl_random100_last/` 는 전수 학습 모델의 ORNL 비교다 (`overview.png` 한 장, `pages/` 20쪽, `summary.{png,md,json}`, 원본 해상도 예측 `preds/`).

## 7. 문서 맵 — 작업 전 참조

- `docs/MODEL_ARCHITECTURE.md` — 텐서 크기 추적·FFB/RCU 내부·forward 코드 대응
- 각 `experiments/segmentation/vN_<단어>/PLAN_vN.md` — 실험 설계·hyperparameter 확정값·미해결 항목 (가장 상세한 스펙)
- `experiments/segmentation/v3_10cls/RESULTS_v1_vs_v2_vs_v3.md`, `experiments/segmentation/v2_8cls/RESULTS_v1_vs_v2.md` — 버전 간 정량 비교
- `experiments/segmentation/v6_diva/RESULTS_v6.md` — v6 의 결과 (P0 inlayer 채점, 전수 학습, ORNL 5 빌드 무작위 100 레이어에서 DSCNN · v4 · v5 와 견준 것)
- `experiments/segmentation/v9_staged/PLAN_v9.md` — 생성 데이터 → 기존 GT → HBNU GT 의 세 단계 학습 (2026-11-27. 전부 학습은 구현했고, 교차검증 · 기준선은 계획만). 클래스별 데이터의 양 (기존 GT · HBNU · DSCNN 라벨), 생성 세트를 만드는 법과 관문,
  DSCNN 12-class 를 새 번호로 옮기는 표, HBNU 의 변환, 두 사람 GT 의 교차검증 fold (§4.2 · §4.3), 실행 구성 (J · S · GS) 과 fold 별 비용 · 최종 모델 (§6), 판정 (§7), 정해야 할 것 (§9)
- `experiments/generators/gen_labelmap/PLAN_LABELMAP.md` — 부품 배치 → 결함 맵을 만드는 생성 모델 (2026-12-02 에 코드 · 풀런까지. §7 에 풀런의 결과 — 기본 설정이 결함을 진짜의 1/5 만 그린다). 사용자가 정한 것, 학습 자료와 부품 자리를 라벨에서 뽑는 규칙 · 줄이는 문턱의 측정, 모델 · 손실, 학습, 맵 만들기, 관문 M1 – M5, 구현 상태와 시험의 결과, Claude 가 정한 값 (§9), 부록에 CAD ↔ 라벨 맵 정합 점검과 DSCNN 라벨의 클래스 집계
- `experiments/generators/gen_labelmap/docker/README.md` — 결함 맵 모델의 실행법 (phase `scan | pool | train | sample`, 학습에 더한 DSCNN 예측의 SE 층 44 개, 산출물, 표본 시트와 암기 수치를 읽는 법)
- `experiments/generators/gen_labelmap_c8/PLAN_LABELMAP_C8.md` · `experiments/generators/gen_labelmap_c8/docker/README.md` — 결함 맵 모델의 8 클래스판 (2026-12-03. 풀런의 점검은 `figures/gen_labelmap_c8/map_c8_s512/held_check_2026-12-04/summary.md`). 계획서는 `gen_labelmap` 과 달라진 것만 적는다: 클래스별 자료의 양, 부품을 가로지르는 결함의 규칙, DSCNN 층에서 받는 결함 (Spatter 를 뺀 까닭), Claude 가 정한 값 (§6). README 는 실행법 · `--dscnn-classes` · 표본 시트를 읽는 법
- `experiments/generators/gen_photo/PLAN_GENAUG.md` · `experiments/generators/gen_photo/docker/README.md` — 결함 맵 → 사진을 그리는 생성 모델 (옛 `genaug/`) 의 계획과 실행법 (학습 · 표본 · 세트 만들기. `--holdout` 의 종류 — `both` · `hbnu_f0` · `gt_all` 등)
- `experiments/segmentation/v9_staged/docker/README.md` — v9 의 실행법 (세트 만들기 → 세 단계 학습 → fit), phase · 환경변수 · 산출물, 세트의 점검 I2 – I5, 스모크의 결과, 아직 없는 것
- `experiments/segmentation/v8_norm/PLAN_v8.md` — 장비별 밝기 맞춤 · 조명 얼룩 제거 (2026-11-24 계획, 2026-11-25 구현). 소스별 밝기와 조명 얼룩의 측정값, 통계를 구하는 법과 안전 장치, 실행 · 판정, 정해야 할 것, 그리고 §9 에 구현 상태 · 스모크 · 0단계 (학습 없는 민감도 점검) 의 결과
- `experiments/segmentation/v8_norm/docker/README.md` — v8 의 실행법 (phase · 환경변수 · 산출물), 지금 있는 보정 세트, "보정 없는 세트 = 기준선" 스모크를 다시 돌리는 법
- `experiments/segmentation/v7_aug/PLAN_AUG.md` — 사람 GT 의 증강을 넓히는 계획 (2026-11-20, 계획만 — 코드 없음). 지금의 증강 목록, 소스별 밝기 · 결 · 해상도의 측정값, 더할 세 묶음 (밝기 · 선명도 · 기하), 실험 설계.
  **v6 의 잡음 증강은 사실상 꺼져 있다** (코드가 설정값을 한 번 더 100 으로 나눈다 — 0.5 단계짜리 변화만 준다). 기준선과 맞추려고 v6 의 코드는 고치지 않는다
- `paper/DSCNN/DSCNN_Summary.md` — DSCNN 논문의 요약 (구조 · 손실 · 증강 · 학습 설정). 같은 폴더의 PDF 는 읽힌다 (`pdftotext`).
  **`../3DP_VPPM/Paper/DSCNN/` 의 PDF 는 깨져 있다** (읽으면 빈 쪽만 나온다) — 논문을 확인할 때는 이쪽 사본을 쓴다. 요약의 4.4 절은 갈래의 채널 수를 바꿔 적었다 (맞는 값: localization 128 · global 16 · regional 32)
- `experiments/segmentation/dscnn/docker/README.md` — DSCNN 재구현: 논문에서 옮긴 것과 여기서 정한 것, 실행법, 산출물
- `experiments/segmentation/v1_12cls/DEBUG_HISTORY.md` — 학습 중 만난 이슈/해결 기록 (NaN loss 등)
- 루트 `README.md` 는 v1/v2 까지만 반영 — v3/v4 는 각 버전 폴더 문서가 정본

## 8. 논문 작성·수정 — `defseg-paper-author` 서브에이전트 (필수 사용)

`paper/DefectSegAM_Ko/` 의 원고(Elsevier *Additive Manufacturing*, `elsarticle`, 한국어 본문)를
작성·수정·검토·번역하는 모든 요청("논문 써줘", "5장 결과 채워줘", "초록 다듬어줘", "표/그림 추가",
"참고문헌 추가", "AM 저널 형식 맞춰줘", "TODO 정리", "영문판 만들어줘" 등)은 **반드시
[.claude/agents/defseg-paper-author.md](.claude/agents/defseg-paper-author.md) 서브에이전트로 위임**한다
(명시 호출: `@agent-defseg-paper-author …`). 메인 세션에서 `paper/**/*.tex`, `refs.bib` 를 직접 편집하지 않는다.

- 사용 조건: 세션을 `DefSeg_AM/`(또는 그 하위)에서 시작해야 발견된다 — 형제 프로젝트 `../3DP_VPPM/` 에서 시작하면 미발견.
  `.claude/agents/` 를 처음 만든 세션(2026-09-17)에서는 재시작 후 사용. 프론트매터의 자동 점검 훅은
  **DefSeg_AM 폴더의 workspace trust 를 수락한 대화형 세션에서만** 동작한다(상위 폴더 수락으로는 불충분).
- 로컬 TeX Live 2026 이 있다(2026-10-06, `~/texlive/2026`, 실행 파일은 `~/.local/bin`; sudo 없이 `tlmgr` 로 관리). 편집 후
  `latexmk -pdf main.tex` 로 컴파일해 경고(Float too large, Overfull, undefined)와 표·그림 배치를 확인한다. 산출물은 gitignore.
  같은 파일이 Overleaf(pdfLaTeX + kotex)에서도 그대로 컴파일된다. 정적 점검기도 매 편집 후 실행:
- 원고 README 가 말하는 영문 정본 `paper/DefectSegAM/` 은 **2026-09-17 현재 repo 에 존재하지 않는다** —
  한국어 폴더가 유일한 작업본이며, 영문 폴더가 생기기 전까지는 한국어 원고를 직접 수정한다.
  `paper/DefectSegAM_Ko/` 는 2026-10-06부터 git 추적 대상이다(`Figs/*.png` 와 LaTeX 빌드 산출물은 gitignore).
  편집 전 사본(`_backup/`)은 더 이상 만들지 않으며 되돌리기는 git 으로 한다. 커밋은 사용자가 요청할 때만.
- 결과 수치 출처(`figures/**/metrics.json`, `per_class_metrics.csv`, 다운스트림 `Sources/pipeline_outputs/...`)와
  저널 규정 체크리스트·원고 문체 규약·알려진 불일치 백로그는 에이전트 정의서 안에 정리되어 있다.
