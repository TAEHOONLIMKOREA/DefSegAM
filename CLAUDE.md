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
  그 전에 쓴 기록 (각 실험의 `figures/` 안의 스크립트 · 로그 · PLAN 의 옛 날짜 항목) 에 나오는 `3DP_VPPM/ORNL_Data/DSCNN_Dataset…` · `3DP_VPPM/HBNU_Data` · `/workspace/ORNL_Data` · `/workspace/HBNU_Data` 는 옮기기 전의 자리다.
  고치지 않은 기록 (각 실험의 `figures/` 안의 스크립트 · 로그, 데이터 폴더 안의 `conversion.json` · `README.txt`, 보정 세트의 `norm.json`) 에 `3DP_VPPM/` 없이 나오는 `ORNL_Data/DSCNN_Dataset…` · `HBNU_Data/…` 도 지금의 `Data/ORNL/…` · `Data/HBNU/…` 다.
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
- HBNU 레이블 데이터 (2026-11-27 에 왔다 — DIVA 의 첫 내보내기): `Data/HBNU/` (repo 안). `HBNU_Dataset_raw(diva)/` 가 내보내기 zip 을 푼 원본 (200 레이어, zip 은 지웠다),
  `HBNU_Dataset_pbf-2026.11/` 가 그것을 학습용으로 옮긴 것이다 (199 레이어 · 68 공정 · 장비 `mc_id` 2 와 41. v6 의 로더가 그대로 읽는다 — 구성이 위의 v6 용 데이터와 같다).
  옮기는 스크립트는 `python -m DefSeg_AM.experiments.segmentation.v9_staged.data.convert_diva [--overwrite]` (호스트 CPU, 16초): 두 사진과 라벨을 시계 90° 돌려 리코팅 축을 가로로 맞추고 (`np.rot90(a, -1)` — 내보내기는 세로다),
  `index.csv` 에 `recoat_axis` 를 적고, 사진을 회색조 PNG 로 바꾼다. 라벨의 크기만 사진과 다른 레이어는 빼지 않고 **라벨을 사진 크기로 늘인다** (최근접. 2026-11-27 사용자 결정 — 지금 2 장, PR-2-1377 의 42 · 110 층: 라벨 1719×1651, 사진 1648×1554.
  늘인 라벨이 사진의 부품 위에 놓이는 것을 확인했다. 가로 · 세로의 비가 10% 넘게 다르면 뺀다 — `config_v9.LABEL_RESIZE_MAX_RATIO`). 늘인 것 · 뺀 것 · 꼬리표가 붙은 것 · 공정별 화소 수는 그 폴더의 `conversion.json` 에 있다.
  **꼬리표 `no_printed` 가 붙은 레이어는 데이터셋에 넣지 않는다** (2026-11-27 사용자 결정 — "학습에서 제외". `config_v9.EXCLUDE_FLAGS`, 기록은 `conversion.json` 의 `excluded`): 지금 1 장, PR-2-1377 의 110 층 — 부품 9 개가 Printed 가 아니라 Powder 로 칠해져 있다. 그래서 내보내기 200 장 가운데 199 장이 들어 있다.
  그 밖의 꼬리표 (`index.csv` 의 `flags`) 는 레이어를 빼지 않는다: `label_resized` (42 층), `mostly_unlabeled` (PR-2-1375 의 2 층), `very_dark` (PR-2-1175 의 1108 층).
  내보내기를 받았을 때의 점검 (미리보기 시트 다섯 장 · 수치) 은 `Data/HBNU/code/check_report_of_raw(2026-11-27)/` 에 있다 (데이터가 아니라 기록이다 — 읽는 코드가 없다. 2026-12-13 에 `Data/HBNU/code/` 안으로 옮겼다 — 데이터 폴더 옆에 있으면 데이터로 보여서, §4 의 "그림 폴더").
  **두 폴더의 이름은 2026-12-13 에 바뀌었다**: 원본은 DIVA 가 붙인 `diva_labels_20261127_180054_9c20df` 였고 사용자가 `HBNU_Dataset_raw(diva)` 로 바꿨다. 점검 폴더는 `check_2026-11-27` 이었고 사용자의 요청 ("폴더 이름을 좀 가독성있게") 으로 Claude 가 지금의 이름을 붙였다 (사용자의 확인 전).
  변환 스크립트는 `Data/HBNU/` 에서 이름이 `HBNU_Dataset_raw*` 이거나 `diva_labels_*` 이고 `index.csv` 가 있는 폴더를 내보내기로 읽는다 (`config_v9.HBNU_EXPORT_GLOBS` — 그 전에는 `diva_labels_*` 하나였다. 새 이름의 원본으로 다시 변환한 것이 지금의 데이터셋과 사진 · 라벨 597 개 모두 바이트까지 같다).
  변환한 데이터셋의 기록 (`index.csv` 의 `orig_ann` · `orig_export` 열, `conversion.json`, `README.txt`) 과 점검 폴더의 스크립트 · `result.json` 에 적힌 `diva_labels_20261127_180054_9c20df` 는 원본의 옛 이름이다 (고치지 않았다 — 그 열을 경로로 읽는 코드는 없다). `Data/HBNU` 의 네 폴더에는 무슨 데이터인지 적은 `README.md` 가 하나씩 있다 (2026-12-13, git 은 추적하지 않는다).
  **2026-12-10 부터 `Data/HBNU` 는 repo 안에 있고 모든 compose 가 read-only 로 덮어 마운트한다** (그 전에는 v9 · gen_photo/only_ornl_gt · gen_label/only_se_rs · gen_label/all_8_defects 의 compose 만 마운트했다 — v5 – v8 의 실행은 지금도 이 폴더를 읽지 않는다).
  `mc_id` 가 어느 기종인지는 내보내기에 없다 — 아직 모른다.
- HBNU 슬라이싱 이미지 (2026-12-03 에 왔다 — DIVA 의 슬라이싱 내보내기, `format: diva-slice-images`): `Data/HBNU/Slicing_Img/<zip 이름>/` (repo 안) 에 zip 을 푼 그대로 둔다 (zip 은 지웠다).
  **지금 셋이다** (둘은 2026-12-14 부터 있다 — 이 묶음의 끝). 첫째 — `20260702_downskin_4_mergedstl_slices_t0.04mm_px0.05mm/`: STL (`20260702_downskin_4_mergedstl.stl`) 을 0.04 mm 두께로 자른 단면 367 장
  (`slices/layer_00001.png` … — 2,747 × 2,357 px, 1 px = 0.05 mm, 255 = 재료 · 0 = 빈 곳, 그림의 위가 +Y) + `index.csv` (레이어마다 높이 · 넓이) + `manifest.json` + `README.txt` (좌표 규칙).
  **이 단면은 공정 `PR-2-1363` 의 배치다** (2026-12-03 에 라벨과 맞춰 확인 — 내보내기에 적혀 있지는 않다): 단면을 시계 90° 돌리면 (`np.rot90(a, -1)` — HBNU 사진을 데이터셋으로 옮길 때와 같은 회전, 리코팅 축이 가로가 된다)
  그 공정의 라벨 115 · 130 · 159 층의 부품과 겹친다 (IoU 0.93 · 0.90 · 0.84). 레이어 번호도 그대로 맞는다 (125 층까지 큰 직사각형, 126 층부터 작은 단면).
  사진 틀 (가로 1726 · 세로 1706) 에서의 자리: 사진 화소 = 돌린 단면의 화소 × (0.6254, 0.6107) + (142.8, 40.3) — 사진 1 화소 ≈ 0.080 mm (가로) · 0.082 mm (세로).
  `PR-2-1366` · `PR-2-1367` 은 배치가 닮은 다른 빌드다 (같은 맞춤에서 겹침이 낮다).
  **2026-12-14 부터 내보내기 둘이 더 있다**: `Merged_20261105_BH_slices_t0.04mm_px0.2mm/` (STL `Merged_20261105_BH.stl`, 단면 1,212 장 · 422 × 490 px) 와 `veltzparts_merge_slices_t0.04mm_px0.2mm/` (`veltzparts_merge.stl`, 2,201 장 · 479 × 312 px).
  둘 다 1 px = 0.2 mm 이고 (첫째의 네 배), `manifest.json` 이 단면이 정확하지 않을 수 있다고 적은 층 (`inexact`) 이 있다 (558 · 912 층). **이 둘은 맞는 공정이 HBNU 사람 GT 에 없다** (2026-12-14 에 68 공정의 라벨과 겹쳐 봤다 — 가장 높은 IoU 가 0.56 · 0.12) —
  그래서 사진 틀에서의 자리는 확인하지 못했다 (PR-2-1363 에서 맞춘 값을 mm 로 옮겨 그대로 쓰면 부품이 틀 안에 놓인다 — 사진 화소 = 12.508 × (STL 의 y, mm) · 12.214 × (STL 의 x, mm) 에 그 맞춤의 원점). `BH` 의 단면에는 부품 둘레에 1 – 2 화소짜리 점이 흩어진 층이 있다 (지지대로 보인다).
  **이 폴더를 읽는 저장소의 코드는 학습용 생성 데이터셋을 만드는 `experiments/generators/gen_dataset/make_slicing_dataset.py` 하나다** (2026-12-14 — 바로 아래의 "생성 데이터", §4). 그 밖에 읽은 것은 그림 폴더의 점검 스크립트들이다
  (`experiments/generators/gen_label/only_se_rs/figures/map_s512/hbnu_slicing_2026-12-03/code/slicing_maps.py` — 단면 10 장으로 결함 맵을 만들어 본 것, §4 의 gen_label/only_se_rs · `experiments/generators/figures/slicing_pipeline_*/code/`). 컨테이너에서는 `Data/HBNU` 째로 read-only 로 보인다 (2026-12-10 부터).
- **생성 데이터** (2026-12-14, 사용자 요청 — "Data/ 폴더 안에 새로운 폴더 만들어서 학습용 생성데이터를 만들거야"): `Data/Generated/` (repo 안 — `.gitignore` 의 `/Data/`). **진짜 사진도 사람의 라벨도 아니다** — 생성 모델 둘이 만든 레이어다 (사진의 화소는 모델이 그린 것, 라벨은 그 사진을 그릴 때 준 결함 맵 — 2026-12-15 부터 하나가 다르다: IS · PS 의 범위 안에 든 부품, 아래 ⑦).
  지금 하나 — `Generated_Dataset_slicing500_no_spatter_pbf-2026.11/` (500 레이어 · 830 MB): 위의 슬라이싱 내보내기 셋에서 고른 단면 500 장 (`downskin4` 91 · `BH` 292 · `veltzparts` 117) → 결함 맵 (`gen_label/dscnn_pretrain_gt_finetune` 의 `finetune_gt_s512`, guidance 4 + 결함 생성 규칙 전부, **Spatter 는 뺐다** — 스위치를 끄고 그리는 단계마다 그 채널을 끈다)
  → 사진 두 장 (`gen_photo/ornl_hbnu_gt` 의 `fill_w256_cond_gtall`, 진짜 화소 없이 `frame=False`, 장비 `hbnu_mc2`, guidance 2). 1036², 클래스 `pbf-2026.11` (Spatter 0 px · 미레이블 없음), 리코팅 축이 가로.
  구성은 사람 GT 데이터셋과 같다 (`visible/{0,1}/{id}.png`, `annotations/{id}.npy`, `index.csv`, `classes.json` + `manifest.json` · `selection.json` · `layer_stats.csv` · `meta/`) — v6 의 로더와 v7 의 생성 세트 읽기 (`--synth-set <폴더 경로>` — `process_code` 가 `synth_<내보내기>`) 가 500 장을 읽는다.
  **이 데이터로 학습한 분할 모델은 하나다 — v7 의 `gen500leak`** (2026-12-15, 사용자 요청으로 Claude 가 띄웠다. 기존 GT 103 장 + 이 500 장을 라벨 그대로, 몫 0.3, `inlayer` · seed 42). 사진 모델이 검증 레이어를 봤으므로 v7 의 학습에 `--allow-leak` (2026-12-15 에 더한 스위치 — 주지 않으면 전처럼 멈춘다) 을 주고 돌린 **빠른 확인이고 점수는 증거가 아니다**:
  기존 GT 22 장 0.467 → 0.482 (오른 것은 거의 IS 하나 — IS 를 빼면 0.502 → 0.494), HBNU 43 장 (v9 의 fold 0) 0.102 → 0.148 (RS · SE · SP · OM 이 오르고 PS 가 내렸다. 진짜 HBNU GT 를 섞은 J 는 0.218). 기록: `experiments/segmentation/v7_aug/figures/vitb14_reg_dpt_dual_sz1036_10cls_v7-gen500leak-s42/README.md`. 다음 걸음 (검증을 뺀 사진 모델로 다시) 은 사용자의 답 전이다.
  **사용자가 준 조건은 셋이고** (규칙은 그대로 · Spatter 제외 / 슬라이싱 데이터셋 셋에서 무작위로 · 모양이 겹치지 않게 띄엄띄엄 · 파트 면적이 너무 작은 것 제외 / 500 레이어) **그 밖의 값은 Claude 가 정했다** (면적의 문턱 = 판의 1% · 간격 3 층 · 겹침 IoU 의 문턱 0.90 → 0.99 · 스위치는 HBNU 사람 GT 의 빈도대로 · SE / OM 의 쪽 · 밝기 입력 · 두 모델과 guidance · 폴더의 이름 — 사용자의 확인 전).
  **쓰기 전에 알아 둘 것**: ① 사진 모델이 사람 GT 324 레이어를 전부 학습했다 — `manifest.json` 의 `valid_folds` 가 비어 있고, **이 데이터를 넣은 모델은 사람 GT 의 검증 fold 로 잴 수 없다** (v7 의 학습은 fold 실행에 넣으면 멈춘다. 전부 학습에는 넣을 수 있다).
  ② 모양이 뚜렷이 다른 단면이 500 장은 없었다 — 겹침 0.99 미만으로 고른 것은 291 장, **209 장 (BH 186 · downskin4 23) 은 단면이 층마다 같은 구간에서 3 층 이상 띄워 채웠다** (문턱을 0.5% 로 낮추면 겹침 없이 채워지지만 336 장이 부품이 아주 작은 `veltzparts` 가 된다).
  ③ 켠 IS 105 장은 전부 판의 40.0% · 켠 PS 59 장은 전부 20.0% 다 (규칙 U2 — IS 의 칸은 규칙을 거치며 15 배가 됐다). **그런데 사진에서 IS 는 분말과 거의 같고 (밝기 차 +4) RS 는 보이지 않는다 (0, 416 장)** — 사진에서 뚜렷한 것은 SE (도포 직후 +26 — 고치기 전 +21) 와 OM (용융 직후 −55) 이다.
  ④ 스위치와 라벨이 어긋난 레이어 105 장 (`index.csv` 의 `flags` — 켰는데 없다 43 건 · 껐는데 있다 81 건. 라벨은 그려진 것이라 사진과는 맞는다. 모델이 그린 것으로만 센다 — ⑦ 의 드러난 부품으로 칠한 SE 는 넣지 않는다). ⑤ RH 7 장 · DB 29 장뿐이다 (HBNU 에 적다). ⑥ 부품이 진짜보다 밝다 (용융 직후 사진의 부품 − 분말 +77, 진짜 HBNU +20 – +30).
  **⑦ 고친 오류 — IS · PS 영역 안의 부품이 도포 직후 사진에서 드러나지 않았다** (2026-12-15 에 사용자가 찾았다: "IS 나 PS 범위에 파트영역이 포함될 경우, Deposition 이미지에서는 그 겹쳐진 영역의 파트 부분은 드러나야 정상". **같은 날 고쳤다**):
  진짜 사람 GT 에서는 넓은 IS · PS 영역 안의 부품이 도포 직후에도 용융 직후만큼 보이는데 (드러난 정도 0.9 – 1.0 — 기존 GT 는 그 부품을 SE 로, HBNU 는 대부분 Printed 로 칠했다) 처음 만든 데이터에서는 분말에 덮인 것처럼 그려져 있었다 (0.04 – 0.06).
  까닭: 규칙이 IS · PS 를 분말 칸에만 칠해 (T1) 범위 안의 부품 칸이 Printed 로 남고, 사진 모델은 라벨 맵만 본다. 고치는 길 둘을 여섯 장에서 시험했다 (범위 안의 부품을 라벨에서 SE 로 바꿔 다시 그린다 → 0.38 – 1.00, 용융 직후 사진도 바뀐다 / 도포 직후 사진의 그 화소를 용융 직후 사진의 것으로 바꾼다 → 1.0, 나머지는 그대로).
  **사용자의 답: "드러난 부품을 Super Elevation 으로 다시 칠해줘"** → 규칙 U4 ("드러난 부품" — §4 의 `gen_label/rules`) 로 넣고 `make_slicing_dataset.py expose` 로 걸었다: **125 장** (IS 의 범위 104 · PS 의 범위 35) 에서 범위 안의 부품 화소를 **라벨은 Printed → SE (4,956,280 화소), 도포 직후 사진의 그 화소는 용융 직후 사진의 것** 으로 (둘레 3 화소만 섞는다. 사진 모델은 다시 돌리지 않았다).
  드러난 정도 0.04 – 0.06 → **1.01 – 1.04**, SE 의 몫 0.22% → 1.14% (있는 레이어 330 → 400 장 — **SE 화소의 81% 가 이 규칙이 칠한 것**), Printed 8.87% → 7.94%. 용융 직후 사진 500 장 · 그 밖의 화소 · 다른 클래스 · `flags` 는 그대로다. `index.csv` 에 `exposed_se_px` 열이 생겼다.
  고치기 전의 파일 (125 장의 `visible/1` · `annotations` · `meta` 와 옛 표) 은 `cache/gen_dataset/<데이터셋>__before_expose/` (167 MB). **사용자가 정한 것은 그 부품의 라벨 (SE) 이고, 사진을 고치는 길 (화소를 옮긴 것) · 작은 조각까지 전부 바꾼 것 (그래서 122 가 아니라 125 장) · 그 자리의 SE · OM 을 둔 것은 Claude 가 정했다 (사용자의 확인 전).**
  남은 것: 드러난 부품이 도포 직후 사진에서 용융 직후 사진과 화소까지 같다 (진짜는 잡음이 다르다) · 범위 안의 부품에 갇힌 분말 홈은 Powder 그대로다. 점검 · 고친 뒤의 확인: `experiments/generators/gen_dataset/figures/<데이터셋>/code/exposed_part_check_2026-12-15/README.md` (규칙이 놓은 영역의 범위 `front_extents.npz` 도 거기 있다 — 맵 단계를 같은 seed 로 다시 돌리면 고치기 전의 라벨 500 장이 그대로 나온다).
  자세한 것은 그 폴더의 `README.md`, 만드는 코드는 `experiments/generators/gen_dataset/` (§3 · §4), 미리보기 · 수치는 그쪽의 `figures/` 에 있다 (데이터 폴더에는 데이터만 둔다). compose 에는 이 폴더를 따로 적지 않았다 (repo 의 일부로 보인다).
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
합성 세트는 gen_photo/only_ornl_gt 의 compose 가 만들고 점검한다: `cd experiments/generators/gen_photo/only_ornl_gt/docker` 에서 `GENAUG_PHASE=synth` (GPU 2 · 3 으로 600 장에 70분) · `GENAUG_PHASE=check` (K1–K6, GPU 1대 약 10분). `experiments/generators/gen_photo/only_ornl_gt/docker/README.md` 참조.
`DEFSEG_V7_SYNTH_SET` 에는 repo 안의 폴더 경로도 준다 (`Data/Generated/<데이터셋>`, 2026-12-15 — 검증이 새는 세트는 `DEFSEG_V7_EXTRA=--allow-leak` 이 있어야 fold 실행에 들어간다). v6 · v7 의 fold 실행을 HBNU 검증 43 장에서 채점하려면 `python -m DefSeg_AM.experiments.segmentation.v9_staged.inference.evaluate_cv --run-name <run> --fold 0 --data hbnu` (GPU 1대, 1 – 2분).
v8 은 `cd experiments/segmentation/v8_norm/docker` 에서 `DEFSEG_V8_PHASE = norm | check | cv | eval | compare` (기본값 없음, compose 프로젝트 이름 `defseg-v8`). 꼬리표 (`DEFSEG_V8_VARIANT`, 기본 `B`) 가 보정의 종류이자 보정 세트를 고른다 (`B` → `b115` 밝기 맞춤, `BL` → `bl115` 밝기 맞춤 + 조명 제거, `raw` → 보정 없음 — 스모크용). `norm` = 보정 세트 만들기 (CPU, 세트 하나에 약 4분 — 셋 다 2026-11-25 에 만들어 두었다), `check` = 0단계 (GPU 1대, 3분 30초 — 기준선 모델에 밝기를 옮긴 사진 · 가짜 조명을 얹은 사진을 넣어 본다), `cv` = fold 학습 → 채점 → 비교 표. 학습의 주 실행은 `DEFSEG_V8_PHASE=cv DEFSEG_V8_VARIANT=B DEFSEG_V8_RUNS="42:inlayer 42:loso_L21"` 이다 (2회, 약 4시간, GPU 4대 — 사람 GT 만 학습한다). `compare` 는 기준선 (v7 의 `N`) 과 한 표로 모은다 (GPU 불필요). `experiments/segmentation/v8_norm/docker/README.md` 참조.
DSCNN 재구현 (`experiments/segmentation/dscnn/`, 아래 §4) 은 `cd experiments/segmentation/dscnn/docker` 에서 `DSCNN_PHASE = selftest | cv | train | eval | compare | ornl_compare` (기본값 없음, compose 프로젝트 이름 `defseg-dscnn`, **GPU 1대** — 기본 2 번).
`cv` = fold (`DSCNN_FOLDS`, 기본 `inlayer`) 학습 → 채점 (원본 해상도 + 1036²). 100 epoch (155,000 step) 에 RTX 5090 한 대로 2시간 16분이 걸렸다.
**생성 데이터를 섞은 학습** (2026-12-17 — 코드 · 짧은 시험까지, 풀런은 아직): `DSCNN_PHASE=cv DSCNN_TAG=sqrtw-gen500leak DSCNN_SYNTH_SET=Data/Generated/Generated_Dataset_slicing500_no_spatter_pbf-2026.11 DSCNN_EXTRA="--class-weight sqrt_inv --allow-leak"` (GPU 1대, 두 시간 반 안팎 — 기존 GT 103 장과 생성 데이터 500 장을 학습한다. 견줄 기준선은 `sqrtw`). `DSCNN_SYNTH_SET` 을 주지 않으면 전처럼 사람 GT 만이다. `cv` · `eval` 은 `inlayer` 의 모델을 HBNU 검증 43 장에서도 채점한다 (`evaluate --data hbnu`).
클래스 가중치는 기본이 논문의 것이고, `DSCNN_TAG=sqrtw DSCNN_EXTRA="--class-weight sqrt_inv"` 를 주면 v6 의 것으로 돈다 (두 실행을 함께 돌리려면 `docker compose -p defseg-dscnn-b` 로 프로젝트 이름을 달리 준다). `compare` 는 검증 레이어에서 정답 · DSCNN 재구현 · v4 · v5 · v6 · v7 을 나란히 그리고 표를 낸다. `ornl_compare` 는 ORNL 무작위 레이어에서 DSCNN (ORNL 이 배포한 예측) · DSCNN 재구현 · v4 · v5 · v6 · v7 을 나란히 그린다 (`experiments/segmentation/dscnn/scripts/compare_ornl.py`, 참고용 — 그림은 v7 의 비교 옆 `experiments/segmentation/v7_aug/figures/<v7 run>/v6/cv/<fold>/ornl_random20_last_dscnn_reimpl_<꼬리표>/`). `experiments/segmentation/dscnn/docker/README.md` 참조.
v9 는 `cd experiments/segmentation/v9_staged/docker` 에서 `DEFSEG_V9_PHASE = s1data | check | train | fit` (기본값 없음, compose 프로젝트 이름 `defseg-v9`). 먼저 gen_photo/only_ornl_gt 의 compose 로 그려 넣기 세트를 만든다 — `cd experiments/generators/gen_photo/only_ornl_gt/docker && GENAUG_PHASE=insert docker compose up -d --build` (GPU 2 · 3 으로 2시간 40분, 학습이 아니다 — 끊기면 같은 명령을 다시 준다). 그다음 `DEFSEG_V9_PHASE=train docker compose up -d --build` 가 S1 의 데이터셋을 만들고 (CPU) 세트를 점검한 뒤 (경고만) S1 → S2 → S3 을 차례로 학습한다 (GPU 4대, 약 6시간. **S1 은 생성 데이터와 DSCNN 예측을, S2 · S3 은 사람 GT 를 학습한다**). 끝난 단계는 건너뛴다 (`DEFSEG_V9_STAGES` 로 단계를 고르고 `DEFSEG_V9_FORCE=1` 로 다시 돈다). 배포할 모델은 `checkpoints/vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S3/full/last.pt` 다. `fit` 은 그 모델을 학습에 쓴 레이어에서 채점한다 (성능이 아니다). **교차검증 — 기준선 실험** 은 `DEFSEG_V9_PHASE=cv` 다 (2026-11-29): `DEFSEG_V9_FOLDS` (기본 `0`) 의 fold 마다 `DEFSEG_V9_CONFIGS` (기본 `J S GS`) 의 구성을 학습 → 그 fold 의 검증 몫 둘 (HBNU · 기존 GT) 채점 → 비교 표 (`experiments/segmentation/v9_staged/figures/compare/sz1036/cv_compare.md`). GPU 4대, fold 0 은 약 8시간 (J 2 + S 2 + GS 4), fold 1 – 4 는 각각 약 10시간 — 세 구성 모두 사람 GT 를 학습하고, 생성 데이터를 배운 것은 GS 의 S1 (전부 학습 때의 모델을 그대로 쓴다) 뿐이다. `cv_eval` = 채점 · 표만, `compare` = 표만 (GPU 불필요), `folds` = fold 목록 확인. `experiments/segmentation/v9_staged/docker/README.md` 참조.
결함 맵 생성 모델 (`experiments/generators/gen_label/only_se_rs/`, 아래 §4) 은 `cd experiments/generators/gen_label/only_se_rs/docker` 에서 `GEN_LABELMAP_PHASE = scan | pool | train | sample` (기본값 없음, compose 프로젝트 이름 `defseg-labelmap`, 기본 GPU 2 · 3). `train` = 라벨 풀이 없으면 만들고 (CPU 30초) 30,000 step 을 학습한다 (GPU 2대로 약 1시간 반 — **사람 GT 의 라벨 맵 254 장 + ORNL 빌드의 DSCNN 예측 가운데 SE 가 나온 층 44 장을 한 풀에 섞어 학습한다** (생성 데이터는 쓰지 않는다). 사람 GT 만으로는 `GEN_LABELMAP_EXTRA="--sources legacy hbnu --run-name map_s512_gt"`. 풀런 `map_s512` 는 2026-12-02 저녁에 한 번 돌았다 — 90.7분, 사용자의 요청으로 Claude 가 띄웠다. 결과는 §4). `scan` = DSCNN 예측에서 SE 가 나온 층을 다시 고른다 (CPU 1분 반 — 목록 `experiments/generators/gen_label/only_se_rs/splits/dscnn_se_v1.json` 이 저장소에 있어 규칙을 바꿨을 때만 돌린다). 2,500 step 마다 표본 시트 (`experiments/generators/gen_label/only_se_rs/figures/map_s512/samples/`) 와 암기 수치 (`samples.csv`) 를 낸다. `sample` = 학습된 모델로 시트를 다시 그린다 (GPU 1대, 15초). `experiments/generators/gen_label/only_se_rs/docker/README.md` 참조.
결함 맵 생성 모델의 **8 클래스판** (`experiments/generators/gen_label/all_8_defects/`, 아래 §4 — 2026-12-03) 은 `cd experiments/generators/gen_label/all_8_defects/docker` 에서 `GEN_LABELMAP_C8_PHASE = scan | pool | train | sample` (기본값 없음, compose 프로젝트 이름 `defseg-labelmap-c8`, 기본 GPU 2 · 3). phase 의 뜻은 `gen_label/only_se_rs` 와 같다. `train` = 30,000 step (GPU 2대로 약 1시간 반 — **`gen_label/only_se_rs` 와 같은 298 장 (사람 GT 254 + DSCNN 예측의 SE 층 44) 을 한 풀에 섞어 학습한다**. 생성 데이터는 쓰지 않는다). 라벨 풀은 2026-12-03 에 만들어 두었다 (CPU 26초). **풀런 `map_c8_s512` 은 2026-12-03 밤에 돌았다** (사용자가 띄웠다, 101분 — 결과는 §4). `sample` 에 `GEN_LABELMAP_C8_EXTRA="--guidance 4"` 를 주면 그 값으로 시트를 그린다. `--rules` 를 더 주면 결함 생성 규칙 (`experiments/generators/gen_label/rules/` — §4) 을 참고해 그린다 (`GEN_LABELMAP_C8_EXTRA="--rules --guidance 4"`, 기본은 끔. 2026-12-13). DSCNN 층에서 받는 결함은 `GEN_LABELMAP_C8_EXTRA="--dscnn-classes …"` 로 고른다 (기본은 Spatter 를 뺀 RS · RH · SE · OM · DB). 스모크는 `docker compose -p defseg-labelmap-c8-smoke up --build --exit-code-from defseg-am-labelmap-c8`. `gen_label/only_se_rs` 의 학습과 함께 띄우지 않는다 (둘 다 GPU 2 · 3 에 한 대당 16 GB). `experiments/generators/gen_label/all_8_defects/docker/README.md` 참조.
결함 맵 생성 모델의 **두 단계 학습판** (`experiments/generators/gen_label/dscnn_pretrain_gt_finetune/`, 아래 §4 — 2026-12-13) 은 `cd experiments/generators/gen_label/dscnn_pretrain_gt_finetune/docker` 에서 `GEN_LABEL_PRETRAIN_PHASE = pool | pretrain | finetune | all | scratch | sample | check` (기본값 없음, compose 프로젝트 이름 `defseg-label-pretrain`, 기본 GPU 2 · 3). `all` = `pretrain` → `finetune` 을 이어서 (30,000 + 30,000 step, GPU 2대로 약 3시간 반 — **1 단계는 ORNL 빌드 B2 – B5 의 DSCNN 예측 (pseudo label) 을 모든 층 13,982 장, 2 단계는 사람 GT 의 라벨 맵 254 장을 학습한다**. 생성 데이터 · 사진은 쓰지 않는다). 끊기면 같은 명령을 다시 준다 (끝난 단계는 건너뛰고 끊긴 단계는 이어 돈다). `scratch` = 견줄 실행 — 2 단계와 같은 자료 · 설정으로 1 단계의 가중치 없이 처음부터 (약 1시간 45분, 사람 GT 만 학습한다). `check` = 뺀 레이어 점검 (GPU 1대 2분 — 뺀 사람 GT 65 장의 배치로 맵을 만들어 Spatter 의 모양 · 결함의 양을 진짜 · `map_c8_s512` 와 견준다. `GEN_LABEL_PRETRAIN_EXTRA="--run-name scratch_gt_s512"` 로 모델을 고른다). `pool` = 풀 둘 (사람 GT 14초 · DSCNN 예측 6분, CPU — 2026-12-13 에 만들어 두었다). **같은 이름의 실행이 있으면 학습은 덮어쓰지 않고 멈춘다** (`--resume` · 다른 `--run-name`). 1 단계는 GPU 한 대에 19.1 GB 를 쓴다 (풀 3.7 GB 를 GPU 에 올린다) — 다른 생성 모델의 학습과 함께 띄우지 않는다. **`all` 은 2026-12-13 밤에 돌았다** (사용자가 띄웠다, 1 단계 93.5분 · 2 단계 97.4분 — 결과는 §4). **`scratch` 는 아직 돌지 않았다.** 스모크는 `GEN_LABEL_PRETRAIN_PHASE=all NPROC=1 NVIDIA_VISIBLE_DEVICES=3 GEN_LABEL_PRETRAIN_EXTRA=--quick docker compose -p defseg-label-pretrain-smoke up --build --exit-code-from defseg-am-label-pretrain`. `experiments/generators/gen_label/dscnn_pretrain_gt_finetune/docker/README.md` 참조.
사진 생성 모델의 **HBNU 판** (`experiments/generators/gen_photo/ornl_hbnu_gt/`, 아래 §4 — 2026-12-11 에 `gen_photo/only_ornl_gt` 에서 갈랐다) 은 `cd experiments/generators/gen_photo/ornl_hbnu_gt/docker` 에서 `GEN_PHOTO_HBNU_PHASE = selftest | train | sample` (기본값 없음, compose 프로젝트 이름 `defseg-photo-hbnu`, 기본 GPU 2 · 3. `gen_photo/only_ornl_gt` 에서 그대로 가져온 `canvas | q0 | synth | insert | check` 도 있다 — README 의 "가져온 phase"). `train` = 인자 없이 주면 풀런 `fill_w256_cond_gtall` 의 설정이다 (100,000 step, GPU 2대로 약 8시간 반 — **사람 GT 324 레이어 (기존 GT 125 + HBNU 199) 의 사진과 주석 없는 ORNL 배경을 학습한다**. 생성 데이터는 쓰지 않는다). **그 모델이 이미 있어서 인자 없는 `train` 은 FATAL 로 멈춘다** — 이어 돌리려면 `GEN_PHOTO_HBNU_EXTRA=--resume`, 새로 학습하려면 `--run-name` 을 달리 준다 (fold 0 의 검증을 뺀 모델: `GEN_PHOTO_HBNU_EXTRA="--holdout hbnu_f0 --run-name fill_w256_cond_hbnuf0"` — 돌지 않았다). `sample` = 학습된 모델로 표본 시트 (GPU 1대, 1–2분). 스모크는 `GEN_PHOTO_HBNU_PHASE=train NPROC=1 NVIDIA_VISIBLE_DEVICES=3 GEN_PHOTO_HBNU_EXTRA=--quick docker compose -p defseg-photo-hbnu-smoke up --build --exit-code-from defseg-am-photo-hbnu`. `gen_photo/only_ornl_gt` 의 학습과 함께 띄우지 않는다 (둘 다 GPU 2 · 3 에 한 대당 24 GB). **`gen_photo/only_ornl_gt` 의 compose (`GENAUG_PHASE`) 는 이제 기존 GT 만 학습한 모델 `fill_w256` 의 것이다** — v7 의 합성 세트 · v9 의 그려 넣기 세트는 전처럼 그쪽이 만든다. `experiments/generators/gen_photo/ornl_hbnu_gt/docker/README.md` 참조.
**학습용 생성 데이터셋** (`experiments/generators/gen_dataset/`, 아래 §4 — 2026-12-14) 은 compose 가 없다 — repo 의 부모 폴더에서 `PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B -m DefSeg_AM.experiments.generators.gen_dataset.make_slicing_dataset <단계>` 를 호스트에서 준다. 단계는 `select` (단면을 고르고 레이어마다의 조건을 정한다 — CPU 16초) → `generate [--shard i/n]` (그린다 — `CUDA_VISIBLE_DEVICES=3` 처럼 GPU 를 골라 준다. 레이어당 21초 · 한 대에 6.4 GB, 500 장에 GPU 두 대로 88분. **학습이 아니라 그리기다**) → `finalize` (표 · 기록 · 그림 — CPU 1분). 끊기면 같은 `generate` 를 다시 준다 (끝난 묶음은 건너뛴다). **`select` 는 `selection.json` 이 있으면 멈춘다** (`--overwrite` — 다시 고르면 만든 레이어와 어긋나므로 만든 것을 지우고 시작한다). 다른 폴더에 시험해 보려면 `--out <폴더> --fig <그림 폴더>` 와 `generate --limit 1`. 단계가 하나 더 있다 — `expose` (2026-12-15): 규칙 U4 (드러난 부품) 를 넣기 전에 만든 데이터셋에 그 규칙을 건다 (맵 단계만 같은 seed 로 다시 돌린다 — GPU 한 대, 500 장에 8분. 다시 만든 라벨이 저장한 것과 다르면 멈춘다 · 고치기 전의 파일은 `--backup` 폴더에 · 끝나면 `finalize` 를 다시). 지금의 `generate` 는 그 단계를 스스로 거치므로 새로 만든 데이터셋에는 `expose` 가 할 일이 없다. `experiments/generators/gen_dataset/README.md` 참조.
v5 와 v6 의 compose 는 프로젝트 이름이 같아 (`docker`) `up` 할 때 orphan 컨테이너 안내가 나온다 — `--remove-orphans` 를 붙이면 상대 버전의 컨테이너와 로그가 지워지므로 붙이지 않는다.

GPU 선택 주의 (2026-11-16 확인): v3 · v4 의 compose 는 `deploy.resources.reservations.devices (count: all)` 블록 때문에
`NVIDIA_VISIBLE_DEVICES` 를 무엇으로 주든 컨테이너에 GPU 4개가 다 보이고 프로세스가 GPU 0 부터 올라간다. v5 · v6 compose 는 그 블록을 빼서
지정이 실제로 먹는다. GPU 0·1 에는 서빙 컨테이너 (`defsegam-api-v4`, `diva-sam-service`) 가 떠 있으므로 스모크는 GPU 2·3 에서 돌린다.

버전 간 비교 figure 는 repo 루트 `scripts/` 에서:
`python -m DefSeg_AM.scripts.compare_v3_v4_multi_build` 등 (역시 CWD = repo 의 부모 폴더).
**모든 버전을 한 그림에 놓는 비교 둘** (2026-11-29, 저장소 루트의 `scripts/` — DSCNN 재구현 · v4 · v5 · v6 · v7 · v8 · v9 의 열. 모델을 고르는 인자는 둘이 같다: fold 로 배운 모델은 `--fold inlayer` 의 것, v9 는 `--v9-stages S3`,
`--dscnn-tags "" sqrtw` · `--v9-stages S2 S3` 로 열을 더한다. GPU 한 대):
- `python -m DefSeg_AM.scripts.compare_gt_all [--data legacy|hbnu]` — **사람 GT 와 나란히**. `legacy` (기본) = 기존 GT 의 `inlayer` 검증 22 레이어 (40초. `experiments/segmentation/dscnn/scripts/compare_gt.py` 에 v8 · v9 의 열을 더한 것 — 같은 모델의 수치는 그쪽과 같다),
  `hbnu` = HBNU GT 199 레이어 전부 (약 6분, 40쪽). 결과는 `experiments/segmentation/figures/compare_gt_all/{inlayer_val22_last, hbnu_all199_last}/{pages/, overview.png, summary.md, summary.json}`.
  **이 레이어를 학습에서 본 모델은 표에 † 로 적힌다** — legacy 는 v4 와 v9 (S3), hbnu 는 v9 (S3) 뿐이다 (나머지는 HBNU 를 배운 적이 없다).
- `python -m DefSeg_AM.scripts.compare_ornl_all` — **ORNL 빌드의 무작위 레이어** (빌드마다 4 장, 사람 GT 가 없다) 에서 ORNL 이 배포한 DSCNN 예측을 기준 열로 놓고 나란히 그린다 (`experiments/segmentation/dscnn/scripts/compare_ornl.py` 에 v8 · v9 의 열을 더한 것, 같은 레이어).
  점수가 아니라 모델끼리의 비교다 — DSCNN (ORNL) 과의 화소 일치 · 클래스별 비율 · CAD 겹침을 낸다. 결과는 `experiments/segmentation/figures/compare_ornl_all/inlayer_random20_last/`.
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
            # 전수 학습 (`full/last.pt`, 114분) 과 ORNL 5 빌드 무작위 100 레이어 비교 (`experiments/segmentation/v6_diva/figures/<run>/v6/full/ornl_random100_last/`) 도 2026-11-18 에 끝났다. 결과와 읽는 법은 `experiments/segmentation/v6_diva/RESULTS_v6.md` (§1 P0 · §2 전수 학습 · §3 ORNL 비교).
            # 첫 실험 P0 = inlayer (v5 inlayer fold 와 같은 22 레이어를 검증으로 — experiments/segmentation/v6_diva/splits/legacy_inlayer_v1.json). v5 와 달라진 것은 클래스 체계와 Copy-Paste 의 위치 규칙.
            # DIVA 내보내기를 읽는 쪽 (diva_export · build_cache · split) 은 내보내기가 온 뒤 P1 에서 만든다 — 아직 없다
  v7_aug/     # v6 + 학습 데이터에 "합성 레이어" 도메인 하나 (PLAN_v7.md). 합성 레이어 = gen_photo/only_ornl_gt 의 생성 모델이 라벨 맵으로 그린 사진 두 장 (대상 클래스 RS · DB · SE · RH).
            # **v6 를 복사하지 않고 임포트한다** (2026-11-18 사용자 결정 — 아래 의존 규칙의 예외). v7 에 있는 것은 더하는 것뿐이다: config_v7.py, data/synth_domain.py,
            # training/train.py (v6 의 train.py 를 복사해 고친 하나뿐인 사본), scripts/compare_runs.py, docker/. 채점 · 요약은 v6 의 모듈을 --run-name 으로 부른다.
            # 2026-11-19 현재: 합성 없는 기준선 다섯 번이 끝났다 (`inlayer` seed 42 · 43 · 44 의 T 0.453 · σ 0.0042, `loso_L21` seed 42 · 43 · 44 의 T 0.173 · σ 0.0149 — `experiments/segmentation/v7_aug/figures/compare/sz1036/`).
            # 합성 세트 `cache/genaug/sets/w600_v1` (600 장) 도 그날 만들었다 (관문 K2 – K4 통과, K1 의 사용자 확인이 남았다 — PLAN_v7 의 "구현 상태"). 합성을 넣은 풀런 (꼬리표 W, seed 42) 도 그날 두 fold 에서 끝났다: T 는 두 fold 모두 기준선과 같다 (`inlayer` 0.447, `loso_L21` 0.171). `inlayer` 에서 RS 가 올랐고 (0.260 → 0.306) DB 가 내렸으며,
            # `loso_L21` 에서는 SP 가 0.196 → 0.064 로 내려가 부작용 판정이다 (PLAN_v7 의 "구현 상태 → 주 실험의 결과"). 다음 실행은 정하지 않았다.
            # 판정은 사람 GT 의 두 fold — inlayer 와 loso_L21 — 로 한다 (2026-11-19 사용자 결정, PLAN_v7 §7 의 V12. 2026-11-18 에는 inlayer 만 쓰기로 했다가 바꿨다). 그 밖의 fold 에는 합성 세트를 넣을 수 없다
            # (세트의 manifest.json 의 valid_folds 를 학습 스크립트가 확인하고 멈춘다). gen_photo/only_ornl_gt 를 임포트하지 않고 합성 세트 폴더만 읽는다. run 이름은 …_10cls_v7-<꼬리표>-s<seed>, 그림은 `experiments/segmentation/v7_aug/figures/<run>/v6/…` 에 쌓인다 (v6 코드가 폴더를 만든다 — 안쪽의 `v6/` 는 그래서 낀다. 어느 실험의 `figures/` 인가는 run 이름의 `_v7` 이 정한다)
  v8_norm/    # v6 + 입력 사진의 전처리 둘 — 소스 (장비) 마다 밝기를 115 로 옮기는 것 (꼬리표 B) 과 조명 얼룩을 지도로 나누는 것 (꼬리표 BL) (PLAN_v8.md). 생성 데이터는 쓰지 않는다.
            # **v6 · v7 을 임포트한다** (PLAN_v8 §7 의 D1 — 사용자의 확인 전). 학습 · 채점 코드에 변환을 끼워 넣지 않고, 보정한 사진을 **보정 세트** (`cache/v8_norm/<이름>/`) 로 저장해 두고
            # 얇은 껍데기 (`experiments/segmentation/v8_norm/training/train.py`, `experiments/segmentation/v8_norm/inference/evaluate.py`) 가 v6 설정의 `LEGACY_PBF_ROOT` 를 그 프로세스 안에서만 보정 세트로 바꾼 뒤 v7 의 학습 · v6 의 채점을 그대로 부른다.
            # 통계 (소스의 화소 중앙값, 도포 직후 사진으로 구한 2차식 조명 지도) 는 라벨 없이 구한다 (`experiments/segmentation/v8_norm/data/photo_norm.py`). 조명 지도는 안전 장치 셋 (레이어 10 장 · 크기 1% · 매끄러움 0.70) 을 지난 소스에만 쓴다 — 지금은 L21 · BJ21 뿐이다.
            # 2026-11-25 에 코드 · compose · 보정 세트 셋 (`b115` · `bl115` · `raw`) · 스모크 (보정 없는 세트 `raw` 로 돌리면 v7 의 N 실행과 loss 가 같다) · 0단계 (학습 없는 민감도 점검) 를 끝냈고, 2026-11-26 에 `B` 의 풀런 (seed 42, 두 fold) 이 끝났다.
            # 0단계의 결과 (`experiments/segmentation/v8_norm/figures/check/sz1036_s42/`, PLAN_v8 §9.3): `loso_L21` 은 밝기를 −40 … +60 단계 옮겨도 결함 mIoU 가 0.157 – 0.177 (seed 의 흔들림 안) — L21 의 낮은 점수는 밝기 탓이 아니다.
            # `inlayer` 는 밝게 하면 +0.018 까지 오르지만 거의 OM 한 클래스다. 가짜 조명은 최대 − 최소 10% 까지 점수를 움직이지 않는다 — 미리 정한 규칙대로 `BL` 은 돌리지 않았다.
            # **`B` 의 결과 (PLAN_v8 §9.5, `experiments/segmentation/v8_norm/figures/compare/sz1036/`): 밝기를 맞춰도 오르지 않았다** — 결함 mIoU `inlayer` 0.467 → 0.477 (문턱 0.487 아래), `loso_L21` 0.169 → 0.161 (문턱 안).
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
            # (I4 네 빌드 모두 0.99 이상. I2 — 기준선 모델이 넣은 결함을 그 클래스로 읽는 비율 — RH 0.84 · SE 0.81 · DB 0.77, 기준 0.60 에 못 미친 것은 B4 의 DB 0.50 하나. I3 — 빈 그리기를 결함이라 부르는 비율 2.11%, 그리기 전 2.73% — 오르지 않았다. `experiments/segmentation/v9_staged/figures/checks/ins_v1/insert_check.md`).
            # **세 단계 학습의 풀런은 2026-11-28 아침에 끝났다** (03:45 – 09:30, 단계마다 114분. 첫 시도 03:31 은 GitHub 의 504 로 백본을 읽다가 멈췄다 — §2 의 백본 항목).
            # 2026-11-29 에 단계별 모델을 두 사람 GT 에서 채점했다 (`experiments/segmentation/v9_staged/docker/README.md` 의 "풀런"). 결함 mIoU, 원본 해상도: **S3 (배포할 모델) 은 HBNU 0.824 — 학습한 레이어라 성능이 아니다 — 이고 기존 GT 0.153 이다 (S2 뒤에는 0.809 — S3 을 거치며 기존 GT 를 거의 잊었다. 사실상 HBNU 장비의 모델이다).**
            # HBNU 를 보지 않은 모델은 HBNU 에서 0.10 이다 (S2 0.101 · S1 없는 v6 전수 0.106 — S1 의 효과는 보이지 않는다. S1 만으로는 0.060). 채점 결과는 `experiments/segmentation/v9_staged/figures/<run>/v6/full/{fit-hbnu, fit-legacy, unseen-hbnu, nogt-legacy}_{native,resized}_last/` (v6 전수 모델의 것은 v6 의 run 폴더 — `experiments/segmentation/v6_diva/figures/…_10cls_v6/v6/full/unseen-hbnu_*`), 로그는 `logs/v9/`.
            # **2026-11-29 — 교차검증 (기준선 실험) 을 구현했다** (사용자 요청). 구성 셋: J (두 사람 GT 를 섞어 한 번에) · S (S2 → S3) · GS (S1 → S2 → S3). `config_v9.CONFIGS` 가 구성마다의 단계 순서를 갖는다.
            # fold k 는 `splits/cv5_v1/{legacy,hbnu,joint}_f<k>.json` 의 검증 목록을 뗀다 (`data/fold_lists.py` — v6 의 다섯 fold 와 `hbnu_cv5_v1.json` 을 v6 의 로더가 읽는 형식으로 옮겨 적은 것). 학습 껍데기 (`training/train.py --fold k`) 가 그 목록을 v6 의 fold 표에 `f<k>` 로 올리고 v7 의 학습을 부른다 — 실행은 `checkpoints/<run>/cv/f<k>/`.
            # J 는 v7 의 학습이 표본을 나열하는 함수를 "두 폴더를 이어 붙인 것" 으로 바꿔 넣는다 (HBNU 의 도메인 = `diva` — v6 의 두 도메인 추출 규칙이 그대로 걸린다). 구성 S 의 fold 0 의 S2 는 v6 의 `inlayer` 모델로 가는 링크다 (`--reuse`, 같은 학습).
            # 채점은 `inference/evaluate_cv.py` (v6 의 채점 함수 · 표본만 fold 목록에서), 표와 판정은 `scripts/compare_runs.py` (fold 를 합친 값 · 0.02 문턱 · 6 클래스 · 부작용). compose 스모크까지 확인했다. **풀런은 아직 돌지 않았다** — fold 0 부터 사용자가 띄운다.
            # 미리 채점한 것 (fold 0, 원본 해상도): S 의 S2 (= v6 `inlayer`) 가 기존 GT 0.467 (v6 의 값 그대로) · HBNU 0.10, GS 의 S1 이 기존 GT 0.04 · HBNU 0.05.
            # **2026-11-30 — fold 0 의 교차검증이 끝났다** (사용자가 띄웠다, 8시간 15분. `experiments/segmentation/v9_staged/figures/compare/sz1036/cv_compare.md`, 읽는 법은 `experiments/segmentation/v9_staged/docker/README.md` 의 "fold 0 의 결과"). 결함 mIoU · 원본 해상도 · 본 적 없는 레이어:
            # **HBNU 검증 43 레이어 — J 0.218 · S 0.179 · GS 0.181. 기존 GT 검증 22 레이어 — J 0.471 · S 0.092 · GS 0.139.** 잠정 판정 (fold 하나 · seed 하나): 생성 단계의 효과 없음 (GS − S = +0.002),
            # 섞어 학습 (J) 이 나눠 학습보다 HBNU 에서 높고 (+0.039 — IS · PS · SE) 기존 GT 도 지킨다 (v6 의 0.467 과 같다). **HBNU 의 본 적 없는 공정에서는 어느 구성이든 0.2 안팎이다 — 전부 학습한 모델 (GS) 의 0.824 는 성능이 아니었고, 그 구성의 본 적 없는 레이어 점수는 0.181 이다.**
            # S3 학습 중의 HBNU 검증 점수는 1,000 step 에 닿은 0.18 에서 오르지 않았다. 권한 것: J 로 전부 학습한 모델을 배포용으로 만든다 (`DEFSEG_V9_PHASE=train DEFSEG_V9_VARIANT=J DEFSEG_V9_STAGES=J`, 2시간 — 스모크 확인, 아직 돌지 않았다), J 만 fold 1 – 4 를 돌아 199 레이어 전부의 점수를 낸다 (8시간). 사용자의 답 전이다.
            # **2026-12-01 — 생성 데이터를 사람 GT 와 섞는 구성 둘을 더했다** (사용자 제안: "생성 데이터와 GT 를 모두 섞어서 학습해보는 건 어떨까"). `JGU` · `JGD` = J 에 그려 넣기 세트를 v7 의 합성 도메인으로 더 섞는다 (몫 0.3, 단계는 J 하나).
            # JGU 는 세트의 라벨 가운데 넣은 자리만 (`cache/v9_s1/ins_v1__none/` — 라벨이 2,000 화소에 못 미치는 951 장을 뺀 1,572 장), JGD 는 나머지 화소를 DSCNN 라벨로 채운 것 (`…__dscnn/`, S1 의 데이터셋) 을 쓴다.
            # `DEFSEG_V9_PHASE=cv DEFSEG_V9_CONFIGS="JGU"` (fold 0, 약 2시간) — fold 0 의 J 와 견준다. compose 스모크 확인, **풀런은 아직 돌지 않았다**. 스모크에서 "라벨 없는 장만 모인 배치의 loss 가 nan" 을 잡아 `dscnn_rest --rest none` 이 그런 장을 빼게 했다 (`config_v9.S1_MIN_LABELED_PX`).
            # 내 예상은 "효과가 작을 것" 이다 (v7 의 W 와 v9 의 GS 가 둘 다 그대로였고, 세트의 배경이 ORNL 장비라 HBNU 의 공정 다양성을 늘리지 않는다) — 권한 것은 JGU 하나.
            # **아직 없는 것**: fold 1 – 4, J 의 전부 학습, JGU · JGD 의 풀런, GS-U.
experiments/generators/ # ── 생성 모델 넷 (+ 2026-12-13 저녁에 더한 두 단계 학습 실험 `gen_label/dscnn_pretrain_gt_finetune` — 아래 나무의 그 항목) — **묶음 둘 아래에 둘씩 있다** (2026-12-13 에 한 겹 더 갈랐다 — 아래 "생성 모델의 묶음"): `gen_photo/` = 결함 맵 → 사진 두 장 (`only_ornl_gt` · `ornl_hbnu_gt`), `gen_label/` = 부품 배치 → 결함 맵 (`only_se_rs` · `all_8_defects`).
            # 옛 폴더 이름은 차례로 `gen_photo` · `gen_photo_hbnu` · `gen_labelmap` · `gen_labelmap_c8` 다 (산출물 폴더 · 환경변수 · compose 의 이름에는 옛 이름이 그대로 남아 있다). 2026-12-10 · 11 에 `experiments/generators/` 로 묶었고, 사진을 그리는 모델은 2026-12-11 에 폴더 둘로 갈랐다. 아래 네 항목은 이 폴더 안의 것이다
  gen_photo/only_ornl_gt/  # (**옛 이름 `genaug/` → `gen_photo/`** — 2026-12-01 에 `gen_photo/` 로 바꿨고 (아래의 결함 맵 모델과 헷갈리지 않게, 사용자 요청), 2026-12-13 에 묶음 `gen_photo/` 안의 `only_ornl_gt/` 가 됐다 — "기존 (ORNL) GT 만") **결함 맵 → 사진 두 장** 을 그리는 생성 모델 — **기존 GT 만 학습한 판 (모델 `fill_w256`)**.
            # **2026-12-11 — 사진을 그리는 생성 모델을 폴더 둘로 갈랐다** (사용자 요청: "기존 GT 만 학습한 것과 HBNU GT 까지 학습한 것 — 두 개 폴더로". 폴더를 복사해 코드도 각자 갖는 것과 그때의 이름 `gen_photo` / `gen_photo_hbnu` 도 사용자가 골랐다 — 지금의 이름 `gen_photo/only_ornl_gt` / `gen_photo/ornl_hbnu_gt` 는 2026-12-13 의 것이다).
            # 이 폴더는 `fill_w256` 의 것으로 남고, HBNU 사람 GT 까지 학습하는 판 (`fill_w256_cond_gtall`) 은 바로 아래의 `gen_photo/ornl_hbnu_gt/` 다. **이 폴더의 코드는 가른 날 그대로 두었다** (고친 것은 문서와 compose 의 안내문뿐) —
            # 그래서 HBNU 를 읽는 인자 (`--holdout hbnu_f0 | hbnu_all | gt_all` · `--cond`) 와 `draw_layers(frame=False)` 가 코드에는 남아 있다. 여기서는 쓰지 않는다 — 그 학습과 사진 생성 모델의 앞으로의 개발은 `gen_photo/ornl_hbnu_gt` 에서 한다.
            # 이 폴더에 남은 것: 모델 `checkpoints/genaug/fill_w256/`, 그것으로 만든 그려 넣기 세트 `cache/genaug/sets/ins_v1` (v9 의 S1 이 쓴다 — `GENAUG_PHASE=insert`), 그림 `figures/{fill_w256, sanity, sets, q0}/`, 공용 배경 캐시를 만드는 `canvas` phase.
            # **주의 — 이 폴더의 `train` 은 같은 이름의 run 을 묻지 않고 덮어쓴다**: 인자 없는 `GENAUG_PHASE=train` 은 `fill_w256` 을 덮어쓴다 (run.json · curve.csv 는 바로, 가중치는 5,000 step 의 첫 저장에서). 다시 학습할 때는 `--run-name` 을 달리 준다 (`fill_w256` 과 같은 조건은 `--edge-frac 0.05` — 기본값이 2026-12-03 에 0 으로 바뀌었다).
            # 버전이 아니다 — 결함 인페인팅 확산 모델로 학습 데이터를 늘리는 실험 (PLAN_GENAUG.md). 의존은 common 뿐, 새 패키지 없음 (torch 만).
            # **바뀐 것은 폴더 이름과 그것을 가리키는 모듈 · 경로뿐이다** — `python -m DefSeg_AM.experiments.generators.gen_photo.only_ornl_gt.…`, `cd experiments/generators/gen_photo/only_ornl_gt/docker`.
            # **그대로 `genaug` 인 것**: 산출물 폴더 (`cache/genaug/sets/`, `checkpoints/genaug/`, `logs/genaug/` — 그림만은 2026-12-11 에 이 폴더 안 `experiments/generators/gen_photo/only_ornl_gt/figures/` 로 들어왔다. 그 전에는 루트의 `figures/genaug/`), 환경변수 (`GENAUG_PHASE` · `GENAUG_EXTRA`), compose 의 프로젝트 · 서비스 · 이미지 이름 (`defseg-genaug`),
            # 폴더 안의 파일 이름 (`config_genaug.py`, `PLAN_GENAUG.md`), 로그의 머리말 `[genaug]`. v7 의 코드 (`experiments/segmentation/v7_aug/*.py` · compose) 의 주석에 남은 "genaug" 도 고치지 않았다 (v7 의 코드는 건드리지 않는다).
            # 2026-11-18 현재 생성 모델의 풀런까지 끝났다 (`checkpoints/genaug/fill_w256/`, 100,000 step). 결과 점검은 `experiments/generators/gen_photo/only_ornl_gt/figures/fill_w256/code/check_2026-11-18/` (저장소 코드가 아닌 스크립트로 한 것).
            # 합성 세트를 만드는 단계 (`synth/` — 라벨 맵 규칙 · 레이어 그리기 · 세트 저장) 와 점검 (`checks/{synth_sheet, seam, recognition, probe}.py`) 은 2026-11-19 에 만들었다 (GENAUG_PHASE=synth · check).
            # 방식은 "라벨 맵 → 레이어" 다 (experiments/segmentation/v7_aug/PLAN_v7.md §2): ORNL B3 · B4 · B5 의 CAD 배치 위에 RS · RH · SE · DB 를 규칙대로 얹고, 사진의 바깥 5% 만 진짜로 둔 채 안쪽을 그린다. 분할 모델 실험은 v7 계획으로 옮겼다.
            # 사람 GT 가운데 splits/holdout_v1.json 의 38 레이어 (inlayer 검증 22 + L21 20) 는 읽지 않는다. compose 는 experiments/generators/gen_photo/only_ornl_gt/docker (GENAUG_PHASE, 기본 GPU 2 · 3)
            # 그려 넣기 세트의 표본 시트 (I1): `python -m DefSeg_AM.experiments.segmentation.v9_staged.scripts.insert_sheet` → `experiments/segmentation/v9_staged/figures/checks/ins_v1/samples/` (2026-12-01).
  gen_photo/ornl_hbnu_gt/  # (**옛 이름 `gen_photo_hbnu/`** — 2026-12-11 에 `gen_photo/only_ornl_gt/` (그때의 `gen_photo/`) 를 복사해 가른 것. 사용자 요청. 2026-12-13 에 지금의 이름이 됐다 — "기존 (ORNL) GT 와 HBNU GT 를 다") **결함 맵 → 사진 두 장** 을 그리는 생성 모델 가운데 **HBNU 사람 GT 까지 학습하는 판 (모델 `fill_w256_cond_gtall`)**. 사진 생성 모델의 앞으로의 개발은 여기서 한다.
            # **`gen_photo/only_ornl_gt` 를 임포트하지 않는다** (의존은 `common` 뿐 — `gen_label/all_8_defects` 와 같은 방식). 코드는 가른 날의 `gen_photo/only_ornl_gt` 와 같고, 달라진 것은 이름 · 학습의 기본값 셋 · 덮어쓰기 확인 하나다:
            # 모듈 `python -m DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.…`, 설정 `config_photo_hbnu.py`, compose `cd experiments/generators/gen_photo/ornl_hbnu_gt/docker` (프로젝트 `defseg-photo-hbnu` · 서비스 `defseg-am-photo-hbnu`, 환경변수 `GEN_PHOTO_HBNU_PHASE · _EXTRA · _SET`, 로그의 머리말 `[photo-hbnu]`),
            # 산출물 `cache · checkpoints · logs/gen_photo_hbnu/` 와 그림 `experiments/generators/gen_photo/ornl_hbnu_gt/figures/`. 계획서는 따로 없다 — 설계의 본문은 `experiments/generators/gen_photo/only_ornl_gt/PLAN_GENAUG.md`, 이 폴더의 것은 `docker/README.md` 다. 공용 배경 캐시 (`cache/ornl_canvas_sz1036/`) 는 두 폴더가 함께 쓴다.
            # **학습의 기본값이 풀런의 설정이다**: run 이름 `fill_w256_cond_gtall` · `--holdout gt_all` · 장비 · 밝기 입력 켬 (`--no-cond` 로 끈다) · `--edge-frac 0` — 기본 인자 27 개가 풀런의 `run.json` 과 같다. 그래서 인자 없는 `train` 이 지금의 모델을 덮어쓰지 않게
            # **같은 이름의 `last.pt` 가 있으면 `--resume` 없이는 멈추는 확인** 을 이 폴더의 학습에 넣었다 (`--quick` 은 예외. `gen_photo/only_ornl_gt` 에는 없다). (설정 파일의 이름 `config_photo_hbnu.py` · 환경변수 · compose 의 이름 · 로그의 머리말 · 기본값을 바꾼 것 · 이 확인 · 계획서를 복사하지 않은 것은 Claude 가 정했다 — 사용자의 확인 전.)
            # 옮겨 온 것 (2026-12-11): 가중치 `checkpoints/genaug/fill_w256_cond_gtall/` → `checkpoints/gen_photo_hbnu/fill_w256_cond_gtall/` (3.5 GB), 그림 · 점검 기록 `…/gen_photo/figures/fill_w256_cond_gtall/` (그때의 `gen_photo/` — 지금의 `gen_photo/only_ornl_gt/`) → `experiments/generators/gen_photo/ornl_hbnu_gt/figures/fill_w256_cond_gtall/`, 로그 둘 (`smoke_cond_2026-12-03.log` · `train_fill_w256_cond_gtall_2026-12-03.log`) → `logs/gen_photo_hbnu/`.
            # 확인한 것 (로그 `logs/photo_split_2026-12-11/`): 옮긴 가중치를 이 폴더의 코드로 읽어 12-04 의 점검이 그린 첫 8 장 (가장자리 없이, seed 2000 – 2007) 을 다시 그리면 저장해 둔 것과 화소 하나 다르지 않다 · compose 스모크 — 이 폴더: `selftest` · `train --quick` (기본값 그대로 — holdout `gt_all` · 장비 · 밝기 입력) · 그 모델의 `sample` · `train --quick --no-cond --holdout both` · 옮긴 풀런 모델의 `sample`, `gen_photo/only_ornl_gt`: `selftest` · `train --quick` · `fill_w256` 의 `sample` · 덮어쓰기 확인 (인자 없음 → 멈춤, `--resume` · 다른 `--run-name` · `--quick` → 통과. 학습을 돌리지 않고 확인했다).
            # **세트는 `cache/gen_photo_hbnu/sets/` 에 놓인다 — v7 · v9 가 이름으로 찾는 곳은 `gen_photo/only_ornl_gt` 의 `cache/genaug/sets/` 다** (v7 의 학습 스크립트는 폴더 경로도 받는다 — `--synth-set <경로>`. v9 는 `config_v9.INSERT_SETS_DIR` 을 고쳐야 한다). 지금 이 폴더가 만든 세트는 없다.
            # compose 의 `canvas` · `q0` · `synth` · `insert` · `check` 는 `gen_photo/only_ornl_gt` 에서 그대로 가져온 phase 다 — `synth` · `insert` 는 아직 옛 방식 (가장자리 5% 는 진짜 화소 · 장비 · 밝기 입력을 주지 않는다) 이고 이 모델로 돌려 본 적이 없다. `gen_photo/only_ornl_gt` 의 학습과 함께 띄우지 않는다 (둘 다 GPU 2 · 3 에 한 대당 24 GB).
            # ── 아래는 가르기 전의 기록이다 (2026-12-01 – 04, 그때는 `gen_photo/only_ornl_gt/` 안에서 한 일이다. 경로 · 명령은 지금의 자리로 고쳐 적었다) ──
            # **2026-12-01 — 생성 모델의 학습에 HBNU 를 넣을 수 있게 했다** (사용자 결정: 그려 넣기 세트의 표본을 보고 "생성이 이상하다 — HBNU 까지 넣어 생성 모델을 재학습하고 싶다". 그 전까지는 HBNU 를 생성에 쓰지 않기로 했었다).
            # `--holdout` 의 종류가 읽는 출처도 정한다 (`config_photo_hbnu.HOLDOUT_SPECS`): `hbnu_f0` = 기존 GT 87 + HBNU 156 레이어 (v9 의 fold 0 검증 43 레이어를 뺀다 — `splits/holdout_v2.json`), `hbnu_all` = 기존 GT 87 + HBNU 199 전부.
            # 결함 객체는 SE 314 → 1,415 · SP 1,304 → 2,980 · OM 70 → 535 · RS 192 → 1,089 · IS 8 → 144 로 늘고, RH (3,984 → 3,991) 와 DB (428 → 444) 는 거의 그대로다 (HBNU 에 적다).
            # fold 0 의 검증을 뺀 모델의 학습 명령 (지금의 것): `cd experiments/generators/gen_photo/ornl_hbnu_gt/docker && GEN_PHOTO_HBNU_PHASE=train GEN_PHOTO_HBNU_EXTRA="--holdout hbnu_f0 --run-name fill_w256_cond_hbnuf0" docker compose up -d --build` (GPU 2 · 3, 100,000 step, 약 8시간 반 — 사람 GT 243 레이어의 사진을 학습한다. 이 폴더에서는 장비 · 밝기 입력이 기본으로 켜진다. **돌지 않았다**). 두 폴더의 compose 가 `Data/HBNU` 를 마운트한다.
            # 같은 날 사용자가 "HBNU GT 뿐만 아니라 ORNL GT 도 전부 학습하고 싶다" 고 해서 **`gt_all` = 기존 GT 125 + HBNU 199 = 324 레이어, 아무것도 빼지 않는 종류** 를 더했다:
            # (그때 적은 명령 `--holdout gt_all --run-name fill_w256_gtall` 은 장비 · 밝기 입력이 없는 판이고 돌지 않았다 — 이틀 뒤의 `fill_w256_cond_gtall` 이 이 종류로 학습한 모델이다). **배포만을 위한 생성 모델이다** — 모든 검증 레이어를 보므로 이 모델이 그린 데이터는 어느 판정 fold 에도 넣을 수 없다
            # (`config_photo_hbnu.VALID_FOLDS["gt_all"] = []`. v9 의 학습 껍데기도 그런 세트를 fold 실행에 섞으려 하면 멈춘다 — `config_v9.GEN_HOLDOUT_SEES_ALL_HBNU`). 결함 객체: SE 1,865 · SP 5,807 · OM 707 · RS 1,506 · IS 204 · RH 5,614 · DB 747.
            # 그날은 compose 스모크까지 했다 (장비 · 밝기 입력이 없는 판의 풀런은 끝내 돌지 않았다). 기존 모델 `fill_w256` 과 세트 `ins_v1` 은 `gen_photo/only_ornl_gt` 에 그대로 있다. 새 모델로 세트를 다시 만드는 것 · 배경을 HBNU 사진으로 할지 · 모양을 자르는 법은 정하지 않았다.
            # **2026-12-03 — 가장자리까지 그리는 모델로 다시 만들기로 했다** (사용자 결정: "가장자리 바깥 5% 없애는 로직 지우고 다시 gen_photo 모델을 만들어야"). `fill_w256` 은 레이어를 그릴 때 진짜 사진의 가장자리 5% 를 받아 안쪽만 그린다 —
            # 라벨 맵에 "어느 장비인가" 가 없어 그 화소가 밝기의 기준이었다. 그래서 진짜 사진이 없는 배치 (슬라이싱 단면) 는 그릴 수 없고, 본 적 없는 HBNU 의 가장자리를 줘도 밝기를 못 따라간다.
            # 바꾼 것 셋 (풀런은 그날 밤에 돌았다 — 이 묶음의 끝): ① 학습 인자 `--cond` = **장비 · 밝기 입력** (장비 = 이름표 — 기존 GT 의 소스 8 · `hbnu_mc2` · `hbnu_mc41` · `ornl_B3 – B5`, 표는 ckpt 의 `config["sources"]`.
            # 밝기 = 레이어의 사진 두 장의 화소 중앙값 — 같은 장비 안에서도 공정마다 다르다 (HBNU 장비 2 번: 11 – 98). 둘 다 10% 는 "모름" 으로 학습한다), ② `--edge-frac` (기본 0) — 주석 없는 ORNL 창을 바깥 5% 에 놓지 않던 규칙을 없앴다
            # (그 띠의 정상 라벨은 "모름" 으로 둔다. **사람 GT 의 창에는 처음부터 그 규칙이 없었다** — 설정의 옛 주석만 보고 "가장자리를 배운 적이 없다" 고 하면 틀린다), ③ `gen_photo.ornl_hbnu_gt.synth.layer.draw_layers(frame=False, source=…, bright=…)` — 진짜 화소 없이 1036² 전체를 그린다 (창 36 개).
            # 풀런 명령 (그때 준 것 — 가르기 전 `gen_photo/only_ornl_gt` 의 compose): `GENAUG_PHASE=train GENAUG_EXTRA="--holdout gt_all --cond --run-name fill_w256_cond_gtall"`. 지금은 `cd experiments/generators/gen_photo/ornl_hbnu_gt/docker && GEN_PHOTO_HBNU_PHASE=train docker compose up -d --build` 가 같은 설정이다 (GPU 2 · 3, 100,000 step, 약 8시간 반 — 사람 GT 324 레이어의 사진을 학습한다. 배포만을 위한 모델. 그 모델이 이미 있어 `--run-name` 을 달리 주지 않으면 멈춘다).
            # `--cond` 없는 모델과 옛 방식 (`frame=True` — 기본값) 은 그대로다: 고친 코드로 `fill_w256` 을 다시 그린 20 장이 고치기 전과 화소 하나 다르지 않다. `synth` · `insert` phase 는 아직 옛 방식이다. 자세한 것은 `experiments/generators/gen_photo/ornl_hbnu_gt/docker/README.md` 의 "가장자리까지 그리는 모델".
            # **풀런 `fill_w256_cond_gtall`** (2026-12-03 22:33 – 2026-12-04 07:08, 사용자가 띄웠다 — 100,000 step · GPU 2 · 3 · 515분. 모델 `checkpoints/gen_photo_hbnu/fill_w256_cond_gtall/last.pt`, 로그 `logs/gen_photo_hbnu/train_fill_w256_cond_gtall_2026-12-03.log`. 장비 표 13 개 —
            # 순번은 0 `hbnu_mc2` · 1 `hbnu_mc41` · 2 `v2021_BJ` · 3 `v2021_LPBF` · 4 `v2022_17-4PH` · 5 `v2022_BJ_H13` · 6 `v2022_GammaPrint` · 7 `v2022_Inc718_1` · 8 `v2022_Inc718_2` · 9 `v2022_Maraging` · 10 – 12 `ornl_B3 – B5`).
            # 2026-12-04 에 진짜 화소 없이 (`frame=False`) 레이어 24 장을 그려 진짜 사진과 견줬다 (`experiments/generators/gen_photo/ornl_hbnu_gt/figures/fill_w256_cond_gtall/code/noframe_check_2026-12-04/summary.md` — 시트 · 수치 · 스크립트. **사람 GT 는 전부 학습에서 본 것이라 성능이 아니다**):
            # **판 전체가 그려지고 장비마다 그 장비의 사진처럼 나온다** (v2021_LPBF · 17-4PH · GammaPrint · Inc718 · ORNL 은 진짜와 비슷하다). HBNU 의 슬라이싱 단면도 그려진다.
            # **밝기 입력은 따르지만 100 안팎으로 끌린다** — 어두운 HBNU 공정의 분말 38 → 50 – 54 (+10 – 16), Maraging 54 → 69, 17-4PH 159 → 144. guidance 와 무관하다.
            # **HBNU 의 부품이 진짜의 두 배쯤 밝다** (PR-2-1363: 진짜 58 – 68 · 그린 것 107 – 140) — **절반은 guidance 2 탓이다**: guidance 1 로 그리면 87 – 88 이고 결이 살아난다 (밝은 공정 PR-2-570 은 146 → 149 로 맞는다. 어두운 공정은 여전히 밝다).
            # guidance 는 라벨 맵에만 걸리고, 기본값 2 는 둘레에 진짜 화소가 있는 그리기에 맞춘 값이다. `v2022_BJ_H13` (학습 7 레이어) 은 부품이 뒤집힌다 (진짜는 분말보다 어둡고 그린 것은 밝다).
            # 분말의 결은 진짜의 0.5 – 0.65 배 · 창을 이은 자리의 네모난 얼룩은 그대로다. 그리는 시간은 GPU 한 대로 장당 20초 (guidance 1 이면 11초).
            # 재지 않은 것: 결함의 모양 (분할 모델이 그 클래스로 읽는가), 밝기 입력을 낮춰 주는 보정, guidance 1 에서의 결함의 선명도. 세트를 만드는 코드 (`synth` · `insert` 를 새 방식으로) 는 아직 없다.
            # **2026-12-13 — 생성 모델 둘을 이어 돌려 봤다** (사용자 요청. `experiments/generators/figures/slicing_pipeline_c8_2026-12-13/` — 그날 저녁까지의 이름은 `slicing_pipeline_2026-12-13/`. 모델 둘을 함께 쓴 것이라 이 모델의 그림 폴더가 아니라 묶음의 `figures/` 에 둔다 (처음 만든 자리에서 그날 옮겼다, 사용자 요청) — `sheet_photo_g2.png` (처음 이름 `sheet.png`) · `sheet_photo_g1.png` · `sheet_guidance_compare.png` · `maps/` · `photos/` (원래 밝기의 PNG) · `generated.{npz,json}` · 스크립트 `code/`):
            # HBNU 슬라이싱 단면 367 장에서 무작위 다섯 (3 · 22 · 114 · 216 · 288 층) → `gen_label/all_8_defects` 의 `map_c8_s512` (guidance 4, 스위치는 HBNU 사람 GT 의 학습 레이어에서 무작위) → 이 모델 (`frame=False`, 장비 `hbnu_mc2`, 밝기 입력 = PR-2-1363 의 39 · 38) 로 사진 두 장. 맵 5 장 4초 · 사진 5 장 97초 (guidance 2) · 50초 (guidance 1), GPU 한 대.
            # **끝까지 이어진다. 사진에서 SE (도포 뒤 사진의 밝은 조각) · OM (부품 위의 어두운 얼룩) · PS (분말의 어두운 덩어리) · SP 는 보이고, RS · IS 는 희미하다. guidance 1 에서는 결함이 더 흐려진다 (RS · IS 는 거의 안 보인다)** — 12-04 에 권한 "가장자리 없이 그릴 때 guidance 1 – 1.5" 는 부품의 밝기만 본 것이었다 (부품: 진짜 58 – 68 · guidance 1 66 – 85 · guidance 2 94 – 128. 분말은 둘 다 48 – 53, 진짜 38 – 39).
            # 맵 쪽은 12-13 의 측정 그대로다 (SE · OM 이 부품마다 제각각인 쪽, IS · PS 가 여러 조각). 288 층은 OM 스위치를 켰는데 OM 이 0 px 였다. 그린 결함을 분할 모델이 그 클래스로 읽는지는 여전히 재지 않았다.
            # **같은 날 저녁 — 결함 생성 규칙을 켜고 다시 돌렸다** (사용자 요청: "규칙을 적용해서 다시 파이프라인 폴더 생성하고 figure 만들어줘". `experiments/generators/figures/slicing_pipeline_c8_rules_2026-12-13/` — `sheet_rules_compare.png` (규칙 없음 / 규칙을 나란히) · `sheet_photo_g2.png` · `sheet_photo_g1.png` · `maps/` · `photos/` · `generated.{npz,json}` · `code/slicing_pipeline_rules.py` · `README.md`):
            # 같은 다섯 층 · 같은 스위치 · 같은 처음 잡음 · 같은 사진 seed 이고 달라진 것은 맵에 건 규칙뿐이다 (`draw_maps(use_rules=True, sides=…)`. 규칙 없이 그린 맵은 앞의 폴더의 맵과 화소 하나 다르지 않다). SE · OM 의 쪽은 +116° — 같은 공정 PR-2-1363 의 진짜 라벨 세 층 (`rules/side_directions.json`) 의 평균을 다섯 층에 같이 주었다 (Claude 가 정했다).
            # **맵은 규칙대로 바뀐다**: SE 의 쪽 일치도 0.06 – 0.58 → 0.81 – 0.96 · OM 0.11 – 0.35 → 0.89 – 0.92, RS 조각 29 – 48 → 9 – 24, IS 영역 14 → 2 · PS 20 → 2, 자리 밖의 칸 → 0. 양은 거의 그대로다 (SP 만 두 층에서 −21% · −32% — 부품 위의 SP 를 OM 으로 읽거나 지운 것).
            # **IS · PS 는 수가 줄었을 뿐 넓지는 않다** — 판 전체의 1.0% · 1.7% (IS) · 4.5% (PS) 이고 (규칙은 양을 늘리지 않는다), 넓힌 모양은 둥근 덩어리 · 자리는 모델이 그린 자리다. **사진 모델이 결함을 그리는 정도는 전과 같다** — RS · IS 는 분말과 밝기가 같고 (±2), SE (도포 직후 +14 – +25) · OM (용융 직후 −37 – −57) 만 뚜렷하다. PS 는 영역이 조금 어둡고 가장자리에 밝은 덩어리 하나. 맵 2 벌 9초 · 사진 97초 (guidance 2) · 50초 (guidance 1).
  gen_label/only_se_rs/  # (**옛 이름 `gen_labelmap/`** — 2026-12-13 에 묶음 `gen_label/` 안의 `only_se_rs/` 가 됐다, "결함은 SE · RS 만". 2026-12-02 — **풀런까지 끝났다. 맵 세트를 저장하는 단계는 아직 없다**. `PLAN_LABELMAP.md`) **부품 배치 → 결함 맵 (라벨 맵)** 을 만드는 생성 모델. 사용자의 제안이다: 지금은 결함의 자리 · 모양을 규칙으로 임의로 놓아
            # 생성 데이터가 어색하다 → 라벨 맵 자체를 사람 GT 에서 배운 모델이 만들게 한다. 버전이 아니다. 의존은 `common` 뿐 (v1 – v9 · `gen_photo/only_ornl_gt` 를 임포트하지 않는다 — U-Net · 확산 코드는 `gen_photo/only_ornl_gt` 의 것을 복사해 고쳤다).
            # **사용자가 정한 것 (2026-12-02)**: 학습 자료 = **사람 GT 의 라벨 맵, HBNU · ORNL 모두** (사진 · DSCNN 예측 · 생성 데이터는 읽지 않는다), **부품 배치는 라벨에서 뽑는다** (사람 GT 에 CAD 가 없다),
            # **만드는 맵의 클래스는 넷 — 정상 둘 (Powder · Printed) + 결함은 Super-Elevation 과 Recoater Streaking 만**, 검증용을 조금 빼 둔다, 장비 조건은 주지 않는다, 맵은 사실적으로 (스위치를 자료의 빈도대로 — Claude 가 읽은 뜻), 512², 맵을 만들 부품 배치는 ORNL 의 CAD 먼저.
            # (학습 자료는 한 번 바뀌었다 — 처음 고른 "ORNL 5 빌드의 CAD + DSCNN 예측" 은 그 라벨 15,825 층에 결함이 사실상 Spatter 3.93% 와 RS 1.10% 뿐이고 SE 가 6 층뿐이라는 집계를 보고 접었다.)
            # **같은 날 오후 — DSCNN 예측 가운데 SE 가 나온 층만은 더했다** (사용자 결정: "ORNL 의 DSCNN 예측 데이터 중에서도 SuperElevation 이 나온 이미지들만 골라서 학습하도록 추가 · 데이터는 섞어서 학습").
            # `data/dscnn_se.py` 가 B2 – B5 의 HDF5 14,007 층을 훑어 (CPU 78초) SE 가 30 화소 이상 (1036² 환산) 이고 그 절반 이상이 CAD 의 부품 위인 층을 고른다 → **44 층** (B2 28 · B3 6 · B4 6 · B5 4, 목록 `splits/dscnn_se_v1.json`.
            # 판의 모서리를 SE 라 한 초반 층 6 개는 뺐다. B1 은 비교용 빌드라 훑지 않는다 — B1 의 SE 는 2 화소뿐이다). 이 층의 부품 배치는 라벨이 아니라 **CAD** (`slices/part_ids > 0`) 다 (Claude 가 정했다), RS · SE 는 DSCNN 의 것 그대로.
            # **SE 가 큰 층은 넷뿐이다** (B5 의 659 · 660 · 1038 층 — 부품 전체가 SE, B3 의 7 층). 나머지 40 층은 부품 모서리의 작은 점 (30 – 177 화소, 사람 GT 의 SE 는 한 장에 중앙값 800 – 2,500 화소). 38 층에는 DSCNN 의 RS (판을 가로지르는 가는 줄) 도 있어 함께 학습된다.
            # 학습은 세 출처 298 장 (기존 GT 99 · HBNU 155 · DSCNN 44) 을 한 풀에 넣고 묶음마다 무작위로 뽑는다 (`--sources` 로 출처를 고른다). **맵을 만들 때의 스위치 빈도표는 사람 GT 의 레이어로만 센다** (DSCNN 층은 SE 로 고른 것이라 넣으면 SE 의 빈도가 부풀려진다).
            # 층을 고르며 본 그림은 `experiments/generators/gen_label/only_se_rs/figures/dscnn_se_2026-12-02/`. compose 스모크 (GPU 두 대 · `sample`) 를 다시 통과했다. **gen_label/only_se_rs 가 DSCNN 예측을 읽는 곳은 `data/dscnn_se.py` 하나다.**
            # **계획의 범위는 결함 맵 모델을 만드는 데까지다** ("gen_photo 내용은 나중에") — 만든 맵으로 사진을 그리는 일과 분할 모델의 실험은 계획에 없다.
            # 구조: diffusion (1,000 단계 cosine · v-prediction, DDIM 50 단계 · guidance 2.0), 레이어 전체를 512² 로, 출력 3 채널 (결함 없음 · RS · SE — Powder · Printed 는 부품 배치에서 그대로), 조건 = 그림 4 채널 (부품 배치 · 라벨 있음 · 좌표 둘) + 스위치 둘 (RS · SE 를 넣을까). U-Net 2,090 만 파라미터.
            # 자료: 라벨 풀 `cache/gen_labelmap/pool/pool_v2_s512.{npz,json}` (두 GT 324 장 가운데 라벨이 절반도 안 되는 5 장을 뺀 319 장 + DSCNN 예측의 SE 층 44 장 = 363 장을 512² 의 넓이 비율 그림으로 — `data/label_pool.py`, CPU 30초). 학습 298 장 (기존 GT 99 + HBNU 155 + DSCNN 44), 뺀 것 65 장 = v9 의 fold 0 의 검증 몫 (`splits/holdout_f0_v1.json` — 사람 GT 만).
            # 부품 자리의 규칙: `Printed ∪ SE ∪ OM` + 분말이 5% 미만인 구멍 + 부품을 가로지르는 RS 화소 (위 · 아래 12 px 안에 부품). **구멍을 다 메우면 안 된다** (속이 빈 단면이 많다). 다른 결함 (IS · PS · RH · SP · OM · DB) 은 "결함 없음" 으로 읽는다. 줄일 때의 문턱은 넓이 비율 0.35.
            # 손실은 가중 없는 제곱 오차다 — 결함 칸에 10 배를 줬더니 3,000 step 시험에서 결함이 굵게 번져서 뺐다 (`config_labelmap.DEFECT_LOSS_WEIGHT = 0`).
            # 스모크 (GPU 한 대 · 두 대, `sample`) 통과. 실제 크기에서 GPU 한 대 6.1 step/s · 15.3 GB → 30,000 step 은 GPU 2대로 약 1시간 반. 3,000 step 시험의 시트 (`experiments/generators/gen_label/only_se_rs/figures/map_s512_probe_w0/samples/`) 에서는 RS 가 짧은 가로 토막 · SE 가 작은 조각이고 판을 가로지르는 긴 줄은 아직 없다 (이 시험은 사람 GT 254 장만으로 돌린 것이다 — DSCNN 층을 더한 뒤에는 스모크만 했다).
            # **2026-12-02 저녁 — 풀런 `map_s512` 이 끝났다** (298 장 · 30,000 step · GPU 2 · 3 · 90.7분. 사용자가 "너가 실행해줘" 라 해서 Claude 가 띄웠다 — 그때 한 번의 허락이다). 모델 `checkpoints/gen_labelmap/map_s512/last.pt`, 로그 `logs/gen_labelmap/train_map_s512_2026-12-02.log`.
            # 암기는 없다 (가장 닮은 학습 맵과의 겹침 평균 0.28 · 최대 0.51). RS 가 판을 가로지르는 가는 줄로 나오고 SE 는 부품 위에 놓인다 (99.5%).
            # **그런데 기본 설정 (EMA 사본 · guidance 2) 은 결함을 진짜의 1/5 쯤만 그린다** — 뺀 65 레이어의 배치 · 스위치로 맵을 만들어 칸 수를 견주면 SE 0.16 배 · RS 0.24 배, 긴 RS 줄이 있는 맵 0.32 (진짜 0.89).
            # guidance 를 올리면 는다 (EMA 사본: 8 → SE 0.57 · RS 0.41, 12 → 0.87 · 0.51, 16 → 1.16 · 0.63. 12 부터 끈 결함이 나오지 않는다). 학습용 가중치는 guidance 2 에서 SE 0.91 · RS 0.65 인데 끈 결함을 36 – 50% 의 맵에 그린다 (`sample` phase 의 `--weights train` 으로 그려 볼 수 있다).
            # 10,000 step 의 EMA 사본은 거꾸로 진짜의 두 배를 그리고 스위치를 듣지 않는다 — **얼마나 그리는가가 사본마다 다르다** (까닭은 확인하지 못했다). 수치 · 스크립트: `experiments/generators/gen_label/only_se_rs/figures/map_s512/code/held_check_2026-12-02/summary.md`, 그림: `experiments/generators/gen_label/only_se_rs/figures/map_s512/samples/`.
            # DSCNN 예측의 층을 더한 것의 효과는 알 수 없다 (사람 GT 만으로 돌린 실행 `map_s512_gt` 이 없다). 맵을 만들 때의 guidance 는 정해지지 않았다 (사용자의 답 전).
            # 2026-12-03 — guidance 1 – 16 을 같은 배치 · 같은 잡음으로 나란히 그린 시트 (`experiments/generators/gen_label/only_se_rs/figures/map_s512/guidance_sheets_2026-12-03/`, 배치 12 개): 위의 "양" 은 합친 값이고 배치마다 고르지 않다 —
            # 어떤 배치는 진짜의 8 배를 그리고 (guidance 12) 어떤 배치는 어느 값에서도 거의 그리지 않는다. SE 는 부품 한두 개에만 놓이고 굵은 RS 띠는 나오지 않는다. **guidance 를 올리는 것만으로는 풀리지 않는다.**
            # 같은 날 — **HBNU 의 슬라이싱 단면 (§2) 10 장을 부품 배치로 넣어 맵 40 장을 만들어 봤다** (사용자 요청. `experiments/generators/gen_label/only_se_rs/figures/map_s512/hbnu_slicing_2026-12-03/` — 시트 두 장 · 1036² 의 라벨 맵 `label_maps_1036.npz` · `maps/` · `maps.json` · 스크립트. RS · SE 를 둘 다 켜고 guidance 8 · 12, 처음 잡음 둘).
            # 베끼지 않는다 (가장 닮은 학습 맵과의 겹침 평균 0.28 · 최대 0.51 — 같은 배치인 PR-2-1363 의 학습 레이어를 닮은 것이 아니다), SE 는 부품 위 (99.6%). 같은 빌드의 진짜 라벨 (115 · 130 · 159 층) 과 견주면
            # RS 는 진짜의 0.2 – 0.6 배이고 (130 · 159 층의 진짜는 판을 가로지르는 줄이 9 – 20 개, 만든 맵은 1 – 4 개), SE 는 양은 비슷한데 놓이는 자리가 다르다 — 진짜는 **모든 부품의 같은 쪽 모서리** 에 있고 만든 맵은 몇 개의 부품에 제각각 (부품을 통째로 칠하기도 한다).
            # 이어서 **그 라벨 맵 10 장을 사진 생성 모델 (`gen_photo/only_ornl_gt` 의 `fill_w256`) 에 넣어 사진을 그려 봤다** (사용자 요청. 같은 폴더의 `code/slicing_photos.py` · `photo_sheet_{ornl,hbnu}_*.png` · `photos_fill_w256/` · `photos.json`. `gen_photo.only_ornl_gt.synth.layer.draw_layers` 를 기본 설정으로 — GPU 한 대로 10 장에 139초).
            # 진짜 사진의 가장자리 5% 를 ORNL B3 의 것으로 주면 ORNL 사진처럼 나온다 (분말의 밝기 104 · 진짜 102, SE 는 도포 뒤 사진의 밝은 조각 · RS 는 가는 어두운 줄. 부품의 밝기가 층마다 뒤집히고 네모난 얼룩이 보이는 층이 있다).
            # **HBNU PR-2-1363 의 가장자리를 주면 HBNU 사진처럼 나오지 않는다** (안쪽 분말 60 – 86 · 진짜 39, 부품을 어둡게 그린다 — 진짜는 밝다). `fill_w256` 이 HBNU 를 배운 적이 없어서다 — HBNU 의 사진을 그리는 것은 HBNU 까지 학습한 모델 — 위 `gen_photo/ornl_hbnu_gt` 의 `fill_w256_cond_gtall` (이 점검의 다음 날 밤에 돌았다) — 의 일이다.
            # **아직 없는 것**: 맵 세트를 저장하는 `sampling/write_maps.py`, 점검 M3 · M4, 사람 GT 만의 비교 실행. Claude 가 정한 값들은 계획서 §9 에 모았다 (사용자의 확인 전).
            # 같은 날 **CAD 와 라벨 맵의 정합 점검** 을 했다 (사용자 요청. `experiments/generators/gen_label/only_se_rs/figures/code/cad_check_2026-12-02/` — `summary.md` · `sheets/` · 스크립트 둘. ORNL 무작위 100 층, 원본 해상도, 라벨 맵 = DSCNN 과 v6 의 예측. 사람 GT 에는 CAD 가 없어 직접 견줄 수 없다):
            # 위치는 맞는다 (라벨이 CAD 보다 위로 1.5 px · 왼쪽으로 1.0 px, 다섯 빌드 · 두 라벨 맵이 같은 값 — 약 0.2 mm), 빠진 파트가 없다, 경계는 78% 가 2 px 안. 넓이의 IoU 는 0.78 – 0.80 (파트가 가늘고, CAD 파트 화소의 12 – 17% 를 라벨이 Spatter · Powder 라 한다).
            # ORNL 의 파트는 속이 빈 단면이 많아 (CAD 의 구멍이 CAD 넓이의 81%) 라벨의 구멍을 다 메우면 IoU 가 0.80 → 0.56 으로 내려간다 — 위의 부품 자리 규칙이 여기서 나왔다.
  gen_label/all_8_defects/  # (**옛 이름 `gen_labelmap_c8/`** — 2026-12-13 에 묶음 `gen_label/` 안의 `all_8_defects/` 가 됐다, "결함 여덟 종류 전부". 2026-12-03 — 코드 · compose · 라벨 풀 · 스모크. **풀런은 그날 밤에 돌았고 2026-12-04 에 점검했다 — 아래 끝의 "풀런"**. 맵 세트를 저장하는 단계는 아직 없다. `PLAN_LABELMAP_C8.md`) 위 `experiments/generators/gen_label/only_se_rs/` 의 **8 클래스판** — 부품 배치 → **결함 여덟 종류 (IS · PS · RS · RH · SE · SP · OM · DB) 의 맵**.
            # 사용자의 요청이다 ("gen_labelmap_c8 폴더를 하나 더 만들어서 8 개 클래스맵을 전부 생성하는 버전도 · 사람 GT + ORNL 의 DSCNN 결과 일부 학습"). `experiments/generators/gen_label/only_se_rs/` 는 그대로 있다 (고치지 않았다).
            # **`experiments/generators/gen_label/only_se_rs/` 를 복사해 고친 것이다 — 임포트하지 않는다** (의존은 `common` 뿐 — 2026-12-13 부터는 그리기 코드가 규칙 폴더 `gen_label/rules/` 도 임포트한다). 모델 (같은 U-Net, 출력 9 채널 · 스위치 8) · 확산 과정 · 학습 설정 · 뺀 검증 몫 65 장 · DSCNN 층의 목록 44 개는 그쪽과 같다.
            # 산출물은 따로다: `cache · checkpoints · logs/gen_labelmap_c8/` 와 그림 `experiments/generators/gen_label/all_8_defects/figures/`, run 이름 `map_c8_s512`, 설정 `config_labelmap_c8.py`, 환경변수 `GEN_LABELMAP_C8_PHASE · _EXTRA`, 로그의 머리말 `[labelmap-c8]`.
            # 달라진 것 (전부 Claude 가 정했다 — 계획서 §6, 사용자의 확인 전): ① 부품을 가로지르는 결함의 규칙을 모양마다 — RS 는 위 · 아래 (그대로), RH 는 왼쪽 · 오른쪽 (HBNU 의 RH 화소의 8.4%), IS · PS · SP · DB 는 네 방향 모두 (0.0 – 0.7%).
            # ② SE 뿐 아니라 OM 도 부품 위의 결함으로 묶는다 (사람 GT 에서 둘 다 화소 전부가 부품 영역 안). ③ 한 칸에 결함이 겹치면 가장 넓게 덮은 것. ④ DSCNN 층의 12-class 를 v9 의 표 (`ORNL12_TO_NEW` 를 옮겨 적었다) 로 읽는다 —
            # 대응이 없는 넷 (Incomplete Spreading · Swelling · Misprint · Under Melting) 은 라벨 없음이라 **IS · PS 는 DSCNN 층에서 오지 않는다**.
            # **⑤ DSCNN 층의 Spatter 는 기본으로 받지 않는다**: 그 44 층에서 DSCNN 의 Spatter 가 판의 9.2% (한 층에 중앙값 10 만 화소 — 사람 GT 는 2,300) 라, 받으면 학습 자료의 Spatter 본보기의 58% 가 DSCNN 의 것이 된다.
            # 풀에는 대응되는 결함이 다 들어 있고 학습할 때 고른다 (`--dscnn-classes RS RH SE SP OM DB` = Spatter 까지, `RS SE` = gen_label/only_se_rs 처럼).
            # 사람 GT 319 장에서 잰 클래스별 양 (있는 레이어): SE 187 · RS 183 · SP 175 · OM 89 · PS 64 · IS 50 · DB 40 · RH 28 — **RH (HBNU 4 장) · DB (HBNU 7 장) · IS (기존 GT 9 장) 는 본보기가 적고 한쪽 장비에 몰려 있다**.
            # 512² 로 줄이는 문턱 0.35 는 여덟 종류에 다 맞는다 (가장 나쁜 것이 RH — 넓이 1.16 배 · 포함률 0.87). 측정 · 학습 맵의 그림: `experiments/generators/gen_label/all_8_defects/figures/code/pool_check_2026-12-03/` (`summary.md`).
            # 확인한 것 (compose, 로그 `logs/gen_labelmap_c8/`): 라벨 풀 363 장 (`cache/gen_labelmap_c8/pool/pool_v1_s512.*`) · 스모크 (GPU 한 대 · 두 대 · `sample` · `--resume`) · 실제 크기 200 step (GPU 한 대 6.0 step/s · 16.1 GB).
            # **풀런 `map_c8_s512`** (2026-12-03 22:28 – 2026-12-04 00:09, 사용자가 띄웠다 — 30,000 step · GPU 2 · 3 · 101.3분. 모델 `checkpoints/gen_labelmap_c8/map_c8_s512/last.pt`, 로그 `logs/gen_labelmap_c8/train_map_c8_s512_2026-12-03.log`).
            # 2026-12-04 에 뺀 65 레이어의 배치 · 스위치로 맵을 만들어 칸 수를 진짜와 견줬다 (`experiments/generators/gen_label/all_8_defects/figures/map_c8_s512/code/held_check_2026-12-04/summary.md` — 스크립트 · 표. 4 클래스 모델의 점검과 같은 방법):
            # **기본 설정 (EMA 사본 · guidance 2) 에서 RS 는 진짜만큼 나온다** (0.98 배, 긴 줄이 있는 맵 0.89 = 진짜) — 4 클래스 모델의 1/5 과 다르다. 나머지는 절반 안팎 (RH 0.78 · SP 0.60 · DB 0.54 · SE 0.53 · PS 0.47), IS 0.17 · OM 0.20.
            # **guidance 4 가 가장 고르게 맞는다** (PS 0.73 · SE 0.85 · SP 1.01 · DB 1.06 · RS 1.38 · RH 1.39, 끈 결함이 나오는 비율 8% 이하 — guidance 2 에서는 SE 31% · RS 21%). **IS · OM 은 어느 값에서도 적다** (guidance 4 에서 0.38 · 0.27 —
            # 진짜는 판 한쪽을 덮는 IS · 부품을 넓게 덮는 OM 이 몇 장에 몰려 있고 모델은 작은 조각 여럿으로 그린다. guidance 8 로 IS 를 맞추면 다른 종류가 두 배 가까이 나온다).
            # EMA 사본이 이번에는 고르게 자랐다 (RS: 10,000 step 0.55 → 20,000 0.84 → 30,000 0.98). 학습용 가중치는 EMA 보다 적게 그린다 (4 클래스 모델과 반대). 암기는 없다 (겹침 평균 0.24 · 최대 0.53).
            # 그림 (`samples/step_030000.png` = guidance 2, `samples/sheet_step030000_seed42_g4.png` = guidance 4): **양은 맞아도 놓이는 자리의 규칙은 진짜와 다르다** — 진짜의 OM · SE 는 모든 부품의 같은 쪽 끝이나 큰 부품의 안쪽을 넓게 덮고,
            # 만든 맵은 부품마다 제각각인 작은 조각이다. RS 는 진짜가 긴 줄 2 – 3 개인 배치에 10 개 넘게 그리기도 한다 (guidance 4). 배치마다의 고르기 · DSCNN 층을 뺀 비교 실행은 재지 않았다.
            # **2026-12-13 — "놓이는 방식" 을 숫자로 쟀다** (사용자가 "결함을 제대로 못 그려낸다" 며 개선 방법을 물었다. `experiments/generators/gen_label/all_8_defects/figures/map_c8_s512/code/placement_check_2026-12-13/` — 스크립트 둘 · json 둘 · 만든 맵 `maps_held65.npz`. 뺀 65 장의 배치, guidance 2 · 4):
            # ① **쪽** — 진짜 맵은 SE · OM 이 모든 부품의 같은 쪽에 놓인다 (부품마다의 "결함 무게중심 − 부품 무게중심" 방향의 일치도, 1 = 모두 같은 쪽: 진짜 중앙값 0.89 – 1.00, **만든 맵 0.26 – 0.35 = 부품마다 쪽을 무작위로 골랐을 때의 값 0.28 – 0.40**). 결함이 있는 부품의 비율은 맞는다 (SE 0.5 – 0.6).
            # HBNU 에서 뚜렷하다 (SE 가 여러 부품에 있는 81 레이어 가운데 66 이 같은 쪽 — 기존 GT 는 53 가운데 17). **그 쪽은 같은 공정의 층끼리 같고** (PR-2-1372 의 14 층이 모두 −150° 안팎), 판 좌표로 두 방향 (왼쪽 아래 −150° · 위 +115°) 에 몰려 있다 — 학습의 좌우 · 상하 반전 증강이 이것을 네 방향으로 흩는다.
            # ② **조각** — 진짜 IS · PS 는 큰 덩어리 한둘 (조각 수 중앙값 2 · 가장 큰 조각이 93 – 99%), 만든 맵은 10 – 20 조각 (가장 큰 것이 35 – 44%). RS 도 진짜 6 조각 · 만든 맵 31 – 37 조각.
            # ③ **양** — 진짜 맵에서 한 결함의 양은 레이어마다 p90 / p10 = 13 배 (RS) – 405 배 (DB) 다르다 (스위치 on / off 가 감춘다). 같은 배치에서 만든 양과 진짜 양의 순위 상관은 RS · OM · IS 에서 0 (−0.15 – −0.03), SE · SP · PS 에서 0.4 – 0.5. 같은 배치 · 다른 잡음끼리는 1.2 – 1.6 배만 다르다 — 모델은 배치마다 "보통의 양" 을 그린다.
            # 그날 사용자가 낸 개선안 둘 (① 규칙을 함께 적용 ② DSCNN 예측 전부로 먼저 학습 → 증강한 GT 로 추가 학습) 에 대해 Claude 가 권한 것: ① 을 "규칙이 레이어 단위의 값 (결함마다의 양 · SE / OM 의 쪽) 을 정해 모델의 입력으로 준다" 로 하고 조각은 그린 뒤 규칙으로 다듬는다. ② 는 뒤로 — DSCNN 라벨의 결함은 RS · Spatter 뿐이고 (15,825 층에 SE 6 층 · RH 0) 어긋난 것은 그 둘이 아니다. (그 권고에 대한 사용자의 답은 없었고, 사용자는 이어서 아래의 규칙을 요청했다 — 모델의 입력을 늘려 다시 학습하는 일은 하지 않았다.)
            # **2026-12-13 — 그릴 때 결함 생성 규칙을 참고하게 했다** (사용자 요청: "클래스 분류체계 md 파일과 taxonomy 파일들 읽고, gen_label 폴더 안에 결함 생성 규칙들을 만들어줘 … 모델이 결함을 생성할 때, 규칙을 참고해서 생성하도록"). 규칙은 바로 아래의 `gen_label/rules/` 에 있고, 이 모델의 그리기 코드가 그것을 임포트한다
            # (`sampling/draw.py` 의 `rule_masks` · `apply_rules` · `pick_sides` · `draw_maps(use_rules=True, sides=…)`, `models/diffusion.py::sample_maps(allowed=…)` · `constrain_x0`, `sample` phase 의 `--rules [--side auto|none|<도>]`).
            # **기본은 끔이다** — 끈 채로 그린 맵은 규칙을 넣기 전과 칸 하나 다르지 않고 (뺀 65 장 · 세 설정에서 확인), 학습 중의 표본 시트는 늘 규칙 없이 그린다.
            # 걸리는 때: 자리의 규칙은 **그릴 때** (그리기 50 단계마다 놓일 수 없는 칸의 결함 채널을 끈다), SE · OM 의 같은 쪽 · RS 줄 잇기 · SP ↔ OM 다시 읽기 · IS / PS 를 넓은 영역 한두 군데로 모으기 · 그 영역을 판의 40% (IS) · 20% (PS) 이상으로 넓히기 · 판 가장자리에서 굽은 경계로 들어오게 놓기 (셋 다 같은 날 나중에 더했다 — 아래) 는 **그린 뒤**.
            # 효과 (`figures/map_c8_s512/code/rules_check_2026-12-13/` — 뺀 65 레이어의 배치 · guidance 4 · 같은 잡음. 스크립트 셋 · json · 시트 `sheet_rules.png`): SE 의 쪽 일치도 0.30 → 0.86 – 0.87 (진짜 0.95) · OM 0.28 – 0.38 → 0.92 – 0.95 (진짜 1.00),
            # RS 의 조각 38 → 16 개 (진짜 6) · 줄의 길이 150 → 200 칸 (진짜 319), 자리 밖의 칸 (DB 6.7% · IS 3.8% · SP 2.6% · OM 1.6% · SE 1.0%) → 0. 양은 SE 가 11% · DB 가 15% 줄고 RS 가 6% 는다.
            # **같은 날 — 사용자가 규칙 하나를 더 주었다** ("IS 는 넓은 영역이 한두 군데 정도만 생기지, 자잘자잘하게 여러 군데가 생기지 않는다 — 이것도 규칙으로", 이어서 "PS 도 똑같아. IS 처럼 규칙 추가해줘"): 규칙 U1, `rules/apply.py::limit_regions` (`refine` 의 맨 나중).
            # IS · PS 마다 큰 영역 둘까지만 남기고 (둘째는 첫째의 0.1 배 이상일 때만) 나머지 조각을 지운 뒤, **지운 칸 수만큼 남긴 영역을 넓힌다** (가까운 결함 없는 분말 칸부터 — 레이어의 양은 그대로). 사람 GT 가 그 말과 맞는다 (IS 51 장: 영역 수 중앙값 1 · 큰 둘이 칸의 99%, PS 64 장: 2 · 100%).
            # 효과 (`rules_check_2026-12-13/regions_check.{py,log,json}` · `sheet_regions.png` — 다른 규칙을 켠 맵에 U1 을 더한 것, guidance 4): 영역 IS 16.5 – 21 → 2 개 · PS 15 – 16.5 → 2 개, 큰 둘에 든 칸 IS 46 – 48% · PS 67 – 71% → 100%,
            # 양은 그대로 (IS 0.36 – 0.43 배 · PS 0.73 – 0.80 배. 넓히지 않으면 0.17 – 0.21 · 0.52 – 0.54 배). IS · PS 밖의 결함의 칸은 바뀌지 않는다 (전의 맵 + U1 = 지금의 `refine` — 세 설정에서 확인).
            # **넓힌 모양은 규칙이 만든 둥근 덩어리이고 자리는 모델이 가장 크게 그린 조각의 자리 그대로다** — 진짜의 IS · PS 는 판의 가장자리에서 들어온다 (가장자리에 닿은 영역에 든 칸 IS 95% · PS 98%, 만든 맵 IS 40 – 50% → 규칙 뒤 66 – 75%).
            # **규모 — 처음에는 걸지 않았고, 그날 저녁 사용자가 규칙으로 걸라고 했다** (규칙 U2): 사용자가 PS 를 더하며 "PS 는 IS 보다는 조금 덜 넓은 영역일 수도 있다 — IS 가 베드 전체에서 40% 이상 안 덮이는 경우라면 PS 는 10% 정도" 라 했을 때는 표에 적어만 두었다.
            # 사람 GT 의 라벨이 그 숫자와 다르기 때문이다 (맵 전체에 대한 몫의 중앙값): HBNU 의 PS 7.7% · IS 는 HBNU 2.9% · 기존 GT 7.2% (40% 를 넘는 것은 51 장 가운데 2 장), **기존 GT 의 PS 는 40.6%** (33 장 가운데 17 장이 40% 이상 — Maraging 14 · BJ_H13 2 · BJ 1.
            # 그 33 장은 2026-11-17 의 판정 — `legacy_review.csv`, Claude 가 사진을 보고, 사람의 확인 전 — 으로 IS 주석에서 PS 가 된 것이다). 사용자에게 알렸고 (그 판정을 다시 볼지는 답 전 — 데이터셋은 건드리지 않았다),
            # **사용자가 이어서 "IS 는 40% 이상, PS 는 20% 이상으로 생성되도록 규모도 규칙으로 걸어줘" 라 했다** → `DefectRule.min_bed_share` (IS 0.40 · PS 0.20 — 전의 `bed_share`), `limit_regions` 가 U1 로 남긴 영역을 그 결함의 칸 수가 맵의 그 몫에 닿을 때까지 넓힌다
            # (결함 없는 분말 칸만 · **스위치를 켠 결함에만** `refine(on=…)` · 모델이 그리지 않은 맵에는 만들어 넣지 않는다 · IS / PS 둘 다면 번갈아 넓힌다 · 끄려면 `REGION_ENFORCE_SIZE` / `size=False` — 끄면 U2 를 넣기 전과 칸 하나 다르지 않다).
            # 효과 (`rules_check_2026-12-13/size_check.{py,log,json}` · `sheet_size.png` · `size_both_test.*` — 뺀 65 배치): 켠 IS 판의 2 – 5% → **전부 40.0%** · 켠 PS 7 – 14% → **전부 20% 이상**, 영역은 두 군데 이하 그대로, 다른 결함은 한 칸도 바뀌지 않는다.
            # **그 결함의 칸의 대부분이 규칙이 넓힌 칸이다** (IS 86 – 95% · PS 29 – 53% — 자리는 모델이, 넓이와 모양은 규칙이 정한다. 모양은 팔각형으로 번진 덩어리), 켠 IS 는 전부 정확히 40.0% (최솟값만 건다), IS 의 양은 진짜의 3 배.
            # 암기 점검의 겹침 수치가 오른다 (표본 시트 평균 0.29 → 0.43 — 넓은 영역끼리 겹쳐서다). **사람 GT 의 라벨은 이 규모가 아니다 (IS 40% 이상은 51 장 가운데 2 장 · PS 20% 이상은 64 장 가운데 26 장) — 사용자의 결정으로 건 규칙이다.**
            # 사진까지 그린 것 (`experiments/generators/figures/slicing_pipeline_c8_rules_size_2026-12-13/` — `sheet_size_compare.png`): 22 · 216 층의 IS 1.0% · 1.7% → 40.0%, 288 층의 PS 4.5% → 20.0%. **판의 40% 를 IS 로 칠한 영역이 사진에서는 분말과 거의 같다** (밝기 +2 – +3) — 그런 쌍을 분할 모델의 학습에 쓰면 판의 40% 가 보이지 않는 IS 라벨이 된다. PS 는 조금 어둡다 (−4).
            # **모양 — 그날 밤 사용자가 규칙으로 걸라고 했다** (규칙 U3: "판 가장자리에서 굽은 경계로 들어오도록 모양도 규칙으로 걸어줘"): `DefectRule.from_edge` (IS · PS), `limit_regions(shape=…)` — U1 로 남긴 영역을 제자리에서 넓히는 대신
            # **그 영역에서 가장 가까운 가장자리 (`REGION_EDGES` = 왼쪽 · 위 · 아래) 에서 반타원꼴 · 물결치는 경계의 영역이 같은 칸 수만큼 판 안으로 들어오게 다시 놓는다** (`_pick_edge` · `_front_field` · `_lay_front`. 결함 없는 분말 칸만 칠한다 · 모델이 그린 칸은 지운다 ·
            # 무작위가 아니라 영역의 자리에서 정해진다 · IS / PS 둘 다면 다른 가장자리에서 · 끄려면 `REGION_FROM_EDGE` / `shape=False` — 끄면 U3 을 넣기 전과 칸 하나 다르지 않다. `--rules` 를 주면 함께 켜진다).
            # 사람 GT 가 그 말과 맞는다 (가장자리에 닿은 영역에 든 칸 IS 95% · PS 98%, 들어온 가장자리는 **왼쪽이 가장 많고 오른쪽은 거의 없다** — IS 0 장 · PS 8%, 깊이의 평균 / 최대 0.5 – 0.8 = 곧은 띠가 아니다). 오른쪽을 뺀 것은 그래서다 (오른쪽에 가까운 영역은 왼쪽으로 옮긴다 — 좌우 반전 증강이 섞어 놓았다).
            # 효과 (`rules_check_2026-12-13/shape_check.{py,log,json}` · `sheet_shape.png` · `sheet_shape_both.png` · `sheet_shape_gt.png` — 뺀 65 배치 · 설정 셋): 가장자리에 닿은 영역의 칸 IS · PS 모두 **100%** (모양을 끄면 PS 67 – 95%), 오른쪽에서 들어온 맵 0, 칸 수 · 영역 수 · 다른 결함은 그대로, 맵 한 장 85 → 28 ms.
            # **영역의 모양은 전부 규칙이 만든 것이다** (반타원 + 물결 — 모델이 정하는 것은 어느 가장자리의 어디쯤인가뿐. 모델이 그린 칸은 IS 의 69 – 90% · PS 의 54 – 64% 만 남는다). 진짜의 여러 경계 (부품 사이로 갈라진 것 · 위와 아래에서 함께 들어온 띠) 는 나오지 않고, 한 빌드의 층마다 들어오는 가장자리가 다르다.
            # 사진까지 그린 것 (`experiments/generators/figures/slicing_pipeline_c8_rules_size_shape_2026-12-13/` — `sheet_shape_compare.png`): 22 층의 IS 는 위 · 아래, 216 층은 왼쪽 · 위, 288 층의 PS 는 왼쪽에서 들어온다. **가장자리에서 들어오게 놓으면 사진 모델이 그 영역을 조금 더 그린다** (IS − 분말 +2 – +3 → +5 – +10 · PS −4 → −6 – −7) — 그래도 영역의 대부분은 분말과 비슷하다 (다섯 층 · seed 하나).
            # **규칙이 고치지 못한 것**: RS 의 줄 수 (진짜는 높이 다섯 군데 · 만든 맵은 열여덟 군데 — 한 줄이 끊긴 것이 아니라 짧은 줄을 여러 높이에 그린다), IS · PS 의 경계의 여러 모양 (규칙이 놓는 것은 반타원꼴 하나다) · 한 빌드의 층에 같은 가장자리를 주는 것, OM 의 양, 레이어마다의 양, 사진 모델이 그 결함을 그리는 정도.
            # **그릴 때 칸을 막아도 모델은 결함을 다른 자리로 옮겨 그리지 않는다** (막은 것과 그린 뒤 지운 것의 결과가 거의 같다) — 같은 쪽을 그릴 때 부품의 반대쪽 칸을 막는 첫 시도는 SE 의 양을 0.85 → 0.42 배로 줄여서 접었고 (`band_attempt.*`), 부품마다 뒤집는 방식으로 바꿨다.
            # compose 확인 (GPU 3, 로그 `logs/gen_labelmap_c8/{sample_rules, smoke_train_quick_rules}_2026-12-13.log`): `sample --rules --guidance 4` (풀런 모델 — `samples/sheet_step030000_seed42_g4_rules.png`. IS · PS 의 규칙을 더할 때마다 다시 돌렸다 — 지금의 시트는 모양의 규칙까지 켠 것, `sample_rules_shape_2026-12-13.log`) · `train --quick`. `gen_label/only_se_rs` 에는 잇지 않았다.
            # **아직 없는 것**: 맵 세트를 저장하는 단계, 맵을 만들 때의 guidance 의 결정 (권한 것은 4 — 사용자의 답 전), 규칙이 고치지 못한 것을 푸는 재학습 (레이어마다의 양 · 쪽을 모델의 입력으로).
  gen_label/dscnn_pretrain_gt_finetune/  # (2026-12-13 저녁 — 코드 · compose · 풀 둘 · 스모크. **두 단계 학습은 그날 밤에 돌았고 2026-12-14 에 점검했다 — 이 항목의 끝. 견줄 실행 `scratch_gt_s512` 는 아직 돌지 않았다**. `PLAN_PRETRAIN_FINETUNE.md`) 위 `gen_label/all_8_defects` 와 같은 모델 (부품 배치 → 결함 여덟 종류의 맵) 을 **두 단계로 학습하는 실험**.
            # 사용자의 결정이다 (그날 슬라이싱 파이프라인의 맵을 보고): "spatter 가 너무 이상한 모양으로 생겨. DSCNN 의 모든 pseudo label 을 먼저 학습한 후에 GT 를 추가학습 하는 실험 프로젝트 (폴더) 진행할거야."
            # **1 단계 (`--stage pretrain`, run `pretrain_dscnn_all_s512`)** = ORNL 빌드 B2 – B5 의 DSCNN 예측을 **모든 층** (13,982 층 — 부품 배치는 CAD, 받는 결함은 대응되는 여섯 RS · RH · SE · SP · OM · DB) → **2 단계 (`--stage finetune`, run `finetune_gt_s512`)** = 그 가중치에서 이어받아 사람 GT 254 장 (기존 GT 99 + HBNU 155 — `all_8_defects` 와 같은 뺀 몫 65 장).
            # **견줄 실행 `scratch_gt_s512`** (`--stage finetune --init none`) = 2 단계와 같은 자료 · 설정으로 처음부터 — 1 단계의 효과 = `finetune_gt_s512` − `scratch_gt_s512`. 두 단계 모두 30,000 step · lr 1e-4 (`map_c8_s512` 와 같다). 이어받는 것은 학습용 가중치 + EMA 사본이고 optimizer · step 은 새로 시작한다.
            # **`all_8_defects` 를 복사해 고친 것이다 — 임포트하지 않는다** (의존은 `common` 과 규칙 폴더 `gen_label/rules/`). 설정 `config_pretrain_finetune.py`, 산출물 `cache · checkpoints · logs/gen_label_dscnn_pretrain_gt_finetune/` (폴더 이름 그대로) 와 그림 `…/dscnn_pretrain_gt_finetune/figures/`,
            # 환경변수 `GEN_LABEL_PRETRAIN_PHASE · _EXTRA`, compose 프로젝트 `defseg-label-pretrain` · 서비스 `defseg-am-label-pretrain`, 로그의 머리말 `[label-pretrain]`.
            # 코드: `data/dscnn_pool.py` (다섯 빌드의 HDF5 를 모든 층 읽어 512² 의 풀로 — CPU 6분, 17,555 층 · 4.6 GB. 칸마다 한 바이트: 아래 4 비트 = 결함 · 0x10 = 부품 · 0x20 = 라벨 있음. 빌드 · 받을 결함은 학습할 때 고른다 `--builds` · `--dscnn-classes`),
            # `data/gt_pool.py` (`all_8_defects` 의 라벨 풀에서 DSCNN 층을 뺀 것), `data/maps.py` (풀의 형식 둘을 받는 묶음 만들기), `data/stage_data.py`, `training/train_map.py` (`--stage` · `--init none|auto|<경로>` · `--resume` · `--auto` = 없으면 처음부터 / 끊겼으면 이어서 / 끝났으면 건너뜀 · **같은 이름의 `last.pt` 가 있으면 멈추는 확인**),
            # `sampling/sheet.py` (앞의 아홉 줄이 `all_8_defects` 의 시트와 같은 배치 · 같은 처음 잡음 — 줄끼리 견준다. 1 단계의 시트에는 DSCNN 의 층 넷이 더 붙는다. 2 단계는 학습 전의 시트 `step_000000.png` 도 그린다), `sampling/held_check.py` (**판정 도구** — compose 의 `check`: 뺀 65 장의 배치로 맵을 만들어 Spatter 의 모양 · 결함마다의 양 · 끈 결함 · 암기를 내고, `all_8_defects` 의 12-13 점검이 저장한 `map_c8_s512` 의 맵을 기준 열로 놓는다 — 같은 65 장 · 같은 잡음).
            # **1 단계가 배우는 것은 사실상 Spatter 와 RS 다** (B2 – B5: Spatter 가 모든 층에 · 판의 5.15% (B4 는 13.1%), RS 12,503 층 · 1.48%. SE 90 층 · OM 844 층 · DB 2,746 층은 칸으로 0.002% · 0.003% · 0.013%). **IS · PS 는 DSCNN 예측에 없고** (대응이 없다) RH 는 다섯 빌드에 한 층도 없다 — 2 단계에서 처음 배운다. 부품 배치는 넷뿐이다 (빌드 넷). B1 은 비교용 빌드라 기본에서 뺐다 (풀에는 들어 있다).
            # **학습 전에 Spatter 의 모양을 쟀다** (`figures/code/spatter_check_2026-12-13/` — 512², Spatter 가 있는 장의 레이어마다의 중앙값): 사람 GT 319 장 — 판의 0.25% · 조각 46 개 · 큰 조각 (100 칸 이상) 에 든 몫 0.00 · 부품 위 0.01 · 부품에서 4 칸 안 0.70.
            # **DSCNN 예측 (B2 – B5) — 1.72% · 179 개 · 0.76 · 0.08 · 0.77** (조각이 4 배 · 대부분이 큰 덩어리 · 부품 위에 8 배 더 자주). 지금 모델 `map_c8_s512` (guidance 2, 뺀 65 장의 배치 — 그 진짜는 0.18% · 38 개 · 0.00 · 0.01 · 0.65) — 0.34% · 66 개 · 0.31 · 0.08 · 0.51.
            # 곧 **지금 모델이 틀리는 것 (큰 덩어리 · 부품 위 · 부품에서 떨어진 곳에 흩음) 가운데 DSCNN 의 Spatter 가 맞는 쪽으로 가진 것은 "부품에 붙어 있다" 하나이고, 나머지는 같은 쪽으로 더 틀려 있다.** 사람 GT 도 장비마다 다르다 — 기존 GT (ORNL 장비) 는 2.56% · 큰 조각 0.62 로 DSCNN 에 가깝고 HBNU 는 0.12% · 0.00 (부품 옆의 작은 점). 사용자가 이상하다고 본 맵은 HBNU 의 배치다.
            # Claude 의 예상: 효과가 작거나 섞여 나올 수 있고, 2 단계 (254 장을 30,000 step) 가 1 단계를 다 덮을 수 있다 — 그래서 2,500 step 마다 EMA 사본 · 시트를 남긴다 (짧게 · 약하게: `--steps 10000 --lr 2e-5`). 이 측정은 사용자에게 알렸다 (실험을 그대로 할지의 답 전).
            # 확인한 것 (로그 `logs/gen_label_dscnn_pretrain_gt_finetune/`): 풀 둘 · B5 의 659 · 660 층이 `all_8_defects` 의 풀과 칸 하나 다르지 않다 · 뺀 65 장과 시트의 아홉 줄이 `all_8_defects` 의 것과 같다 · compose 스모크 (GPU 3 — 사용법 · `all --quick` · 다시 주면 두 단계 다 건너뜀 · `scratch` · `sample` (+ `--rules`) · `check` · 1 단계 없이 `finetune` → 멈춤, GPU 2 · 3 — 두 단계) ·
            # 이어 돌리기 · 덮어쓰기 확인 · 끝나지 않은 1 단계를 받지 않는 것 · 실제 크기 200 step (1 단계 5.97 step/s · 19.1 GB, 2 단계 6.00 step/s · 15.9 GB) · 그 모델로 `check` 가 끝까지 돌고 기준 열의 양이 12-04 의 점검과 맞는다. 스모크 산출물은 지웠다.
            # **폴더 · run · 환경변수의 이름, B1 을 뺀 것, 받는 결함 여섯, 2 단계에 DSCNN 의 SE 층 44 장을 넣지 않은 것, 두 단계의 학습 설정, 견줄 실행, 판정의 기준 P1 – P4 는 Claude 가 정했다** (계획서 §9 — 사용자의 확인 전).
            # **두 단계 학습** (2026-12-13 21:22 – 2026-12-14 00:33, 사용자가 `GEN_LABEL_PRETRAIN_PHASE=all` 로 띄웠다 — 1 단계 93.5분 · 2 단계 97.4분, GPU 2 · 3. 모델 `checkpoints/gen_label_dscnn_pretrain_gt_finetune/{pretrain_dscnn_all_s512, finetune_gt_s512}/last.pt`, 로그 `logs/gen_label_dscnn_pretrain_gt_finetune/train_all_2026-12-13.log`).
            # 2026-12-14 에 뺀 65 레이어의 배치로 점검했다 (`figures/finetune_gt_s512/README.md` — `held_check/step_NNNNNN/` · 장비별 `spatter_by_data.json` · HBNU 슬라이싱 단면 `slicing_maps_2026-12-14/`. guidance 2 · EMA 사본, Spatter 스위치가 켜진 35 장의 레이어마다의 중앙값):
            # **2 단계의 모델은 Spatter 를 `map_c8_s512` 보다 진짜에 가깝게 그린다** — 판의 0.27% (진짜 0.18% · `map_c8_s512` 0.36%) · 조각 53 개 (38 · 67) · 큰 조각에 든 몫 **0.00** (0.00 · 0.34) · 부품에서 4 칸 안 0.60 (0.65 · 0.51). 부품 위의 몫은 조금만 줄었다 (0.046 — 0.010 · 0.071).
            # HBNU 의 배치에서 뚜렷하다 (23 장: 조각 66 → 45 · 큰 조각 0.26 → 0.00, 진짜 21 · 0.00). 12-13 의 슬라이싱 단면 다섯 장을 같은 스위치 · 같은 잡음으로 다시 그리면 Spatter 가 1/4 – 1/7 로 준다 (0.41 – 1.71% → 0.07 – 0.44%, 조각 39 – 181 → 31 – 57).
            # **그것이 1 단계 (DSCNN 예측) 덕인지는 모른다 — 견줄 실행 `scratch_gt_s512` 가 돌지 않았다.** `map_c8_s512` 는 다른 학습 실행이고 (DSCNN 의 SE 층 44 장이 더 들어 있다), 이 모델도 저장 시점마다 Spatter 의 양이 0.10 – 0.69 배로 흔들린다 (모양은 20,000 step 부터 같다).
            # **나빠진 것**: 끈 결함이 더 자주 나온다 (guidance 2: RS 0.57 · SE 0.44 · OM 0.32 · SP 0.30 — `map_c8_s512` 0.21 · 0.31 · 0.14 · 0.13. guidance 4 에서는 RS 0.36 만 남는다), IS 가 더 적다 (0.09 · 0.20 배 — `map_c8_s512` 0.17 · 0.38 배). 기존 GT (ORNL 장비) 의 배치에서는 Spatter 를 진짜의 0.28 – 0.38 배만 그린다.
            # 1 단계만의 모델은 Spatter 를 DSCNN 처럼 그린다 (판의 2.94% · 큰 조각 0.85 · 꺼도 모든 맵에 나온다) — 그 버릇은 2 단계의 10,000 step 까지 남고 20,000 step 부터 없다. 암기: 최대 0.81 은 판 대부분이 PS 인 배치 한 장 (그 진짜 맵도 학습 맵과 0.86 겹친다).
            # 점검 (`check` · 슬라이싱 단면 비교) 은 Claude 가 호스트에서 돌렸다 (GPU 3, 학습이 아니다). 권한 것: `scratch` 를 돌려 1 단계의 효과를 가른다 (사용자의 답 전).
            # **아직 없는 것**: 견줄 실행 `scratch_gt_s512` (약 1시간 45분) 와 그 점검, 맵 세트를 저장하는 단계, 이 모델의 맵으로 사진까지 그려 보는 것.
  gen_label/rules/  # (2026-12-13, 사용자 요청 — 모델이 아니다) **결함 생성 규칙** — 결함 맵을 만들 때 지키는 규칙의 표 (`defect_rules.py` — 값의 단일 출처) · 적용 코드 (`apply.py`) · 설명과 근거 · 측정 (`RULES.md`) · 사람 GT 에서 잰 SE 의 쪽의 표 (`side_directions.json`, 134 레이어).
            # 모델의 코드를 임포트하지 않는다 (numpy · scipy 만 — 결함은 약어로 가리킨다). 거꾸로 `gen_label/all_8_defects` 의 그리기 코드가 이 폴더를 임포트한다 (`from ...rules import apply`).
            # 규칙은 세 갈래다 (T · D · U). **T — 분류 체계의 정의에서 온 것** (`docs/DEFECT_TAXONOMY.md` §3 · §4, `docs/DEFSEGAM_CLASS_UPDATE.md` §3, `classes.json`, DIVA 의 `schema_pbf_2026_11.json` 의 형태 힌트):
            # T1 자리 (SE · OM 은 부품 위 · IS · PS · SP · DB 는 분말 위 · RS · RH 는 어디든 — 테두리 1 칸은 봐준다), T2 형태 (RS = 리코팅 축과 평행한 직선 — 48 칸 미만의 틈을 잇고 길이 48 칸 · 가로세로 비 3 에 못 미치는 조각을 지운다. RH 는 점검만 — 사람 GT 가 줄이 뭉친 띠로 칠해져 있다),
            # T3 헷갈리는 쌍 (부품 위의 SP → OM · 분말 위의 OM → SP — 스위치를 켠 결함으로만, 아니면 지운다). **D — 분류 체계에는 없고 사람 GT 에서 잰 것**: D1 같은 쪽 (SE · OM 은 한 레이어의 모든 부품에서 같은 쪽 —
            # 쪽 (도) 을 받아 부품마다 결함을 좌우 · 상하로 뒤집는다 `face_side`. 쪽은 `pick_side` 가 표에서 사람 GT 의 빈도대로 뽑는다 — 같은 쪽이 아닌 레이어를 뽑으면 쪽 없음. 한 빌드의 층에는 같은 쪽을 준다).
            # **U — 사용자가 준 것**: U1 IS · PS 는 넓은 영역 한두 군데 (`DefectRule.max_regions` — IS · PS 가 2. `limit_regions`: 큰 영역만 남기고 지운 만큼 넓힌다. 값 `REGION_BRIDGE 4` · `REGION_MIN_CELLS 16` · `REGION_SECOND_MIN 0.1` · `REGION_KEEP_AMOUNT True`), **U2 규모 — IS 는 판의 40% 이상 · PS 는 20% 이상** (`DefectRule.min_bed_share` — 같은 `limit_regions` 가 U1 로 남긴 영역을 그 몫까지 넓힌다. 스위치를 켠 결함에만 — `refine(on=…)`. 끄는 값 `REGION_ENFORCE_SIZE` · `size=False`. 2026-12-13 저녁에 더했다), **U3 모양 — IS · PS 는 판 가장자리에서 굽은 경계로 들어온다** (`DefectRule.from_edge` — 같은 `limit_regions` 가 그 영역을 가장 가까운 가장자리 (`REGION_EDGES` = 왼쪽 · 위 · 아래) 에서 들어오는 반타원꼴 · 물결치는 경계의 영역으로 다시 놓는다. 값 `FRONT_ASPECT 1.0 – 1.8` · `FRONT_WAVE 0.22`. 끄는 값 `REGION_FROM_EDGE` · `shape=False`. 2026-12-13 밤에 더했다), **U4 드러난 부품 — IS · PS 의 범위 안에 든 부품은 분말에 덮이지 않는다: 도포 직후 사진에서 드러나고 라벨은 Super Elevation 이다** (2026-12-15, 사용자: "IS 나 PS 범위에 파트영역이 포함될 경우, Deposition 이미지에서는 그 겹쳐진 영역의 파트 부분은 드러나야 정상" · "드러난 부품을 Super Elevation 으로 다시 칠해줘". `DefectRule.exposes_parts` (IS · PS) · `EXPOSED_PART_ABBR = "SE"` · `refine(extents=…)` 가 U3 이 놓은 영역의 범위 — 칠해진 분말 칸뿐 아니라 그 안의 부품 · 다른 결함까지 든 한 덩어리 — 를 내주고 `exposed_zone(part, extents)` 가 범위 안의 부품 화소를 준다. **맵을 바꾸는 규칙이 아니다** — `refine` 의 결과는 그대로이고, 라벨을 SE 로 칠하고 사진을 고치는 것은 부르는 쪽 (`gen_dataset`) 이 사진을 그린 뒤에 한다. 그래서 결함 맵 모델의 `--rules` 시트에는 걸리지 않고, U3 을 끄면 범위가 없어 걸리지 않는다. 범위를 넘겨받는 인자는 `dscnn_pretrain_gt_finetune/sampling/draw.py` 의 `apply_rules(extents=…)` 에만 넣었다 — 주지 않으면 전과 같고, `all_8_defects` 의 그리기 코드에는 넣지 않았다. 인자를 넣은 뒤의 규칙 코드로 다시 만든 라벨 500 장이 넣기 전에 만든 것과 화소 하나 다르지 않다).
            # **맵의 틀은 리코팅 축이 가로다** (변환한 데이터셋 · 라벨 풀 — RS = 가로 줄 · RH = 세로 줄. `classes.json` 의 "세로 줄무늬 = RS" 는 돌리기 전의 DIVA 방향이다).
            # 사람 GT 319 장은 이 규칙에 거의 걸리지 않는다 (자리 밖의 칸 0.6% 이하 · RS 줄의 규칙이 지우는 칸 1.3% · 같은 쪽 규칙이 옮기는 SE 칸 6.5%). 사람 GT 의 IS 칸은 U1 에 2.0% · PS 칸은 0.8% 가 걸린다. **U2 만은 사람 GT 의 라벨이 지나가지 못한다** (IS 40% 이상은 51 장 가운데 2 장 — 사용자의 결정으로 건 규칙). 값 · 갈래 · RH 를 점검만 하는 것 · 뒤집기 · 쪽을 뽑는 법 · 기본을 끔으로 둔 것 · U1 을 거는 방법 (큰 영역을 고르는 기준 · 지운 만큼 넓혀 양을 지키는 것) · U2 를 거는 방법 ("판" = 맵 전체 · 최솟값만 · U1 과 같은 넓히기 · 켠 결함에만 · 없는 맵에는 만들지 않는 것) · U3 을 거는 방법 (어느 가장자리인가 — 모델의 영역에서 가장 가까운 것 · 오른쪽을 뺀 것 · 반타원 + 물결의 모양과 그 값 · 모델이 그린 칸을 지우고 다시 놓는 것) · U4 를 거는 방법 (범위의 정의 · 작은 조각까지 전부 · 그 자리의 SE · OM 을 두는 것 · 맵이 아니라 사진을 그린 뒤에 거는 것) 은 Claude 가 정했다 (`RULES.md` §6 — 사용자의 확인 전).
  gen_dataset/  # (`experiments/generators/gen_dataset/` — 2026-12-14, 사용자 요청. **모델이 아니다 — 학습하지 않는다**) **학습용 생성 데이터셋을 만드는 코드**: 학습해 둔 생성 모델 둘과 결함 생성 규칙을 이어 "슬라이싱 단면 → 결함 맵 → 사진 두 장" 을 사람 GT 데이터셋과 같은 구성의 폴더로 저장한다. 지금 스크립트 하나 — `make_slicing_dataset.py` (`select` → `generate` → `finalize`, 실행법은 §3. compose 는 없다).
            # **생성 모델 둘과 규칙 폴더를 임포트한다** (`..gen_label.dscnn_pretrain_gt_finetune` 의 설정 · 풀 · 확산 · 그리기, `..gen_label.rules`, `..gen_photo.ornl_hbnu_gt` 의 설정 · 모델 읽기 · `draw_layers` — "의존은 common 뿐" 의 예외다. 부르기만 하고 그쪽 코드는 고치지 않았다. 그쪽을 고치면 여기서 만드는 데이터가 바뀐다).
            # `select`: 단면마다 HBNU 사진 틀 (1726 × 1706) 에 놓아 (§2 의 PR-2-1363 맞춤 값을 mm 로 옮겨 세 내보내기에 같이 쓴다 — 0.2 mm 짜리는 늘인다) 부품의 몫을 재고 1% 미만을 뺀 뒤, 무작위 순서로 훑으며 이미 고른 층에서 3 층 안의 것 · 고른 단면과 512² 의 IoU 가 문턱 (0.90 → 0.95 → 0.98 → 0.99 로 차례로 푼다) 이상인 것을 건너뛴다. 그래도 모자라면 고른 층에서 가장 먼 층부터 채운다 (`selection.json` 의 `stage: "spread"`).
            # 레이어마다의 조건: 스위치 = HBNU 사람 GT 의 학습 레이어 155 장의 조합에서 무작위 (Spatter 를 끄고, 남는 결함이 없으면 다시 뽑는다), SE / OM 의 쪽 = 내보내기마다 하나 (`downskin4` 는 PR-2-1363 의 진짜 라벨 세 층의 평균 +116°, `BH` −156.5° · `veltzparts` +120° 는 쪽의 표에서 무작위), 밝기 입력 = HBNU 장비 2 번의 사람 GT 레이어의 값에서 무작위 (11 – 97), seed.
            # `generate`: 묶음 8 장씩 — 결함 맵 (그리는 단계마다 자리의 규칙 T1 + "Spatter 는 어느 칸에도 없다") → 그린 뒤의 규칙 (T3 · D1 · T2 · U1 · U2 · U3) → 1036² 의 라벨 → 사진 두 장 → **드러난 부품 (규칙 U4, 2026-12-15 — `expose_parts`: IS · PS 의 범위 안의 부품 화소를 라벨은 Printed → SE, 도포 직후 사진은 용융 직후 사진의 화소로. 사진 모델에는 바꾸기 전의 라벨을 준다)**. **맵의 처음 잡음은 묶음마다 seed 하나라 묶음의 크기 (`BATCH` 8) 를 바꾸면 맵이 달라진다** (사진의 잡음은 레이어마다의 seed). `meta/{id}.json` 이 끝난 레이어의 표시다. `finalize`: `index.csv` · `classes.json` · `manifest.json` · `layer_stats.csv` 와 그림 (`figures/<데이터셋 이름>/{samples.png, stats.json}`).
            # **만든 것**: `Data/Generated/Generated_Dataset_slicing500_no_spatter_pbf-2026.11/` (500 레이어 — §2 의 "생성 데이터". 2026-12-14 18:34 – 20:02, GPU 2 · 3. Claude 가 호스트에서 띄웠다 — 사용자가 "500 레이어를 만들어줘" 라 한 것이고 학습이 아니다). 그림 · 수치는 이 폴더의 `figures/<데이터셋 이름>/`, 로그는 `logs/gen_dataset/`.
            # 확인한 것: Spatter 0 px · v6 의 로더와 v7 의 `load_synth_samples` 가 500 장을 읽는다 · 첫 묶음 8 장이 따로 그린 것 (스모크) 과 화소 하나 다르지 않다. **재지 않은 것**: 그린 결함을 분할 모델이 그 클래스로 읽는가 (이 데이터를 섞은 학습은 v7 의 `gen500leak` — §2).
            # **2026-12-15 — 그 데이터셋을 고쳤다** (§2 의 ⑦. Claude 가 호스트에서 돌렸다 — GPU 3, 맵 단계만 7분 35초, 학습이 아니다): 명령 `expose` 를 더해 (`cmd_expose` — 맵 단계를 같은 seed 로 다시 돌려 범위를 얻고, 다시 만든 라벨이 저장한 것과 같은지 확인한 뒤 고친다. 끝난 레이어의 표시는 meta 의 `"exposed"`) 125 장을 고치고 `finalize` 를 다시 돌렸다.
            # 확인한 것: 다시 만든 라벨이 500 장 모두 저장한 것과 같았다 · 고친 125 장의 바뀐 화소가 전부 Printed → SE 이고 점검에서 따로 되찾은 범위와 같다 · 도포 직후 사진은 구역과 둘레 3 화소에서만 바뀌었다 · 용융 직후 사진 500 장과 나머지 375 장은 그대로 · 새 코드의 `generate` 로 처음부터 만든 첫 묶음 8 장이 "옛 것 + `expose`" 와 바이트까지 같다 · 두 로더가 500 장을 읽는다 (`…/code/exposed_part_check_2026-12-15/after_fix.log`).
            # `index.csv` · `layer_stats.csv` 에 `exposed_se_px` 열이 생겼고 `finalize` 는 U4 를 걸지 않은 레이어가 있으면 멈춘다. 그림 폴더의 `samples.png` · `random10_4col.png` 는 고친 뒤의 것으로 다시 만들었다 (고치기 전의 것은 점검 폴더에). 로그 `logs/gen_dataset/{expose, finalize}_slicing500_no_spatter_2026-12-15.log`.
            # 폴더 이름 `gen_dataset` · `Data/Generated` · 데이터셋의 이름 · `process_code` 의 `synth_` 머리말 (v7 의 읽기에 맞춘 것) · 그림을 데이터 폴더가 아니라 이 폴더의 `figures/` 에 둔 것 · compose 를 만들지 않은 것은 Claude 가 정했다 (사용자의 확인 전).
experiments/segmentation/dscnn/      # 버전이 아니다 — **DSCNN 의 재구현** (Scime et al. 2020 의 표 3 – 6: global · regional U-Net · localization 세 갈래, 1,400만 파라미터) 을 사람 GT 만으로 학습해
            # DefSeg-AM 과 같은 검증 레이어에서 견주는 실험 (2026-11-23). ORNL 이 배포한 DSCNN 예측 (HDF5 의 segmentation_results) 과는 다른 것이다 — 그 모델의 가중치는 공개되지 않았다.
            # 클래스 · 데이터셋 · fold · 채점은 **v6 를 임포트해** 그대로 쓰고 (비교 그림은 v7 의 `compare_gt_v7` 의 함수도 부른다), 모델 · 타일 데이터 · 학습만 새로 썼다.
            # 학습 방식은 논문을 따른다 (원본 해상도 타일, Adam 1e-4, EMA 0.9999, 중앙값 빈도 가중치, 잡음 · 밝기 이동 9 가지, 회전 · 반전 없음, 100 epoch).
            # 논문에 없어 정한 것 (8 소스를 한 모델로, 한 배치에 여러 소스를 섞는 것, 2022 판 소스의 타일 크기 등) 은 `experiments/segmentation/dscnn/config_dscnn.py` 의 "정함" 과 `experiments/segmentation/dscnn/docker/README.md` 에 있다. compose 는 experiments/segmentation/dscnn/docker (DSCNN_PHASE, GPU 1대)
            # 2026-11-23 에 `inlayer` 의 100 epoch 풀런 둘이 끝났다 (seed 42, 각 136분). 결함 mIoU (원본 해상도 / 1036², `last.pt`): 논문의 가중치 0.336 / 0.367 (`dscnn_native_10cls_gt-s42`),
            # v6 의 가중치 0.398 / 0.448 (`…-sqrtw-s42`) — v6 는 0.467 / 0.533. v6 의 가중치를 쓴 쪽은 epoch 13 쯤부터 오르지 않았다 (10 epoch 시험 실행이 0.410). 표와 읽는 법은 `experiments/segmentation/dscnn/docker/README.md` 의 "풀런".
            # **2026-12-17 — 생성 데이터를 섞는 학습을 더했다** (사용자 요청: "DSCNN 재구현 모델도 똑같이 생성데이터를 학습해서 성능이 오르는지 확인하고 싶어". `--synth-set` · `--synth-share` 0.3 · `--allow-leak`, `data/tiles.py` 의 `MixedTileBank`. 세트를 읽는 함수는 v7 의 것을 부른다). run `dscnn_native_10cls_gt-sqrtw-gen500leak-s42` — **풀런은 아직 돌지 않았다**.
            # 기준선의 HBNU 검증 43 장 점수를 처음 쟀다 (원본 해상도): `sqrtw` 0.077 · 논문의 가중치 0.101 (v6 0.102 · v7 gen500leak 0.148). 몫을 타일로 센 것 (화소로는 약 20%) · 생성 사진을 1726 × 1706 으로 늘여 자른 것 (T = 212) · ū 하나 · 견줄 기준선을 `sqrtw` 로 잡은 것은 Claude 가 정했다 (사용자의 확인 전). v7 의 gen500leak 과 같은 누출이 있다 — 올라도 증거가 아니다.
```

- **폴더 묶음 (2026-12-10 · 11, 사용자 요청 — "폴더가 너무 많아서 헷갈린다, 같은 종류끼리 한 폴더로")**: 루트의 폴더를 종류별로 묶었다.
  실험 코드는 전부 `experiments/` 아래다: `experiments/segmentation/` = 분할 모델 — v1 – v9 와 `dscnn` (DSCNN 재구현), `experiments/generators/` = `gen_photo/only_ornl_gt` · `gen_photo/ornl_hbnu_gt` (2026-12-11 에 `gen_photo/only_ornl_gt` 에서 갈랐다 — 위의 나무) · `gen_label/only_se_rs` · `gen_label/all_8_defects` (이 넷은 2026-12-13 에 묶음 둘로 한 겹 더 갈랐다 — 그때까지의 이름은 `gen_photo` · `gen_photo_hbnu` · `gen_labelmap` · `gen_labelmap_c8`, 아래 "생성 모델의 묶음").
  `reference/` = `Vision_GT` · `Vision_GT_HDF5_DSCNN` · `Vision_GT_Stage2` · `seung_dscnn` (참고 자료 — `.gitignore`), `Data/` = `ORNL` · `HBNU` (§2) · `Generated` (2026-12-14 — 생성 모델이 만든 학습용 데이터, §2 의 "생성 데이터").
  RuleSynth 의 계획서는 `docs/PLAN_RULESYNTH.md` 로 옮겼다 (옛 `rulesynth/` 폴더는 없다). `dino_clustering_seung/` 은 2026-12-10 에 지워졌다.
  루트에 남은 폴더: `Data` · `common` · `experiments` · `scripts` · `docs` · `paper` · `reference` · `cache` · `checkpoints` · `logs` · `venv` (`figures` 는 2026-12-11 에 실험 폴더 안으로 들어갔다 — 아래 "그림 폴더").
  (이틀에 걸쳐 두 번 옮겼다 — 2026-12-10 에는 루트에 `versions/` (v1 – v9) · `generators/` 를 만들고 `dscnn/` 은 루트에 두었다. 2026-12-11 에 사용자가 이름을 다시 골라 지금의 `experiments/{segmentation, generators}` 가 됐고 `dscnn` 도 `segmentation/` 으로 들어갔다.
  그 하루 사이의 기록 — `logs/grouping_smoke_2026-12-10/` 의 로그 — 에 나오는 `versions/…` · `generators/…` · 루트의 `dscnn/…` 는 지금의 `experiments/segmentation/…` · `experiments/generators/…` · `experiments/segmentation/dscnn/…` 다.)
  **바뀐 것**: 모듈 이름 (`python -m DefSeg_AM.experiments.segmentation.v6_diva.…`, `python -m DefSeg_AM.experiments.segmentation.dscnn.…`, `python -m DefSeg_AM.experiments.generators.gen_photo.only_ornl_gt.…`),
  compose 의 자리 (`cd experiments/segmentation/v9_staged/docker`, `cd experiments/segmentation/dscnn/docker`, `cd experiments/generators/gen_photo/only_ornl_gt/docker`),
  실험 폴더 안에서 `common` 을 부르는 상대 임포트의 점 (`from .....common.models.model import …` — 하위 폴더에서 다섯, 패키지 바로 아래의 `config_vN.py` · `config_dscnn.py` 에서 넷),
  `dscnn` 이 버전을 부르는 임포트 (같은 `segmentation/` 안이라 `from ...v6_diva import …`), 루트 `scripts/` 가 실험 코드를 부르는 임포트 (`from ..experiments.segmentation.v6_diva import …`, `from ..experiments.segmentation.dscnn… import …`),
  compose 의 볼륨 경로 (`../../../..` 가 repo), 파일 자리로 repo root 를 찾는 곳 (`config_vN.py` · `config_dscnn.py` 의 `OUTPUT_DIR = parents[3]`), v1 – v4 의 `scripts/run_*.sh`.
  **그대로인 것**: 폴더 이름 자체 (`v6_diva`, `dscnn` … — 생성 모델의 폴더 이름은 그때는 그대로 두었고 2026-12-13 에 따로 바꿨다), 버전끼리의 임포트 (`from ...v6_diva import config_v6` — 같은 `experiments/segmentation/` 안이라 그대로 풀린다), `common/` · 루트 `scripts/` 의 자리 (VPPM 이 `DefSeg_AM.common` 을 임포트한다),
  산출물 폴더 (`cache/` · `checkpoints/` · `logs/` 와 그 안의 이름 — `cache/gen_labelmap/`, `cache/v8_norm/`, `logs/dscnn/`. 그림 폴더 `figures/` 는 이 묶음 때는 루트에 그대로 두었고, 바로 뒤에 따로 옮겼다 — 아래 "그림 폴더"), run 이름, 환경변수, compose 의 프로젝트 · 서비스 · 이미지 이름.
  **고치지 않은 기록**: 각 실험의 `figures/` · 루트의 `logs/` 안의 스크립트 · md · json 에 적힌 `DefSeg_AM.v6_diva…` · `DefSeg_AM.dscnn…` · `v9_staged/…` · `gen_photo/…` 는 묶기 전의 이름이다 — 그 스크립트를 다시 돌리려면 임포트를 새 이름으로 고쳐야 한다.
  아래의 설명에서 `v6_diva/…` 처럼 폴더를 적은 곳은 `experiments/segmentation/` · `experiments/generators/` 를 앞에 붙여 적었다. 붙지 않은 맨 이름 (`dscnn`, `v9_staged`, 생성 모델은 `gen_photo/only_ornl_gt` 처럼 `<묶음>/<판>`) 은 그 묶음 안의 폴더를 가리킨다.
- **그림 폴더 (2026-12-11, 사용자 요청 — "figures 도 experiments/ 안으로, 각 모델과 관련된 폴더에")**: 루트의 `figures/` 는 없다.
  그림 · 결과 표 · 점검 기록은 **그것을 만든 실험의 폴더 안** `experiments/<묶음>/<실험>/figures/` 에 있다.
  - **run 의 폴더** 는 이름 그대로 그 실험 아래다: `…_10cls_v6` → `experiments/segmentation/v6_diva/figures/<run>/`, `…_v7-N-s42` → `v7_aug/figures/`, `…_v8-B-s42` → `v8_norm/figures/`,
    `…_v9-GS-s42-S3` → `v9_staged/figures/`, `…_11cls_v5` · `…_v5-soot2sp` → `v5_gtonly/figures/`, `…_11cls_v4` → `v4_11cls/figures/` (v3 · v2 도 같다),
    `vits14_dpt_dual_sz1036_1gpu_nanfix` → `v1_12cls/figures/`, `dscnn_native_…` → `dscnn/figures/`.
    **어느 실험인가는 run 이름이 정한다** — 이름의 마지막 `_v<N>` 또는 앞의 `dscnn_` (`common/config.py` 의 `run_figure_dir` · `experiment_of_run`). v6 의 학습 · 채점 코드를 v7 · v8 · v9 가 `--run-name` 으로 부르기 때문이다.
    그래서 v7 – v9 의 run 폴더 안쪽에는 전처럼 `v6/` 가 낀다 (`experiments/segmentation/v7_aug/figures/<run>/v6/cv/<fold>/…`). `_v<N>` 이 없는 run 이름을 v6 – v9 의 코드에 주면 ValueError 로 멈춘다.
  - **실험의 비교 · 점검** 은 앞의 `vN_` 을 떼었다: `figures/v7_compare` → `v7_aug/figures/compare`, `figures/v8_compare` · `v8_check` · `v8_norm` → `v8_norm/figures/{compare, check, norm_sets}`,
    `figures/illumination_check` → `v8_norm/figures/illumination_check` (v8 계획의 근거가 된 측정), `figures/v9_compare` · `v9_checks` → `v9_staged/figures/{compare, checks}`.
  - **생성 모델**: `figures/genaug/*` → `experiments/generators/gen_photo/only_ornl_gt/figures/*` (`fill_w256` · `fill_w256_cond_gtall` · `q0` · `sanity` · `sets` — 사이의 `genaug/` 가 없어졌다. 그 가운데 `fill_w256_cond_gtall` 은 같은 날 폴더를 가르며 `experiments/generators/gen_photo/ornl_hbnu_gt/figures/` 로 다시 옮겼다),
    `figures/gen_labelmap/*` → `gen_label/only_se_rs/figures/*`, `figures/gen_labelmap_c8/*` → `gen_label/all_8_defects/figures/*`.
    (사진 생성 모델의 옛 기록은 2026-12-01 부터 디스크에서는 `figures/gen_photo/` 에 있었고 git · 코드 · 문서는 `figures/genaug/` 라 했다 — 이번에 한 곳으로 모였다.)
  - **여러 버전을 한 그림에 놓은 비교** (루트 `scripts/` 가 만든 것) 는 `experiments/segmentation/figures/` 에 있다: `compare_gt_all` · `compare_ornl_all` · `compare_v3_v4_multi_build` · `comparison_v1_v2_v3` · `native_v1_v2_v3` · `dscnn_vs_defsegam`.
    규칙 기반 시제품 (`scripts/synth_prototype/`) 의 그림은 `experiments/generators/figures/synth_prototype/` 다. **생성 모델 여럿을 함께 쓴 것도 `experiments/generators/figures/` 에 둔다** (2026-12-13 사용자 결정 — 한 모델의 `figures/` 에 넣지 않는다. 지금 넷: `slicing_pipeline_c8_2026-12-13/` = 결함 맵 모델 → 사진 모델, `slicing_pipeline_c8_rules_2026-12-13/` = 같은 것을 결함 생성 규칙을 켜고, `slicing_pipeline_c8_rules_size_2026-12-13/` = 거기에 규모의 규칙까지, `slicing_pipeline_c8_rules_size_shape_2026-12-13/` = 거기에 모양의 규칙까지. 2026-12-14 에 다섯째 — `slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_2026-12-14/` = 규칙 전부를 켠 채 결함 맵 모델만 두 단계 학습 모델 `finetune_gt_s512` 로 바꾼 것: Spatter 가 적고 작게 나온다 (판의 0.29 – 1.69% → 0.05 – 0.43% · 큰 조각에 든 몫 0.33 · 0.85 → 0.00 · 0.39), IS 를 켠 두 층 가운데 22 층에는 IS 가 나오지 않았다 (모델이 그리지 않았다 — 규칙은 만들어 넣지 않는다), 사진에서 216 층의 IS (판의 40%) 는 분말과 같다 (+0). 그 폴더의 `README.md`. 여섯째 — `slicing_pipeline_dscnn_pretrain_gt_finetune_rules_size_shape_no_spatter_2026-12-14/` = 그것을 **Spatter 만 빼고** (사용자 요청 — Spatter 의 스위치를 끄고 그리는 단계마다 그 채널을 모든 칸에서 끈다. 다시 학습하지 않았고 저장소의 코드도 고치지 않았다 — 스크립트 안에서만): Spatter 는 다섯 층 모두 0 칸, 스위치를 끄면 다른 결함도 다르게 그려진다 (전의 맵과의 겹침 RS 0.62 – 0.80 · SE 0.20 – 0.37 · OM 0.40 – 0.80)). (이 두 자리 · `illumination_check` 의 자리 · 떼어 낸 `vN_` 은 Claude 가 정했다 — 사용자의 확인 전.)
  - **`README.md` 가 두 겹으로 있다** (2026-12-13, 사용자 요청 — "모든 figures 폴더에도 md 파일을 만들어서 설명 추가", 이어서 "figures/ 폴더 안에 실험별 하위 폴더가 있을 경우 그 하위 폴더에 md 파일을 만들고, figures/ 폴더에는 간단하게 비교할 수 있게 요약 한두 줄과 표"):
    그림 폴더 16 곳 — 실험 14 개의 `figures/` 와 공용 둘 (`experiments/segmentation/figures/` · `experiments/generators/figures/`) — 과, 그 바로 아래의 하위 폴더 49 곳 (run 폴더 · 비교 · 점검 폴더) 에 하나씩 — 65 개 (그날 오후의 수다. 저녁에 점검 폴더를 `code/` 안으로 옮기며 `code/README.md` 가 더해졌고 — 아래 — 생성 모델 쪽의 폴더도 늘었다).
    **`figures/README.md` 는 짧다**: 결론 한두 줄 + 하위 폴더끼리 견주는 표 (run 마다의 결함 mIoU · 생성 모델은 점검에서 나온 값) + 하위 폴더의 `README.md` 로 가는 링크.
    **하위 폴더의 `README.md`** 에 자세한 것이 있다: 무엇을 학습한 실행인가 (사람 GT · DSCNN 예측 · 생성 데이터를 썼는가) · 그 폴더의 채점을 다 모은 표 · 들어 있는 파일 · 알아 둘 것 (성능으로 읽어도 되는 값과 학습한 레이어에서 잰 값, 다시 만들 수 없는 것).
    **표의 수치는 그날 채점 파일 (`metrics.json` · `per_class_metrics.csv` · 비교 · 점검의 md · json) 에서 옮겨 적은 것이다 — 정본이 아니다** (정본은 그 파일들과 계획서 · 결과 문서 · `docker/README.md`).
    run 폴더나 점검 폴더를 더하면 그 폴더에 `README.md` 를 쓰고 위의 `figures/README.md` 의 표에 한 줄을 더한다. 다시 채점해 값이 바뀌면 두 곳을 다 고친다.
    코드가 그림 폴더를 훑는 곳 (v7 · v8 의 `scripts/compare_runs.py`) 은 run 이름의 꼴로만 찾으므로 이 파일에 걸리지 않는다. (파일 이름 `README.md` · 표에 넣은 값 · 적은 범위는 Claude 가 정했다 — 사용자의 확인 전.)
  - **그림 · 데이터 폴더 안의 `code/` — 그림 (데이터) 이 아닌 것을 가르는 표시다** (2026-12-13, 사용자 요청 — "figures 나 Data 폴더에 진짜 데이터나 피규어가 아니라 관련 코드 폴더들이 있어 헷갈린다", 이어서 "점검 폴더들이 헷갈린다 — code 폴더 안에 점검 폴더들을 넣어"). 두 가지다:
    ① **점검 폴더 (이름에 `check` 가 든, 그때 한 번 돌린 스크립트와 그 결과의 폴더) 는 통째로 그 자리의 `code/` 안에 있다** — 9 곳:
    `gen_label/all_8_defects/figures/code/pool_check_2026-12-03/` · `…/figures/map_c8_s512/code/{held_check_2026-12-04, placement_check_2026-12-13, rules_check_2026-12-13}/` ·
    `gen_label/only_se_rs/figures/code/cad_check_2026-12-02/` · `…/figures/map_s512/code/held_check_2026-12-02/` · `gen_photo/only_ornl_gt/figures/fill_w256/code/check_2026-11-18/` ·
    `gen_photo/ornl_hbnu_gt/figures/fill_w256_cond_gtall/code/noframe_check_2026-12-04/` · `Data/HBNU/code/check_report_of_raw(2026-11-27)/`. 안의 구성은 그대로다 (스크립트와 결과 — `summary.md` · json · log · png · npz — 가 함께 있다. 스크립트는 고치지 않았다).
    ② **그림을 만든 폴더에 스크립트가 함께 있던 곳 (이름에 `check` 가 없는 8 곳) 은 폴더를 제자리에 두고 스크립트만 그 안의 `code/` 에 있다**: `experiments/generators/figures/slicing_pipeline_c8_2026-12-13/` · `…/slicing_pipeline_c8_rules_2026-12-13/` (이 하나는 같은 날 다른 세션이 만들며 그렇게 두었다) ·
    `gen_label/only_se_rs/figures/{dscnn_se_2026-12-02, map_s512/guidance_sheets_2026-12-03, map_s512/hbnu_slicing_2026-12-03}/` · `gen_photo/only_ornl_gt/figures/{fill_w256/labelmap_samples_2026-11-18, fill_w256/labelmap_samples_novel_2026-11-18, sets/w600_v1/samples_by_class}/`.
    이쪽 스크립트 가운데 자기 폴더를 `Path(__file__).resolve().parent` 로 찾던 5 개에는 `.parent` 를 하나 더 붙였다 (결과를 전처럼 그림 폴더에 쓴다. 그 밖의 내용은 그대로다).
    **점검을 새로 할 때**: 수치 · 스크립트가 주인 점검은 `<그 run 폴더 또는 figures>/code/<이름>_check_<날짜>/` 를 만들어 스크립트와 결과를 함께 두고, 그림이 주인 것은 그림 폴더를 만들고 스크립트만 그 안의 `code/` 에 둔다 (`OUT = Path(__file__).resolve().parent.parent`).
    `code/` 마다 무엇이 들었는지 적은 `README.md` 가 있다 (7 개). 저장소의 코드가 만드는 점검 결과 (`v8_norm/figures/check/` · `v9_staged/figures/checks/` · v6 의 `dataset_checks/` 처럼 스크립트가 없는 결과 폴더) 는 옮기지 않았다 — 코드가 그 자리에 쓴다.
    **옮긴 점검 폴더를 실행 때 읽는 곳은 하나다**: 슬라이싱 파이프라인 스크립트 둘이 `fill_w256_cond_gtall/code/noframe_check_2026-12-04/noframe_check.json` (공정의 층별 밝기) 을 읽는다 — 그 경로를 고쳤다.
    옛 기록 (점검 폴더 안의 md · json · log · 스크립트, `gen_label/rules/side_directions.json` 의 `measured`) 에 `code/` 없이 적힌 경로는 옮기기 전의 자리다. **`data/` 패키지 (각 실험의 데이터 읽기 코드) 는 이 일과 무관하다 — 이름을 바꾸지 않았다** (사용자: "2번만").
    (어느 폴더가 ① 이고 어느 폴더가 ② 인가 — 이름에 `check` 가 있는가 — 와, `code/` 를 점검 폴더가 있던 자리마다 따로 둔 것은 Claude 가 읽은 뜻이다 — 사용자의 확인 전.)
  - **코드**: `common/config.py` 에 `FIGURE_DIR` 은 이제 없다 — 대신 `experiment_figure_dir(<실험>)` · `run_figure_dir(<run>)` · `SEGMENTATION_FIGURE_DIR` · `GENERATORS_FIGURE_DIR`.
    각 `config_vN.py` · `config_dscnn.py` · 생성 모델 설정의 `FIGURE_DIR` 은 자기 폴더의 `figures/` 이고, `config_v6.run_fig_dir` 는 run 이름으로 실험을 찾는다.
    생성 모델의 `git_rev()` 는 자기 폴더의 `figures/` 를 빼고 dirty 를 본다 (그림이 코드 폴더 안에 있어서). compose 의 볼륨은 그대로다 — repo 전체가 rw 로 마운트되어 있다.
  - **고치지 않은 기록**: 각 실험의 `figures/` 안의 md · json · 스크립트와 `logs/` 에 `figures/…` 로 적힌 경로는 옮기기 전의 자리다 (그 스크립트를 다시 돌리려면 출력 경로도 고친다).
  - **확인한 것** (로그 `logs/figures_move_2026-12-11/`): 옮긴 파일 1,645 개 그대로 · 모듈 248 개 임포트 · compose 12 개 `config` · v7 · v8 · v9 의 `compare` 와 v5 · v6 의 요약을 다시 만들면 추적 중인 표와 한 글자도 다르지 않다 ·
    compose 스모크 10 개 (v6 · v7 · v9 `cv --quick`, v8 "보정 없는 세트 = 기준선" 의 loss 일곱 개가 기록과 같다, dscnn, 생성 모델 셋) 가 새 자리에 쓰고 루트에 `figures/` 를 다시 만들지 않는다 · v2 – v5 컨테이너에서 새 폴더가 보이고 쓸 수 있다.
- **생성 모델의 묶음 (2026-12-13, 사용자 요청 — "experiments/generators 폴더 안에 gen_label 과 gen_photo로 한 번 더 분기해서 폴더 옮겨줘")**: `experiments/generators/` 아래를 묶음 둘로 한 겹 더 갈랐다 — 사진을 그리는 모델은 `gen_photo/`, 결함 맵을 만드는 모델은 `gen_label/`.
  묶음 이름 `gen_photo` 가 그때의 실험 폴더 이름과 겹쳐서 안쪽 폴더의 이름도 바꿨다 (사용자: "폴더 이름을 보고 실험이 어떤 실험이었는지 알 수 있게 가독성 있게 지어줘. 예를들면 기존 gen_photo는 ORNL GT만 학습했었으니간 only_ornl(gt) 라고 하던가". 네 이름은 그 기준으로 Claude 가 지었다 — 사용자의 확인 전):
  - `gen_photo/` → **`gen_photo/only_ornl_gt/`** — 결함 맵 → 사진, 기존 (ORNL) 사람 GT 만 학습한 판 (모델 `fill_w256`)
  - `gen_photo_hbnu/` → **`gen_photo/ornl_hbnu_gt/`** — 결함 맵 → 사진, 기존 GT 와 HBNU GT 를 다 학습한 판 (모델 `fill_w256_cond_gtall`)
  - `gen_labelmap/` → **`gen_label/only_se_rs/`** — 부품 배치 → 결함 맵, 결함은 SE · RS 만 (모델 `map_s512`)
  - `gen_labelmap_c8/` → **`gen_label/all_8_defects/`** — 부품 배치 → 결함 맵, 결함 여덟 종류 전부 (모델 `map_c8_s512`)
  - (그날 저녁에 더한 것) **`gen_label/dscnn_pretrain_gt_finetune/`** — 부품 배치 → 결함 맵, DSCNN 예측을 먼저 학습하고 사람 GT 를 추가로 학습하는 두 단계 실험 (옛 이름이 없다 — 산출물 폴더도 `gen_label_dscnn_pretrain_gt_finetune` 다. 위의 나무)

  **바뀐 것**: 모듈 이름 (`python -m DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.training.train_fill`, `…generators.gen_label.all_8_defects.…`), compose 의 자리 (`cd experiments/generators/gen_photo/only_ornl_gt/docker`),
  `common` 을 부르는 상대 임포트의 점 (하위 폴더에서 여섯 · 설정 파일에서 다섯), compose 의 볼륨 경로 (`../../../../..` 가 repo), repo root 를 찾는 `parents[5]` (네 폴더의 `training/train_*.py`),
  `common/config.py` 의 생성 모델 이름 (`"gen_photo/only_ornl_gt"` 처럼 묶음까지 적는다), 문서가 실험을 부르는 이름 (`<묶음>/<판>`), 그림의 자리 (`experiments/generators/<묶음>/<판>/figures/` — 폴더째 옮겼다).
  **그대로인 것 — 옛 이름이 남아 있는 곳**: 산출물 폴더 (`cache · checkpoints · logs/` 아래의 `genaug` · `gen_photo_hbnu` · `gen_labelmap` · `gen_labelmap_c8`), run 이름, 환경변수 (`GENAUG_*` · `GEN_PHOTO_HBNU_*` · `GEN_LABELMAP_*` · `GEN_LABELMAP_C8_*`),
  compose 의 프로젝트 · 서비스 · 이미지 이름, 설정 파일의 이름 (`config_genaug.py` · `config_photo_hbnu.py` · `config_labelmap.py` · `config_labelmap_c8.py`), 로그의 머리말 · 로거 이름, 세트에 적히는 `labeler`,
  어느 모델의 것도 아닌 `experiments/generators/figures/` (규칙 기반 시제품). 코드의 동작은 바꾸지 않았다 (고친 것은 임포트 · 경로 · 주석 · 안내문).
  **`gen_photo` 는 이제 묶음의 이름이다** — 옛 기록의 `experiments/generators/gen_photo/synth/…` · `DefSeg_AM.experiments.generators.gen_photo.synth…` 는 지금의 `…/gen_photo/only_ornl_gt/synth/…` 다 (옛 모듈 이름은 임포트되지 않는다).
  **고치지 않은 기록**: 각 실험의 `figures/` · 루트의 `logs/` 안의 스크립트 · md · json (같은 날 다른 세션이 쓴 `gen_label/all_8_defects/figures/map_c8_s512/code/placement_check_2026-12-13/` 의 스크립트도 — 옛 이름 `…generators.gen_labelmap_c8…` 을 임포트한다). 다시 돌리려면 임포트를 새 이름으로 고친다.
  **확인한 것** (로그 `logs/generators_regroup_2026-12-13/`): 모듈 임포트 (생성 모델 92 개 전부 · 저장소의 실험 · 공용 코드 282 개 — 임포트되지 않은 6 개는 인자를 받아 바로 도는 `scripts/synth_prototype/` 의 스크립트로 이 일과 무관하다) · compose 13 개 `config` ·
  네 폴더의 compose 스모크 (GPU 3 — 사용법, `gen_photo` 둘의 `selftest`, 넷의 `train --quick` 과 풀런 모델의 `sample`) 가 새 자리의 `figures/` 에 쓰고 옛 폴더나 묶음 바로 아래의 `figures/` 를 만들지 않는다 ·
  `gen_photo/ornl_hbnu_gt` 의 덮어쓰기 확인 (인자 없음 → 멈춤 — 학습을 돌리지 않고 확인) · 옮긴 코드로 `fill_w256_cond_gtall` 의 12-04 점검 8 장을 다시 그리면 저장해 둔 것과 화소 하나 다르지 않다 · 문서의 상대 링크 (생성 모델 쪽에 깨진 것 0). 스모크 산출물은 지웠다.
- **폴더 이름은 `vN_<한 단어>` 다** (2026-11-27 에 붙였다 — 폴더만 보고 무슨 실험인지 알 수 있게. 단어는 Claude 가 골랐다):
  `v1_12cls` · `v2_8cls` · `v3_10cls` · `v4_11cls` (클래스 수) · `v5_gtonly` (사람 GT 전용) · `v6_diva` (DIVA 레이블 체계 pbf-2026.11) ·
  `v7_aug` (생성 레이어 · 증강) · `v8_norm` (밝기 · 조명 보정) · `v9_staged` (단계를 이어 학습). 문서에서 버전을 부를 때는 그대로 v6, v7 이라 한다.
  바뀐 것은 폴더 이름과 그것을 가리키는 임포트 · 경로뿐이다 — 모듈은 `python -m DefSeg_AM.experiments.segmentation.v6_diva.…`, 임포트는 `from ...v6_diva import config_v6`.
  **그대로 `vN` 인 것**: 실행 이름 (`…_10cls_v6`), 환경변수 (`DEFSEG_V6_PHASE`), compose 의 서비스 · 이미지 · 프로젝트 이름, 폴더 안의 파일 이름 (`config_v6.py`, `PLAN_v6.md`),
  산출물 폴더 (run 의 그림 폴더 안쪽의 `v6/` — `…/figures/<run>/v6/…`, `cache/v8_norm/`, `cache/resized_sz1036_v4/`). 각 실험의 `figures/` 안의 결과 기록 (md · json) 에 적힌 옛 경로도 고치지 않았다.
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
- imports 는 상대 경로다. 분할 모델의 실험 폴더 (버전 · `dscnn`) 의 하위 폴더에서 `common` 은 점 다섯 (`from .....common.models.model import DefSegModel`), 같은 묶음의 다른 버전은 점 셋 (`from ...v6_diva import config_v6`).
  생성 모델은 묶음이 한 겹 더 있어 (2026-12-13) 하위 폴더에서 점 여섯 (`from ......common.models.model import …`), 패키지 바로 아래의 설정 파일에서 점 다섯이다.
  `gen_label/all_8_defects` 는 `common` 말고도 같은 묶음의 규칙 폴더를 임포트한다 (`sampling/draw.py` 의 `from ...rules import apply` — 2026-12-13. `gen_label/rules/` 는 모델이 아니고 어느 모델의 코드도 임포트하지 않는다). `gen_label/rules/` 를 고치면 규칙을 켠 그리기 (`--rules`) 의 결과가 바뀐다 — 규칙을 끈 그리기와 학습은 바뀌지 않는다.
  `experiments/generators/gen_dataset/` (모델이 아니다 — 2026-12-14) 는 `common` 을 직접 부르지 않고 옆의 묶음 둘을 임포트한다 (점 둘 — `from ..gen_label.dscnn_pretrain_gt_finetune import …` · `from ..gen_label.rules import …` · `from ..gen_photo.ornl_hbnu_gt import …`). 어느 모델도 `gen_dataset` 을 임포트하지 않는다.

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
(2026-11-17, `python -m DefSeg_AM.experiments.generators.gen_photo.only_ornl_gt.data.build_canvas_cache`, 다섯 빌드 · 5층마다 1층 · 3,167 레이어 · 9.5 GB · CPU 21분).
사진은 **원본 밝기** (v1 캐시와 다르다), 마스크는 CAD (`slices/part_ids`) 이고 DSCNN 예측은 읽지 않는다. GenAug 가 읽고, RuleSynth (`docs/PLAN_RULESYNTH.md` §2.3) 가 같은 캐시를 쓰기로 되어 있다.

`cache/v8_norm/<이름>/` 는 v8 의 **보정 세트**다 (v8 의 `norm` phase 가 만들고 v8 의 학습 · 채점이 읽는다). 변환한 사람 GT 데이터셋과 같은 구성인데 사진만 보정한 것이고, `annotations` 는 원본 (`Data/ORNL/DSCNN_Dataset_pbf-2026.11/annotations`) 으로 가는 상대 링크다 (`../../../Data/ORNL/…` — 2026-12-10 에 데이터 폴더가 repo 안으로 들어오고 `Data/ORNL` 로 이름이 바뀌면서 링크를 다시 걸었다. 세트의 `norm.json` 에 적힌 링크 · 원본의 경로는 만들 때의 것이다) — repo 안에서 풀리므로 호스트와 컨테이너에서 같다. `norm.json` 에 소스마다의 대표 밝기 · 더한 값 · 조명 지도의 계수 · 안전 장치의 결과가 있다. 원본을 다시 변환하면 (`conversion.json` 의 `created_at` 이 바뀌면) 학습 · 채점이 FATAL 로 멈추므로 세트도 다시 만든다. `b115` · `bl115` · `raw` 가 있다 (2026-11-25, 각 437 MB).

`cache/genaug/sets/<이름>/` 는 **합성 세트**다 (gen_photo/only_ornl_gt 의 `synth` phase 가 만들고 v7 이 읽는다. `gen_photo/ornl_hbnu_gt` 의 세트는 `cache/gen_photo_hbnu/sets/` 에 따로 놓인다 — 지금은 없고, v7 · v9 가 이름으로 찾는 곳은 이쪽 `cache/genaug/sets/` 뿐이다). 구성은 변환한 사람 GT 데이터셋과 같고 (`visible/{0,1}/{id}.png`, `annotations/{id}.npy`, `index.csv`, `classes.json`)

`cache/gen_label_dscnn_pretrain_gt_finetune/pool/` 는 두 단계 학습판 (`gen_label/dscnn_pretrain_gt_finetune`, §4) 의 **풀 둘** 이다 (2026-12-13, 그 폴더의 `pool` phase 가 만들고 학습 · 시트 · 점검이 읽는다): `gt_pool_v1_s512.{npz,json}` = 사람 GT 319 장의 라벨 맵 (CPU 14초), `dscnn_pool_v1_s512.npy` (+ `_layers.npz` · `.json`) = **ORNL 다섯 빌드의 DSCNN 예측 전 층 17,555 장** 을 512² 로 줄인 것 (CPU 6분, 4.6 GB — 칸마다 한 바이트. 부품 자리는 CAD). 설정이나 데이터셋 · HDF5 (크기 · 고친 시각) 가 바뀌면 읽는 쪽이 FATAL 로 멈춘다 (`--overwrite` 로 다시 만든다). **DSCNN 예측을 모든 층 읽는 것은 이 풀을 만드는 `experiments/generators/gen_label/dscnn_pretrain_gt_finetune/data/dscnn_pool.py` 다** — 결함 맵 생성 모델의 학습 자료이고 분할 모델의 학습이 아니다 (학습의 기본은 B2 – B5 — B1 은 풀에만 있다).
`meta/` · `set_config.json` · `manifest.json` 이 더 있다. **레이어를 통째로 그린 세트는 지금 하나도 없다** (아래의 그려 넣기 세트 `ins_v1` 만 있다) — 첫 세트 `w600_v1` (2026-11-19, 600 장 — B3 · B4 · B5 200 장씩) 과 스모크용 `smoke24_v0` 을
2026-11-27 에 지웠다 (사용자 요청 — v9 의 조건으로 다시 만들기로 했다). 그래서 §3 의 v7 주 실험 명령 (`DEFSEG_V7_SYNTH_SET=w600_v1`) 과 gen_photo/only_ornl_gt 의 `check` 는 지금 돌지 않는다.
`w600_v1` 을 만든 설정은 `experiments/generators/gen_photo/only_ornl_gt/figures/sets/w600_v1/deleted_set_{config,manifest}.json` 에 남겼다 (같은 명령이면 같은 세트가 나온다 — GPU 2대 70분). 생성 모델의 가중치와 v7 의 W 실행 결과는 그대로 있다.
같은 폴더에 **그려 넣기 세트** (`ins_v1` — gen_photo/only_ornl_gt 의 `insert` phase, `experiments/generators/gen_photo/only_ornl_gt/synth/{insert, write_insert_set}.py`) 가 놓인다 (2026-11-28 에 만들었다 — 2,523 장, 4.8 GB. `manifest.json` 의 `created` 는 9시간 이르게 적혀 있다 — 컨테이너의 시계가 UTC 인데 +09:00 을 붙였다. 코드는 고쳤고 이 세트의 값은 그대로 두었다). 레이어를 통째로 그린 세트와 다르다: 사진은 진짜 ORNL 사진이고 결함을 놓은 자리와 둘레 6 px 만 다시 그린다 (`touched/{id}.npz` 가 다시 그린 화소, 그 밖은 원본과 값이 같다). `annotations` 에는 **넣은 것만** 적혀 있다 (나머지 −1) — v7 의 `--synth-set` 으로 읽는 세트가 아니다. v9 가 `cache/v9_s1/<세트>__dscnn/` 로 옮겨 쓴다 (사진은 세트로 가는 상대 링크, 라벨은 넣은 것 + 나머지 화소의 DSCNN 라벨. `s1_labels.json` 에 대응표와 점검). **분할 모델의 학습 라벨로 DSCNN 예측 (v1 캐시의 `label.npy`) 을 읽는 것은 이 폴더를 만드는 `experiments/segmentation/v9_staged/data/dscnn_rest.py` 하나뿐이다.** (결함 맵 생성 모델 `gen_label/only_se_rs` 는 2026-12-02 부터 DSCNN 예측 가운데 SE 가 나온 44 층의 라벨 맵을 HDF5 에서 읽어 학습한다 — `experiments/generators/gen_label/only_se_rs/data/dscnn_se.py`, §4. 분할 모델의 학습이 아니다. 그 8 클래스판 `gen_label/all_8_defects` 도 같은 44 층을 읽는다 — `experiments/generators/gen_label/all_8_defects/data/dscnn_se.py`, 2026-12-03.)

## 6. 산출물 규약

`cache/ checkpoints/ logs/ venv/` 는 전 버전이 공유하되 (`cache` · `checkpoints` · `venv` 는 gitignore)
**run-name 으로 구분**: `<backbone>_dpt_dual_sz<img>_<n>cls_v<N>`
(예: `vitb14_reg_dpt_dual_sz1036_11cls_v4`). ckpt 는
`checkpoints/<run-name>/{stage1_best, stage2_best}.pt`.
**figure (그림 · 결과 표 · 점검 기록) 는 루트가 아니라 그 run 을 만든 실험의 폴더 안에 쌓인다** — `experiments/<묶음>/<실험>/figures/<run-name>/...`
(2026-12-11 부터. 그 전에는 루트의 `figures/<run-name>/` 였다 — 옛 자리와의 대응은 §4 의 "그림 폴더". 예: `experiments/segmentation/v4_11cls/figures/vitb14_reg_dpt_dual_sz1036_11cls_v4/`).
어느 실험인가는 run 이름의 `_v<N>` (또는 앞의 `dscnn_`) 이 정한다 (`common/config.py` 의 `run_figure_dir`). 실험의 비교 · 점검은 `<실험>/figures/{compare, check, checks, …}/`,
여러 버전을 함께 놓은 비교는 `experiments/segmentation/figures/` 에 있다. `figures/` 아래에서 커밋하는 것은 md · json · csv · py 뿐이다 (PNG · npy · npz 는 로컬에 둔다 — 2026-11-27 사용자 결정).
v5 는 단계가 없어 `checkpoints/<run-name>/full/{last, last_raw}.pt` (전수 학습) 와 `checkpoints/<run-name>/cv/<fold>/{best, last}.pt` (검증 fold) 다.
기존 v5 (`…_11cls_v5`) 의 전수 학습 가중치는 2026-11-23 에 지웠다 (사용자 요청 — fold 의 것은 남아 있다). 그래서 v5 의 `infer` · `confusion` 과, v6 의 `ornl_compare` 를 `--from-preds` 없이 다시 돌릴 때의 v5 열은 지금 나오지 않는다.
v6 도 같은 배치다 (run-name `vitb14_reg_dpt_dual_sz1036_10cls_v6`, figure 는 `experiments/segmentation/v6_diva/figures/<run-name>/v6/…`). fold 폴더 안의 `eval_{native,resized}_last` 가 v6 모델의 채점,
`ref_copy_resized` · `ref_v5_*` · `ref_v4_*` 가 기준선이고, `experiments/segmentation/v6_diva/figures/<run-name>/dataset_checks/` 에 데이터셋 미리보기와 검토 시트가 있다.
v8 의 run-name 은 `…_10cls_v8-<꼬리표>-s<seed>` 이고 배치는 v7 과 같다 (`experiments/segmentation/v8_norm/figures/<run>/v6/cv/<fold>/…`. `norm_set.json` 이 더 있다 — 어느 보정 세트로 학습했는가). **v8 의 ckpt 에는 같은 보정을 건 사진을 넣어야 한다** — v8 의 채점 껍데기는 이것을 확인하지만, 사진을 직접 읽는 v6 · v7 의 `infer` · `ornl_compare` · `gt_compare` 는 보정을 걸지 않는다. 보정 세트의 점검은 `experiments/segmentation/v8_norm/figures/norm_sets/<세트>/`, 0단계는 `experiments/segmentation/v8_norm/figures/check/sz1036_s42/`, 비교 표는 `experiments/segmentation/v8_norm/figures/compare/sz1036/` 에 있다.
DSCNN 재구현의 run-name 은 `dscnn_native_10cls_gt[-<꼬리표>]-s<seed>` 이고 배치는 `checkpoints/<run-name>/cv/<fold>/{last, best, last_raw}.pt`,
`experiments/segmentation/dscnn/figures/<run-name>/cv/<fold>/{run.json, curve.csv, eval_{native,resized}_last/, gt_val22_last/}` 다 (run 폴더 안쪽에 `v6/` 가 끼지 않는다. `metrics.json` 의 형식은 v6 와 같다).
`experiments/segmentation/v6_diva/figures/<run-name>/v6/full/ornl_random100_last/` 는 전수 학습 모델의 ORNL 비교다 (`overview.png` 한 장, `pages/` 20쪽, `summary.{png,md,json}`, 원본 해상도 예측 `preds/`).

## 7. 문서 맵 — 작업 전 참조

- `experiments/README.md` · 각 실험 폴더의 `SUMMARY.md` (15 개 — v1 – v9 · `dscnn` · 생성 모델 다섯. 열다섯째는 그날 저녁에 만든 실험 `gen_label/dscnn_pretrain_gt_finetune` 의 것) — 실험마다의 한 쪽 요약 (2026-12-13, 사용자 요청): 무엇을 바꾼 실험인가 · 학습 데이터 (사람 GT · DSCNN 예측 · 생성 데이터를 썼는가) · 만든 모델 · 결과 · run 이름 읽는 법.
  `experiments/README.md` 가 목차 (실험별 한 줄 · 같은 레이어에서 견준 값 · 용어) 다. **그날까지의 상태를 옮겨 적은 것이라 정본이 아니다** — 수치 · 설정은 아래의 계획서 · 결과 문서 · `docker/README.md` 가 정본이고, 실험이 더 돌면 요약도 고친다 (파일 이름 `SUMMARY.md` 와 목차를 둔 것은 Claude 가 정했다 — 사용자의 확인 전)
- 각 그림 폴더의 `README.md` (16 개 — `experiments/**/figures/README.md`, 2026-12-13) — 결론 한두 줄과 하위 폴더끼리 견주는 표. 그 하위 폴더마다의 `README.md` (49 개 — `experiments/**/figures/<하위 폴더>/README.md`) — 무엇을 학습한 실행인가 · 채점 표 · 들어 있는 파일 (§4 의 "그림 폴더". 수치는 그날 옮겨 적은 것 — 정본이 아니다)
- `docs/MODEL_ARCHITECTURE.md` — 텐서 크기 추적·FFB/RCU 내부·forward 코드 대응
- 각 `experiments/segmentation/vN_<단어>/PLAN_vN.md` — 실험 설계·hyperparameter 확정값·미해결 항목 (가장 상세한 스펙)
- `experiments/segmentation/v3_10cls/RESULTS_v1_vs_v2_vs_v3.md`, `experiments/segmentation/v2_8cls/RESULTS_v1_vs_v2.md` — 버전 간 정량 비교
- `experiments/segmentation/v6_diva/RESULTS_v6.md` — v6 의 결과 (P0 inlayer 채점, 전수 학습, ORNL 5 빌드 무작위 100 레이어에서 DSCNN · v4 · v5 와 견준 것)
- `experiments/segmentation/v9_staged/PLAN_v9.md` — 생성 데이터 → 기존 GT → HBNU GT 의 세 단계 학습 (2026-11-27. 전부 학습은 구현했고, 교차검증 · 기준선은 계획만). 클래스별 데이터의 양 (기존 GT · HBNU · DSCNN 라벨), 생성 세트를 만드는 법과 관문,
  DSCNN 12-class 를 새 번호로 옮기는 표, HBNU 의 변환, 두 사람 GT 의 교차검증 fold (§4.2 · §4.3), 실행 구성 (J · S · GS) 과 fold 별 비용 · 최종 모델 (§6), 판정 (§7), 정해야 할 것 (§9)
- `experiments/generators/gen_label/only_se_rs/PLAN_LABELMAP.md` — 부품 배치 → 결함 맵을 만드는 생성 모델 (2026-12-02 에 코드 · 풀런까지. §7 에 풀런의 결과 — 기본 설정이 결함을 진짜의 1/5 만 그린다). 사용자가 정한 것, 학습 자료와 부품 자리를 라벨에서 뽑는 규칙 · 줄이는 문턱의 측정, 모델 · 손실, 학습, 맵 만들기, 관문 M1 – M5, 구현 상태와 시험의 결과, Claude 가 정한 값 (§9), 부록에 CAD ↔ 라벨 맵 정합 점검과 DSCNN 라벨의 클래스 집계
- `experiments/generators/gen_label/only_se_rs/docker/README.md` — 결함 맵 모델의 실행법 (phase `scan | pool | train | sample`, 학습에 더한 DSCNN 예측의 SE 층 44 개, 산출물, 표본 시트와 암기 수치를 읽는 법)
- `experiments/generators/gen_label/all_8_defects/PLAN_LABELMAP_C8.md` · `experiments/generators/gen_label/all_8_defects/docker/README.md` — 결함 맵 모델의 8 클래스판 (2026-12-03. 풀런의 점검은 `experiments/generators/gen_label/all_8_defects/figures/map_c8_s512/code/held_check_2026-12-04/summary.md`). 계획서는 `gen_label/only_se_rs` 와 달라진 것만 적는다: 클래스별 자료의 양, 부품을 가로지르는 결함의 규칙, DSCNN 층에서 받는 결함 (Spatter 를 뺀 까닭), Claude 가 정한 값 (§6). README 는 실행법 · `--dscnn-classes` · 표본 시트를 읽는 법
- `experiments/generators/gen_label/dscnn_pretrain_gt_finetune/PLAN_PRETRAIN_FINETUNE.md` · `…/docker/README.md` — 결함 맵 모델을 두 단계로 학습하는 실험 (2026-12-13. 두 단계 학습의 결과는 계획서 §8.1 과 `figures/finetune_gt_s512/README.md` — 견줄 실행은 아직): DSCNN 예측의 풀 (빌드마다의 층 · 결함), 학습 전에 잰 Spatter 의 모양 (사람 GT · DSCNN 예측 · 지금 모델 — §4), 단계별 설정 · 이어받는 것, 판정 P1 – P4 (§6), 예상과 위험, Claude 가 정한 값 (§9). README 는 실행법 · 인자 · 시트와 점검을 읽는 법 · 확인한 것
- `experiments/generators/gen_label/rules/RULES.md` — 결함 생성 규칙 (2026-12-13): 결함마다의 자리 · 형태 · 헷갈리는 쌍 (분류 체계에서) 과 SE · OM 의 같은 쪽 (사람 GT 측정에서), IS · PS 는 넓은 영역 한두 군데 · IS 는 판의 40% 이상 · PS 는 20% 이상 · 판 가장자리에서 굽은 경계로 들어온다 · 그 범위 안의 부품은 도포 직후 사진에 드러나고 라벨은 SE 다 (사용자가 준 규칙 넷 — 규모 · 들어오는 가장자리 · 드러난 부품을 사람 GT 와 견준 표도), 모델이 규칙을 참고하는 법 (그릴 때 · 그린 뒤), 규칙을 켠 효과와 규칙이 고치지 못하는 것 (§5), Claude 가 정한 값 (§6)
- `experiments/generators/gen_dataset/README.md` · `Data/Generated/<데이터셋>/README.md` — 학습용 생성 데이터셋 (2026-12-14): 만드는 세 단계와 실행법, 데이터셋의 구성 · 클래스별 양 · 단면을 고른 것, 사용자가 준 조건과 Claude 가 정한 값, 쓰기 전에 알아 둘 것 (사람 GT 의 검증 fold 로 잴 수 없다 · 겹치는 단면 209 장 · 사진에서 보이지 않는 IS · RS · 스위치와 어긋난 레이어 · 2026-12-15 에 고친 오류 — 드러난 부품 125 장)
- `experiments/generators/gen_photo/only_ornl_gt/PLAN_GENAUG.md` · `experiments/generators/gen_photo/only_ornl_gt/docker/README.md` — 결함 맵 → 사진을 그리는 생성 모델 (옛 `genaug/`) 의 계획과, 기존 GT 만 학습한 판 (`fill_w256`) 의 실행법 (학습 · 표본 · 세트 만들기)
- `experiments/generators/gen_photo/ornl_hbnu_gt/docker/README.md` — 그 모델의 HBNU 판 (`fill_w256_cond_gtall`, 2026-12-11 에 폴더를 갈랐다): `gen_photo/only_ornl_gt` 와 달라진 것의 표, 실행법 (`--holdout` 의 종류 — `gt_all` · `hbnu_f0` 등), 가장자리까지 그리는 모델의 설명과 풀런의 결과, 그대로 가져온 phase 의 상태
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
- 결과 수치 출처(`experiments/**/figures/**/metrics.json`, `per_class_metrics.csv`, 다운스트림 `Sources/pipeline_outputs/...`)와
  저널 규정 체크리스트·원고 문체 규약·알려진 불일치 백로그는 에이전트 정의서 안에 정리되어 있다.
