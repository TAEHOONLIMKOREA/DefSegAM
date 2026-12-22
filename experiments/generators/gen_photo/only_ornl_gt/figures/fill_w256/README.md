# fill_w256 — 사진 생성 모델의 풀런 (기존 GT 만 학습, 100,000 step) 과 그 모델의 점검

**결함 맵 → 사진 두 장** (용융 직후 · 도포 직후) 을 256² 창으로 그리는 확산 모델이다 (2026-11-18).

- 학습 데이터: **기존 (ORNL) 사람 GT 87 레이어의 사진과 라벨** (검증에 쓰는 38 레이어 — `inlayer` 22 + L21 20 — 는 읽지 않는다) + **주석 없는 ORNL 사진** (배경). DSCNN 예측 · HBNU 는 쓰지 않는다
- 레이어를 그릴 때는 진짜 사진의 가장자리 5% 를 받아 안쪽을 창 단위로 이어 그린다
- 가중치: `checkpoints/genaug/fill_w256/`

## 점검에서 나온 것 (`code/check_2026-11-18/`)

| 본 것 | 결과 | 파일 |
|---|---|---|
| 분말의 결 (그린 것 ÷ 진짜, DDIM 50 단계) — 용융 직후 사진 | B3 0.99 · B4 0.94 · B5 0.81 | `grain.json` · `check_grain.py` |
| 　　　　　　　　　　　　　　　　　 — 도포 직후 사진 | B3 0.65 · B4 0.65 · B5 0.65 — 진짜보다 매끈하다 | 같다 |
| 결함을 넣은 자리 둘레의 매끈한 띠 | 넣은 자리 둘레가 매끈하게 그려지는 것을 잰 것 — 수치는 `halo.json` | `check_halo.py` |
| 학습이 진행되며 결이 진짜에 가까워졌는가 | 표본 시트의 step 별 추이 | `check_trend.py` |
| 표본의 통계와 확대 | 시트 `whole_window_sheet.png` · `insert_sheet.png` · `zoom_sheet_rows.png` | `check.json` · `check_fill.py` |

## 들어 있는 것

| 폴더 · 파일 | 무엇 |
|---|---|
| `run.json` · `curve.csv` | 학습 설정 · 손실 곡선 |
| `samples/step_NNNNNN.png` | 5,000 step 마다 그린 표본 시트 (20 장) — 학습이 진행되며 그림이 어떻게 바뀌는지 |
| `code/check_2026-11-18/` | 위의 점검. `labelmap_only/` = 라벨 맵만으로 레이어를 그려 진짜와 견준 것, `v7_probe/` = 그린 레이어를 v6 모델이 어떻게 읽는지 본 것 (v7 계획의 근거) |
| `labelmap_samples_2026-11-18/` | 라벨 맵만 넣어 레이어 전체를 그린 표본 다섯 (ORNL B3 · B4 · B5 의 배치 · 손으로 만든 배치 · B3 의 seed 를 바꾼 것). 표본마다 폴더 (`label.npy` · 사진 둘 · `info.json`) 와 `_sheet.png` · `_zoom.png` |
| `labelmap_samples_novel_2026-11-18/` | 데이터에 없는 모양 (다각형 · 글자 · 곡선) 의 라벨 맵으로 그린 표본 셋 |

## 알아 둘 것

- **이 폴더의 `train` 은 같은 이름의 실행을 묻지 않고 덮어쓴다** — 다시 학습할 때는 `--run-name` 을 달리 준다 ([../../docker/README.md](../../docker/README.md)).
- 이 모델로 만든 세트: `w600_v1` (점검은 [../sets/README.md](../sets/README.md)) 와 v9 의 그려 넣기 세트 `ins_v1` (점검은 `experiments/segmentation/v9_staged/figures/checks/`).
- HBNU 의 사진은 이 모델로 그릴 수 없다 (배운 적이 없다) — 그것은 `gen_photo/ornl_hbnu_gt` 의 모델이 한다.
- 점검 폴더 `check_2026-11-18/` 는 `code/` 안에 있다 (2026-12-13 에 옮겼다 — 그림이 아니라 그때 한 번 돌린 스크립트와 그 결과라서). 표본을 그린 폴더 둘 (`labelmap_samples_…/`) 은 제자리에 있고 스크립트만 그 안의 `code/` 에 있다. 어느 쪽이든 그때 한 번 돌린 기록이다 (저장소의 코드가 아니다) — 적힌 경로 · 모듈 이름은 폴더를 옮기기 전의 것이라 다시 돌리려면 고쳐야 한다.
- 계획은 [../../PLAN_GENAUG.md](../../PLAN_GENAUG.md), 요약은 [../../SUMMARY.md](../../SUMMARY.md). 위로: [../README.md](../README.md)
