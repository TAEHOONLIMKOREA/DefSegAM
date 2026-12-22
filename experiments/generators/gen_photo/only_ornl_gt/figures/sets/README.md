# sets — 사진 생성 모델로 만든 생성 세트의 점검

생성 세트 = 생성 모델이 라벨 맵으로 그린 레이어의 묶음 (사진 두 장 + 라벨) — 분할 모델의 학습에 섞으려고 만든다. 이 폴더에는 세트마다 **점검 기록** 이 있다 (세트 자체는 `cache/genaug/sets/` 에 놓인다).

| 폴더 | 세트 | 지금 |
|---|---|---|
| `w600_v1/` | 레이어를 통째로 그린 600 장 (ORNL B3 · B4 · B5 의 CAD 배치 위에 RS · RH · SE · DB 를 규칙대로 얹어 그렸다 — 빌드마다 200 장). v7 의 꼬리표 W 가 학습에 섞었다 | **세트는 2026-11-27 에 지웠다** — 점검 기록만 남아 있다 |

## `w600_v1` 의 점검 결과 (2026-11-19, 관문 K2 – K4)

| 관문 | 잰 것 | 결과 |
|---|---|---|
| K2 | 분할 모델 (v6 의 `inlayer`) 이 넣은 결함을 그 클래스로 읽는 비율 | RS 0.67 · RH 0.87 · SE 0.89 · DB 0.91 — 통과 |
| K3 | 정상으로 그린 자리를 결함이라 부르는 비율 | 2.4% (같은 레이어의 진짜 사진에서는 5.3%) — 통과 |
| K4 | 창을 이은 자리의 밝기 계단 (진짜 사진의 같은 자리 대비) | 가장 나쁜 곳 1.83 배 (기준 2 배 이하) — 통과 |

## `w600_v1/` 안

| 파일 · 폴더 | 무엇 |
|---|---|
| `overview_B{3,4,5}.png` | 빌드별 미리보기 |
| `zoom_{RS,RH,SE,DB,normal}.png` | 클래스별 확대 |
| `samples_by_class/` | 클래스마다 한 장씩 고른 표본 (`sample_<클래스>_<id>.png` · `overview.png` · 스크립트 `code/make_samples.py`) |
| `recognition_p0_inlayer.json` · `recognition_lo_n_s42.json` | K2 · K3 — 두 기준선 모델 (`inlayer` · `loso_L21`) 로 잰 것 |
| `seam.json` | K4 — 창을 이은 자리 |
| `probe.json` | 백본의 특징으로 진짜와 그린 것이 갈리는가 (선형 분류기로 완전히 갈린다 — AUC 1.0) |
| `deleted_set_config.json` · `deleted_set_manifest.json` | 지운 세트를 만든 설정 — 같은 명령이면 같은 세트가 나온다 (GPU 2대 70분) |

## 알아 둘 것

- 관문은 통과했지만 **학습에 섞은 결과는 "차이 없음" 이었다** (v7 의 W — `experiments/segmentation/v7_aug/figures/`). 관문은 "그 결함처럼 보이는가" 를 볼 뿐 학습에 도움이 되는가를 보지 않는다.
- 세트를 지워서 v7 의 주 실험 명령과 이 폴더의 `check` phase 는 지금 돌지 않는다.
- v9 가 쓰는 그려 넣기 세트 `ins_v1` 의 점검은 여기가 아니라 `experiments/segmentation/v9_staged/figures/checks/` 에 있다. 위로: [../README.md](../README.md)
