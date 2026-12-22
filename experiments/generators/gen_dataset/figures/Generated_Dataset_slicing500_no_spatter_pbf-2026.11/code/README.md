# code — 이 그림 폴더의 스크립트

그림이 아니라 그림을 그린 스크립트다 (그림 · 수치는 윗 폴더에 있다).

| 파일 | 무엇 |
|---|---|
| `random10_sheet.py` | 만든 레이어 가운데 무작위 10 장을 네 칸 — [슬라이싱 맵 · 레이블 맵 · visible/0 · visible/1] — 으로 그린다 (2026-12-15, 사용자 요청). 윗 폴더의 `random10_4col.png` · `random10_4col.json` 을 쓴다 |

| `exposed_part_check_2026-12-15/` | **점검 폴더** (스크립트와 결과가 함께 있다 — 그 안의 `README.md`): IS · PS 영역 안의 부품이 도포 직후 사진에서 드러나는가 (2026-12-15, 사용자의 지적). 진짜 사람 GT 와 견준 수치 · 규칙이 놓은 영역의 범위 · 고치는 길 둘의 시험 · **고친 뒤의 확인** (`after_fix.py` — 같은 날 125 장을 고쳤다). 맵 · 사진을 그린다 (GPU 한 대 — 학습이 아니다). 윗 폴더의 그림 둘의 고치기 전 판 (`random10_4col_before_fix.png` · `samples_before_fix.png`) 도 여기 있다 |

아래는 `random10_sheet.py` 의 설명이다.

- 데이터 (`Data/Generated/Generated_Dataset_slicing500_no_spatter_pbf-2026.11/`) 와 슬라이싱 단면 (`Data/HBNU/Slicing_Img/`) 을 읽기만 한다 — 다시 그리지 않고 GPU 를 쓰지 않는다 (10 장에 몇 초).
- 슬라이싱 맵은 `make_slicing_dataset.place_slice` 로 다시 놓은 것이다 (데이터셋을 만들 때와 같은 함수 — 그 모듈을 임포트한다).
- 사진은 표시만 밝게 한다 (줄마다의 배율을 줄 머리에 적는다). 레이블 맵은 줄일 때 결함에 가중을 줘서 가는 RS 줄이 빠지지 않게 했다 (표시만).
- 실행 (repo 의 부모 폴더에서): `PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B "DefSeg_AM/experiments/generators/gen_dataset/figures/Generated_Dataset_slicing500_no_spatter_pbf-2026.11/code/random10_sheet.py" [--seed N] [--n K] [--out 경로]`
- seed (20261215) · 칸의 크기 · 표시 방법은 Claude 가 정했다.
- 2026-12-15 오후에 데이터셋을 고친 뒤 같은 명령으로 다시 그렸다 (같은 seed — 같은 열 장).
