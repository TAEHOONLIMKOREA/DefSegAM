# 결함 맵 생성 모델 — 8 클래스판 (PLAN_LABELMAP_C8) — 부품 배치 → 결함 여덟 종류의 맵

> **상태 (2026-12-04): 풀런 `map_c8_s512` 이 끝났고 (2026-12-03 밤, 사용자가 띄웠다 — 30,000 step · 101분) 뺀 65 레이어로 점검했다.**
> 기본 설정 (EMA 사본 · guidance 2) 에서 RS 는 진짜만큼 나오고 나머지는 절반 안팎, guidance 4 가 가장 고르게 맞는다. IS · OM 은 어느 값에서도 적고, 결함이 놓이는 자리의 규칙은 진짜와 다르다.
> 수치 · 읽은 것: `experiments/generators/gen_label/all_8_defects/figures/map_c8_s512/code/held_check_2026-12-04/summary.md`. 맵 세트를 저장하는 단계는 아직 없다.
> 사용자의 요청에서 나왔다 — "gen_labelmap_c8 폴더를 하나 더 만들어서 8 개 클래스맵을 전부 생성하는 버전도 만들어줘. 사람 GT + ORNL 의 DSCNN 결과 일부 학습할꺼야."
>
> `experiments/generators/gen_label/only_se_rs/` (결함을 RS · SE 둘만 그린다) 를 복사해 결함 여덟 종류 전부로 넓힌 것이다. **모델 · 확산 과정 · 학습 설정 · 뺀 검증 몫 · DSCNN 층의 목록은 그쪽과 같다** —
> 그 근거는 `experiments/generators/gen_label/only_se_rs/PLAN_LABELMAP.md` 에 있고, 이 문서는 달라진 것만 적는다. `experiments/generators/gen_label/only_se_rs/` 는 그대로 있다 (고치지 않았다).

용어 (`experiments/generators/gen_label/only_se_rs/PLAN_LABELMAP.md` 와 같다):
- **결함 맵 (라벨 맵)** — 화소마다 클래스 번호를 적은 그림 (`pbf-2026.11`). **부품 배치** — 그 층에서 부품이 놓인 자리.
- **스위치** — "이 맵에 그 결함을 넣을까" 를 모델에 알려 주는 켬 / 끔 값. 결함마다 하나 — 여기서는 여덟 개다.
- **step** — 가중치를 한 번 고치는 것. **EMA** — 학습 중 가중치의 이동 평균 (맵을 그릴 때 쓰는 사본). **guidance** — 맵을 만들 때 스위치를 얼마나 세게 따르게 할지의 배율.
- **암기** — 모델이 새 맵을 만드는 대신 학습에서 본 맵을 그대로 내놓는 것.

---

## 0. 한눈에

| | `gen_label/only_se_rs` | **`gen_label/all_8_defects` (이 폴더)** |
|---|---|---|
| 그리는 결함 | RS · SE | **IS · PS · RS · RH · SE · SP · OM · DB** (여덟 전부) |
| 만든 맵의 클래스 | 넷 (Powder · Printed + 둘) | **열** (Powder · Printed + 여덟) — Powder · Printed 는 부품 배치에서 그대로 온다 |
| 모델의 출력 · 스위치 | 3 채널 · 스위치 2 | **9 채널 · 스위치 8** (U-Net 은 같다 — 2,090 만 파라미터) |
| 학습 자료 | 사람 GT 254 + DSCNN 예측의 SE 층 44 = 298 장 | **같은 298 장** (같은 풀의 구성 · 같은 검증 몫 65 장) |
| 다른 결함의 처리 | "결함 없음" 으로 읽는다 | 없다 — 여덟 종류를 다 정답으로 쓴다 |
| DSCNN 층에서 받는 결함 | RS · SE | **RS · RH · SE · OM · DB** (Spatter 는 뺀다 — §2.4. `--dscnn-classes` 로 바꾼다) |
| 부품을 가로지르는 결함의 규칙 | RS (위 · 아래) | RS (위 · 아래) + **RH (왼쪽 · 오른쪽)** + 덩어리 넷 (네 방향 모두) — §2.2 |
| 산출물 | `cache · checkpoints · logs/gen_labelmap/`, 그림은 `experiments/generators/gen_label/only_se_rs/figures/` | `cache · checkpoints · logs/gen_labelmap_c8/`, 그림은 `experiments/generators/gen_label/all_8_defects/figures/`, run 이름 `map_c8_s512` |
| compose | `defseg-labelmap`, `GEN_LABELMAP_PHASE` | **`defseg-labelmap-c8`, `GEN_LABELMAP_C8_PHASE`** |

### 사용자가 정한 것 (2026-12-03)

| | 결정 |
|---|---|
| 폴더 | `gen_labelmap_c8` 을 하나 더 만든다 (요청에는 `gen_labelamp_c8` 로 적혀 있었다 — 오타로 읽었다). 2026-12-13 에 `gen_label/all_8_defects` 로 옮기며 이름을 바꿨다 |
| 그리는 결함 | 8 개 클래스의 맵을 전부 |
| 학습 자료 | 사람 GT + ORNL 의 DSCNN 결과 일부 |

`gen_label/only_se_rs` 때 정하신 것 (라벨에서 부품 배치를 뽑는다 · 검증용을 조금 빼 둔다 · 장비 조건은 주지 않는다 · 섞어서 학습한다 · 512²) 은 그대로 따랐다.

---

## 1. 무엇이 같고 무엇이 다른가

같은 것 (코드를 복사했다 — `gen_label/only_se_rs` 를 임포트하지 않는다. 의존은 `common` 뿐 — 2026-12-13 부터는 그리기 코드가 규칙 폴더 `gen_label/rules/` 도 임포트한다, §4):
- 확산 과정 (1,000 단계 cosine · v-prediction · min-SNR, DDIM 50 단계 · guidance 2.0), U-Net 의 구성, 손실 (가중 없는 제곱 오차), 증강, 학습 설정 (30,000 step · GPU 당 batch 8 · AdamW 1e-4 · EMA 0.9999).
- 뺀 검증 몫 (`splits/holdout_f0_v1.json` — v9 의 fold 0 의 65 장), DSCNN 층의 목록 (`splits/dscnn_se_v1.json` — 44 층. 두 파일 모두 `experiments/generators/gen_label/only_se_rs/splits/` 의 것을 복사했다).
- 줄일 때의 문턱 0.35, 구멍을 메우는 규칙 (분말 5% 미만), 스위치의 문턱 (4 칸), 다듬기 (30 px 미만의 조각을 지운다).

다른 것:
- 결함 채널이 여덟이다. 한 칸에 여러 결함이 문턱을 넘으면 가장 넓게 덮은 것으로 친다.
- 부품을 가로지르는 결함의 규칙을 결함의 모양마다 따로 두었다 (§2.2).
- DSCNN 층의 라벨을 12-class → `pbf-2026.11` 로 옮겨 쓴다 (§2.4).
- 맵을 다듬을 때 SE 뿐 아니라 OM 도 부품 (과 그 둘레 3 px) 밖으로 나간 화소를 되돌린다.
- 표본 시트: 뺀 사람 GT 의 줄을 4 → 6 으로 늘리고, 여덟 종류가 고루 보이게 레이어를 고른다. 범례가 붙는다. 종류마다 "켠 맵 → 그 가운데 나온 맵" 을 로그에 적는다.

---

## 2. 학습 자료

### 2.1 클래스별 양 (사람 GT 319 장 — 라벨이 절반도 안 되는 5 장을 뺀 것. 화소는 1036² 로 환산)

| 결함 | 있는 레이어 (기존 GT / HBNU) | 화소의 비율 (전 레이어 평균) | 있는 레이어의 화소 (중앙값) | 객체 (30 px 이상) | 객체의 크기 (하위 10% / 중앙값 / 상위 10%) | 30 px 미만 조각의 넓이 |
|---|---:|---:|---:|---:|---:|---:|
| IS | 50 (9 / 41) | 1.27% | 31,283 | 186 | 39 / 246 / 50,396 | 0.1% |
| PS | 64 (33 / 31) | 4.64% | 140,253 | 157 | 136 / 12,621 / 312,536 | 0.0% |
| RS | 183 (33 / 150) | 1.04% | 13,826 | 1,480 | 73 / 1,105 / 6,025 | 0.2% |
| RH | 28 (24 / 4) | 0.45% | 11,115 | 5,101 | 39 / 122 / 555 | 3.5% |
| SE | 187 (70 / 117) | 0.26% | 1,744 | 1,804 | 37 / 105 / 739 | 9.4% |
| SP | 175 (65 / 110) | 1.10% | 2,301 | 5,625 | 35 / 78 / 443 | 5.1% |
| OM | 89 (16 / 73) | 0.15% | 1,883 | 707 | 42 / 191 / 1,062 | 1.7% |
| DB | 40 (33 / 7) | 0.09% | 3,028 | 727 | 38 / 92 / 712 | 4.7% |

- **종류마다 자료의 양이 크게 다르다.** RH 는 28 레이어 (HBNU 는 4), DB 는 40 레이어 (HBNU 는 7), IS 는 50 레이어 (기존 GT 는 9) 다. 이 셋은 한쪽 장비의 본보기가 거의 전부다.
- 넓이로는 PS 와 IS 가 가장 크다 (한 조각이 판의 몇 분의 일을 덮는다). SE · SP · OM · DB 는 작은 조각이다.
- 학습 몫 298 장에서 그 결함이 있는 맵: IS 43 · PS 52 · RS 184 · RH 23 · SE 202 · SP 140 · OM 90 · DB 41. 뺀 65 장: IS 7 · PS 12 · RS 37 · RH 5 · SE 29 · SP 35 · OM 21 · DB 6.
- 학습에 쓰는 사람 GT 254 장에서 스위치가 켜지는 비율: SE 0.63 · RS 0.58 · SP 0.55 · OM 0.28 · PS 0.20 · IS 0.17 · DB 0.15 · RH 0.09.
  한 장에 든 결함의 종류는 2 – 3 가지가 가장 많다 (0 가지 12 장 · 1 가지 32 · 2 가지 75 · 3 가지 75 · 4 가지 43 · 5 가지 이상 17).

### 2.2 부품 배치를 라벨에서 뽑는 규칙 (사람 GT — CAD 가 없다)

    부품 자리 = Printed ∪ SE ∪ OM
              + 그 안에 갇힌 구멍 가운데 분말이 5% 에 못 미치는 것
              + 부품을 가로지르는 결함 화소 (양쪽 12 px 안에 부품이 있는 것 — 결함의 모양마다 보는 방향이 다르다)

| 결함 | 보는 방향 | 그 결함의 화소 가운데 이 규칙에 걸리는 비율 | |
|---|---|---:|---|
| RS (가로 줄) | 같은 열의 위 · 아래 | 6.6% (HBNU 6.9% · 기존 GT 1.5%) | `gen_label/only_se_rs` 와 같은 규칙 |
| RH (세로 줄) | 같은 행의 왼쪽 · 오른쪽 | 0.9% (HBNU 8.4% · 기존 GT 0.0%) | 새로 넣었다 — HBNU 의 RH 가 부품 위를 지난다 |
| IS · PS · SP · DB (덩어리) | 네 방향 모두 | 0.1% · 0.0% · 0.6% · 0.7% | 부품 한가운데에 놓인 것만 부품 자리로 친다 |

- 그대로 두면 라벨의 부품에 틈이 생겨 "틈 = 결함" 을 배우고, 틈이 없는 CAD 를 넣으면 결함이 부품 앞에서 끊긴다 — `gen_label/only_se_rs` 의 RS 와 같은 까닭이다.
- **SE · OM 은 화소 전부가 부품 자리 안이다** (바탕에 넣었으니 당연하다). 그래서 맵에서도 이 둘은 부품 위의 결함으로 다룬다 (정답을 만들 때 그 칸을 부품으로 치고, 다듬을 때 부품 밖으로 나간 화소를 되돌린다).
- **덩어리 결함은 거의 다 분말 위에 칠해져 있다.** SP 화소의 12.6% · DB 의 9.6% 가 부품에서 3 px 안이지만 부품 안으로 들어간 것은 드물다. 한쪽에만 부품이 있는 화소 (부품 가장자리에 걸친 조각) 는 부품인지 분말인지 라벨로는 알 수 없어 분말로 둔다.
  "한 방향만 맞아도" 로 넓히면 SP 4.1% · DB 3.7% 가 걸리는데, 가까이 놓인 두 부품 사이의 분말 틈까지 부품으로 잇게 된다 — 좁은 쪽을 골랐다.
- 부품이 결함에 통째로 덮인 자리 (넓은 IS · PS 아래의 부품) 는 되살릴 수 없다 — 그 자리는 분말로 읽힌다.

### 2.3 512² 로 줄이기 — 문턱 0.35 가 여덟 종류에 다 맞는가

| 결함 | 넓이 (원본의 배) | 원래 화소의 포함률 |
|---|---:|---:|
| IS · PS | 1.01 · 1.00 | 1.00 · 1.00 |
| RS | 1.04 | 0.93 |
| **RH** | **1.16** | **0.87** |
| SE | 1.07 | 0.92 |
| SP | 1.08 | 0.90 |
| OM | 1.05 | 0.95 |
| DB | 1.09 | 0.96 |

(레이어 중앙값.) 가장 나쁜 것이 RH 다 — 가는 세로 줄이 촘촘해서 512² 에서 조금 굵어지고 일부를 잃는다. 문턱을 0.25 로 내리면 1.55 배로 부풀고, 0.5 로 올려도 1.10 배 · 0.84 다. 0.35 를 그대로 쓴다.

### 2.4 DSCNN 예측의 SE 층 — 여덟 클래스판에서 무엇을 받는가

층은 `gen_label/only_se_rs` 와 같은 44 층이다 (B2 28 · B3 6 · B4 6 · B5 4 — SE 가 30 화소 이상이고 그 절반 이상이 CAD 의 부품 위. 고른 까닭 · 규칙은 `experiments/generators/gen_label/only_se_rs/PLAN_LABELMAP.md` §2.5).
**이 층들은 사람이 칠한 것이 아니라 모델 (DSCNN) 의 출력이다.** 부품 배치는 CAD 다.

`gen_label/only_se_rs` 는 이 층에서 RS · SE 만 읽었다. 여덟 클래스판에서는 12-class 를 `pbf-2026.11` 로 옮긴다 — v9 의 S1 이 쓰는 표 (`experiments/segmentation/v9_staged/config_v9.ORNL12_TO_NEW`) 를 옮겨 적었다.

44 층에 든 것 (1036² 로 환산):

| DSCNN 의 클래스 | 새 번호 | 있는 층 (30 px 이상) | 있는 층의 화소 (중앙값) | 전체 화소의 비율 | CAD 부품 위의 비율 |
|---|---|---:|---:|---:|---:|
| 2 Recoater Hopping | RH | 0 | – | 0.000% | – |
| 3 Recoater Streaking | RS | 38 | 7,586 | 0.80% | 0.11 |
| 6 Debris | DB | 7 | 129 | 0.013% | 0.97 |
| 7 Super-Elevation | SE | 44 | 67 | 0.57% | 0.97 |
| **8 Spatter** | **SP** | **44** | **106,574** | **9.17%** | 0.09 |
| 10 Over Melting | OM | 22 | 324 | 0.017% | 0.99 |
| 4 Incomplete Spreading | 라벨 없음 | 12 | 10,109 | 0.41% | 0.01 |
| 5 Swelling | 라벨 없음 | 44 | 2,278 | 0.16% | 0.93 |
| 9 Misprint | 라벨 없음 | 19 | 178 | 0.013% | 0.00 |
| 11 Under Melting | 라벨 없음 | 28 | 27,189 | 1.43% | 0.99 |

- **대응이 없는 네 클래스는 "라벨 없음" 으로 둔다** (v9 와 같다 — IS 는 새 체계의 IS / PS 를 가를 수 없고, Swelling 은 SE 로 읽기에 불확실하고, Misprint · Under Melting 은 새 체계에 없다).
  그 칸은 손실에서 빠진다. 한 층에 중앙값 28,000 화소 (판의 2.6%) 이고, B2 의 초반 층에서는 Under Melting 이 부품의 큰 부분을 덮는다 (그림의 보라색).
  그래서 **IS · PS 는 DSCNN 층에서 오지 않는다.**
- **Spatter 는 기본으로 받지 않는다** (정함). 이 44 층에서 DSCNN 의 Spatter 는 판의 9.2% 다 — 한 층에 중앙값 10 만 화소로, 사람 GT 의 Spatter (있는 레이어의 중앙값 2,300 화소) 의 46 배다.
  512² 의 칸으로 세면 학습 자료의 Spatter 는 사람 GT 가 81 만 칸, DSCNN 층이 112 만 칸 — **받으면 Spatter 본보기의 58% 가 DSCNN 의 것이 된다.**
  게다가 B2 의 28 층 가운데 13 층은 초반의 이웃한 층 (8 – 34 층) 이라 같은 자리에 같은 모양의 Spatter 가 되풀이된다.
  이 층들은 SE 를 늘리려고 넣은 것인데, Spatter 를 받으면 Spatter 의 학습이 DSCNN 쪽으로 넘어간다 — 그래서 뺐다. 그 화소는 이 층에서 "결함 없음" 으로 읽힌다.
  모양 자체는 기존 GT 의 Spatter (부품 옆으로 번진 넓은 자국) 와 닮았다 (`experiments/generators/gen_label/all_8_defects/figures/code/pool_check_2026-12-03/training_maps_{gt,dscnn}.png`).
- **받는 것은 RS · RH · SE · OM · DB 다** (RH 는 이 층들에 없어 실제로는 넷). OM 은 22 층에 조금씩 (중앙값 324 화소), DB 는 7 층 (B3 의 7 층에 3,098 화소 — 부품 하나를 통째로 Debris 라 했다. 사람 GT 의 DB 는 대부분 분말 위다).
- **바꾸는 법** — 풀에는 대응되는 결함이 다 들어 있고, 학습할 때 고른다 (풀을 다시 만들지 않는다):
  `--dscnn-classes RS RH SE SP OM DB` (Spatter 까지), `--dscnn-classes RS SE` (`gen_label/only_se_rs` 처럼), `--sources legacy hbnu` (DSCNN 층을 아예 뺀다).
- 스위치의 빈도표는 사람 GT 의 레이어로만 센다 (`gen_label/only_se_rs` 와 같다).

### 2.5 라벨 풀

`cache/gen_labelmap_c8/pool/pool_v1_s512.{npz,json}` — 363 장 (기존 GT 121 · HBNU 198 · DSCNN 층 44) × 10 채널 (결함 여덟 · 부품 자리 · 라벨 있음) × 512². 파일 6.5 MB, 메모리에서는 951 MB.
CPU 26초 (compose 의 `pool` phase — `train` 이 없으면 알아서 만든다). 학습은 298 장 (781 MB) 을 GPU 에 올려 두고 묶음을 GPU 에서 만든다.

---

## 3. 모델 · 학습

| | 값 |
|---|---|
| 출력 | 9 × 512 × 512 — "결함 없음" + 결함 여덟. 칸마다 가장 큰 채널을 고른다 |
| 조건 (그림) | 4 × 512 × 512 — 부품 배치 · 라벨 있음 · 칸의 세로 · 가로 자리 |
| 조건 (값) | 스위치 여덟 (끔 · 켬 · 모름). 학습 때 15% 의 표본에서 여덟 개를 한꺼번에 "모름" 으로 뗀다 |
| 신경망 | `gen_label/only_se_rs` 의 U-Net (입력 13 채널 · 출력 9 채널). 2,090 만 파라미터 |
| 학습 | 30,000 step (제안값), GPU 당 batch 8, AdamW 1e-4 (warmup 500), EMA 0.9999, bfloat16 |
| 속도 · 메모리 | **GPU 한 대에서 6.0 step/s · 16.1 GB** (2026-12-03 의 200 step 시험, RTX 5090) → 30,000 step 은 GPU 2대로 약 1시간 반 (학습 83분 + 표본 시트 12 장 × 55초) |
| 저장 | 2,500 step 마다 EMA 사본 + 표본 시트 (맵 21 장) + 암기 수치 |

---

## 4. 결함 맵 만들기

`sampling/draw.py` — `gen_label/only_se_rs` 와 같은 순서다: 부품 배치 (ORNL 의 CAD 나 뺀 사람 GT 의 배치) → 스위치 (학습에 쓴 사람 GT 레이어 하나의 조합) → 512² 의 맵 (DDIM 50 단계) →
1036² 로 늘려 부품 배치 위에 얹고 다듬는다 (`compose_label`: SE · OM 은 부품과 그 둘레 3 px 밖의 화소를 되돌리고, 결함마다 30 px 미만의 조각을 지운다). 클래스 번호는 `pbf-2026.11` 의 0 – 9.

**결함 생성 규칙 (2026-12-13)**: 그릴 때 `gen_label/rules/` 의 규칙을 참고하게 할 수 있다 (`draw_maps(use_rules=True)` · `sample` 의 `--rules` — 기본은 끔).
자리 (그릴 때 놓일 수 없는 칸의 결함을 끈다) · SE / OM 의 같은 쪽 · RS 줄 잇기 · IS / PS 를 넓은 영역 한두 군데로 · 그 영역을 판의 40% (IS) · 20% (PS) 이상으로 (그린 뒤 — 마지막 둘은 사용자가 준 규칙이다). 규칙 · 근거 · 효과는 `../rules/RULES.md`, 실행은 `docker/README.md` 의 "결함 생성 규칙".

**맵 세트를 저장하는 단계 (`write_maps.py`) 는 여기에도 없다.**

---

## 5. 구현 상태 (2026-12-03)

```
experiments/generators/gen_label/all_8_defects/
├── PLAN_LABELMAP_C8.md         이 문서
├── config_labelmap_c8.py       경로 · 클래스 · 규칙 · 모델 · 학습 설정
├── splits/holdout_f0_v1.json   보지 않을 65 레이어 (gen_label/only_se_rs 의 것을 복사)
├── splits/dscnn_se_v1.json     DSCNN 예측에서 고른 SE 층 44 개 (gen_label/only_se_rs 의 것을 복사 — data/dscnn_se.py 가 다시 만들 수 있다)
├── data/
│   ├── dscnn_se.py             층 고르기 (gen_label/only_se_rs 와 같다) + 12-class → pbf-2026.11 (`to_new`)
│   ├── label_pool.py           세 출처의 라벨 → 부품 자리 · 결함 여덟 종류의 넓이 비율 (라벨 풀), 학습 몫 / 뺀 몫 · 출처 · DSCNN 층에서 받는 결함으로 가르기
│   └── maps.py                 학습 묶음 (GPU 에서 증강 → 문턱 → 정답 · 조건 그림 · 스위치)
├── models/{unet, diffusion}.py gen_label/only_se_rs 의 것을 복사 (코드는 같고 채널 수만 다르다)
├── training/train_map.py       학습 (DDP, EMA, 표본 시트, 암기 점검)
├── sampling/
│   ├── draw.py                 조건 그림 · 스위치 뽑기 · 512² 의 맵 → 1036² 의 라벨 맵 (다듬기)
│   └── sheet.py                표본 시트 + 암기 점검 (학습 중 · 학습 뒤)
└── docker/                     compose (GEN_LABELMAP_C8_PHASE = scan | pool | train | sample), README
```

확인한 것 (전부 compose 로, 로그는 `logs/gen_labelmap_c8/`):
- 라벨 풀 — 363 장, CPU 26초. 레이어 수 (121 · 198 · 44) 와 RS · SE 가 있는 학습 맵의 수 (184 · 202) 가 `gen_label/only_se_rs` 의 풀과 같다.
- 학습 맵을 그림으로 — `experiments/generators/gen_label/all_8_defects/figures/code/pool_check_2026-12-03/` (`training_maps_gt.png` 사람 GT 8 장, `training_maps_dscnn.png` DSCNN 층 6 장 — 전부 받은 것과 기본을 나란히).
  여덟 종류가 제 색으로 들어가고, 라벨에서 뽑은 부품 배치가 부품의 모양대로 나온다.
- 스모크 (작은 모델 · 128² · 30 step) — GPU 한 대, GPU 두 대 (DDP, `--dscnn-classes` 에 SP 를 넣은 것), `sample`, `--resume` (같은 설정이면 이어지고, `--dscnn-classes` 가 다르면 멈춘다).
- 실제 크기 200 step — 6.0 step/s · 16.1 GB, 표본 시트 55초.

**하지 않은 것**: 풀런, 그 뒤의 점검 (만든 맵의 양 · 암기 · 스위치). `gen_label/only_se_rs` 의 풀런에서는 기본 설정 (EMA 사본 · guidance 2) 이 결함을 진짜의 1/5 쯤만 그렸다 —
이 모델도 같을 수 있으니 풀런 뒤에 `sample` phase 로 guidance 를 바꿔 가며 봐야 한다.

---

## 6. Claude 가 정한 것 (사용자의 확인 전)

| 무엇 | 값 | 근거 |
|---|---|---|
| "DSCNN 결과 일부" | `gen_label/only_se_rs` 와 같은 SE 층 44 개 | 지난번에 정하신 자료 그대로로 읽었다. 다른 층을 더 고르려면 `data/dscnn_se.py` 의 규칙을 바꾼다 |
| DSCNN 층에서 받는 결함 | Spatter 를 뺀 RS · RH · SE · OM · DB | §2.4 — 받으면 Spatter 본보기의 58% 가 DSCNN 의 것이 된다 |
| DSCNN 의 12-class 를 옮기는 표 | v9 의 것 그대로. 대응이 없는 넷은 라벨 없음 | v9 의 S1 이 같은 예측을 그렇게 읽는다 |
| 부품을 가로지르는 결함 | RS 위 · 아래, RH 왼쪽 · 오른쪽, 덩어리 넷은 네 방향 모두 (12 px) | §2.2 의 측정 |
| SE · OM 은 부품 위 | 정답 · 다듬기에서 부품으로 묶는다 | 사람 GT 에서 둘 다 화소 전부가 부품 영역 안이다 |
| 한 칸에 결함이 겹칠 때 | 가장 넓게 덮은 것 | |
| 다듬기의 가장 작은 조각 | 여덟 종류 모두 30 px | 30 px 미만 조각의 넓이가 0 – 9% (SE 가 가장 많다) |
| 표본 시트의 줄 | 뺀 GT 6 줄 (여덟 종류가 고루 보이게) + CAD 3 줄 | |
| 학습 길이 · 모델의 크기 | `gen_label/only_se_rs` 와 같다 (30,000 step · base 32) | 결함이 여덟으로 늘었지만 먼저 같은 조건에서 본다 |

---

## 7. 위험 요소

- **드문 종류.** RH (학습 23 장) · DB (41) · IS (43) 는 본보기가 적고 한쪽 장비에 몰려 있다. 스위치를 켜도 나오지 않거나, 본 맵을 베낄 수 있다 — 표본 시트의 "종류마다 켠 맵 → 나온 맵" 과 암기 수치로 본다.
- **결함의 양.** `gen_label/only_se_rs` 의 모델은 기본 설정에서 결함을 진짜의 1/5 만 그렸고 guidance 로도 고르게 풀리지 않았다. 같은 모델 · 같은 학습이라 여기서도 나올 수 있다.
- **넓은 결함과 작은 결함이 한 모델에.** PS · IS 는 판의 몇 분의 일을 덮고 SE · SP · DB 는 몇십 화소다. 손실에 가중이 없어 넓은 쪽이 손실의 대부분을 차지한다.
- **두 가지 라벨 양식.** DSCNN 층의 RS · SE · OM · DB 가 사람 GT 의 것과 한 풀에 있다 (장비 조건이 없어 모델은 가르지 못한다). 어색하면 `--sources legacy hbnu` 로 사람 GT 만의 실행과 견준다.
- **DSCNN 층의 라벨 없는 자리.** B2 의 초반 층에서 부품의 큰 부분이 라벨 없음이다 (Under Melting). 그 층들이 주는 것은 부품 가장자리의 작은 SE 와 판을 가로지르는 RS 다.
- **부품 가장자리의 덩어리 결함.** 부품에 걸친 SP · DB 가 부품인지 분말인지 알 수 없어 분말로 둔다 — 모델이 "이 결함은 부품 옆의 분말에만 놓인다" 고 배울 수 있다.

---

## 부록. 수치의 출처

- §2.1 · §2.2 · §2.3: 2026-12-03 에 사람 GT 324 장을 원본 해상도에서 잰 값 — `experiments/generators/gen_label/all_8_defects/figures/code/pool_check_2026-12-03/measure_gt_classes.py` (CPU 9초. `gen_label/only_se_rs` 의 설정을 읽는다).
- §2.4 의 표: 같은 폴더의 `measure_dscnn44.py` (CPU 22초). 칸 수 (81 만 · 112 만) 와 그림: `view_training_maps.py`. 세 스크립트의 출력은 같은 폴더의 `summary.md` 에 있다.
- §2.1 의 레이어 수 · 스위치의 비율, §2.5: 라벨 풀의 기록 (`cache/gen_labelmap_c8/pool/pool_v1_s512.json`).
- §3 의 속도 · 메모리: `logs/gen_labelmap_c8/probe200_gpu1_2026-12-03.log`.
