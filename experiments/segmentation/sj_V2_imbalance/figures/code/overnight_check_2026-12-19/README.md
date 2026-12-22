# 밤사이 실행 일곱의 요약 (2026-12-19, 04:52 에 띄운 것)

실행들의 채점 파일을 한 표로 모으는 스크립트와 그 결과다. 그림이 아니다.

- **무엇을 학습한 실행들인가**: 일곱 모두 **사람 GT 만** (기존 GT 103 + HBNU 156 장, fold 0). 생성 데이터 · DSCNN 예측은 쓰지 않았다.
- **조건**: 실행 하나 = GPU 한 대 × 4 장 × 10,000 step ("동시 방식"). 정식 조건 (GPU 4대 × 4 장) 의 1/4 만 본다 — **기준선 J 의 0.218 · 0.471 과 바로 견줄 수 없고, 같은 조건의 대조군과 견준다.**
- **채점**: 본 적 없는 HBNU 43 장 · 기존 GT 22 장, 원본 해상도.

| 파일 | 무엇 |
|---|---|
| `overnight_summary.py` | 실행 목록 (`sj_discussion_page/launch_plan.json`) 을 읽어 run 마다의 `metrics.json` · 재현율 보고서 · `result.json` · `curve.csv` 를 모은다. 끝나지 않은 실행은 "실행 중" · "대기" 로 적는다 — 아무 때나 다시 돌려도 된다 |
| `summary.md` · `summary.json` | 그 결과. ① 결함 mIoU 와 클래스별 IoU ② 재현율 쪽 (τ = 0) ②′ 칠한 양 (예측한 결함 화소 ÷ 정답) ③ 같은 재현율 · 같은 헛짚음 수에서 견준 값 (τ 곡선을 보간) ④ seed 를 바꿨을 때의 흔들림 ④′ CE + Tversky 의 몫을 두 seed 에서 ⑤ 2 × 2 (손실 × 백본) 의 몫과 겹침 ⑥ 실행 정보 |
| `soma_breakdown.py` | 채점의 혼동 행렬 (`confusion_counts.npy`) 과 `metrics.json` 의 소스 · 공정별 값에서 "차이가 어디서 오는가" 를 다시 센다 (모델을 돌리지 않는다) |
| `breakdown.md` · `breakdown.json` | 그 결과. ① IS ↔ PS 가 서로 바뀌는 정도 · 두 클래스를 합쳐 센 결함 mIoU ③ 기존 GT 의 소스마다 ④ HBNU 의 공정마다 (두 대조군과 견준 수) ⑤ 1036² 의 값. 논의 페이지가 이 json 을 읽는다 |
| `write_run_readmes.py` | 끝난 run 폴더마다 `README.md` 를 쓰고, `figures/README.md` 의 실행 표와 README 셋 (`sj_V2_imbalance/README.md` · `sj_V1_soma/README.md` · `sj_V1_soma/figures/README.md`) 의 핵심 표를 다시 쓴다 (`breakdown.json` 이 먼저 있어야 한다) |
| `hbnu_is_ps_labels.py` · `hbnu_is_ps_labels.md` | HBNU 사람 GT 의 라벨만 읽어 (CPU, 몇 초) 한 공정 안에 "IS 가 넓은 층" 과 "PS 가 넓은 층" 이 함께 있는 공정을 센다 — 68 공정 가운데 5 (검증 fold 0 에 든 것은 PR-2-1111 하나, 넷은 학습 쪽) |
| `per_layer_counts.py` · `per_layer_counts.{md,json}` | `../../soma_vs_control_2026-12-19/per_layer.json` (그 폴더의 스크립트가 예측해 쓴 것) 을 읽어 SoMA 가 오른 장 · 내린 장을 센다 — 기존 GT 19 장 가운데 15 · 4, HBNU 41 장 가운데 22 · 19 |

다시 만들기 (학습 · GPU 없이, 1초):

```bash
cd /home/taehoon && DefSeg_AM/venv/bin/python -B \
  DefSeg_AM/experiments/segmentation/sj_V2_imbalance/figures/code/overnight_check_2026-12-19/overnight_summary.py
```

앞의 세 스크립트는 아무 때나 다시 돌려도 된다 (순서: `overnight_summary.py` · `soma_breakdown.py` → `write_run_readmes.py`). 뒤의 둘은 따로 돈다 (`per_layer_counts.py` 는 그림 폴더의 `per_layer.json` 이 먼저 있어야 한다).

**결과 (2026-12-19 아침 — 일곱 모두 끝난 뒤)**: 손실을 바꾼 것은 기준선의 가중 CE 를 넘지 못했다 — CE + Tversky 는 두 seed 에서 HBNU 는 대조군과 같고 (0.179 → 0.179 · 0.206 → 0.206) 기존 GT 는 둘 다 내렸다 (−0.026 · −0.042 — DB · OM 두 클래스), CE + Lovász (seed 하나) 는 대조군의 seed 차이 (HBNU 0.027 · 기존 GT 0.010) 안이다. 둘 다 덜 칠한다 (결함 화소 −15% 안팎 · −6 – −8%, 헛짚은 객체 −9 – −14 개 / 장, 재현율 −0.01 – −0.07). SoMA 는 기존 GT 22 장에서 결함 mIoU 0.427 · 0.417 → 0.475 · 0.488 — 큰 몫이 소스 `v2021_LPBF` 의 IS / PS 를 가려낸 것이라 두 클래스를 합쳐 세거나 빼면 +0.02 – +0.07 (레이어로 세면 19 장 가운데 15 장이 오름), 본 적 없는 HBNU 공정에서는 그대로. HBNU 의 결함 mIoU 의 차이는 거의 전부 IS ↔ PS 의 뒤바뀜이고 (합쳐 세면 일곱 실행이 0.270 – 0.284) HBNU 의 정답 쪽에서도 한 공정 안에서 IS 와 PS 가 갈린다.

읽는 법과 해석은 논의 페이지의 "결과" 와 `../../../README.md` 의 "밤사이 실행 — 결과" 에 있다.
