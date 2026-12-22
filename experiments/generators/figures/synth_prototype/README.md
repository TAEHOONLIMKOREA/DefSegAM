# synth_prototype — 규칙으로 결함을 그려 넣어 본 시제품 (RuleSynth)

생성 모델을 학습하기 전에 (2026-11-17), "결함을 규칙으로 만들어 사진에 넣으면 분할 모델이 그 결함으로 읽는가" 를 본 사전 점검이다. **학습은 하지 않았다** — 이미 학습된 분할 모델 (사람 GT 만으로 학습한 v5 의 fold 모델) 에 넣어 본 것이다.

## 나온 것

- 규칙으로 만든 Super-Elevation 을, 진짜 사진만으로 학습한 모델이 진짜 SE 와 비슷한 비율로 SE 라 읽는다 (만든 것 96% · 진짜 91% — 같은 장비의 사진에서).
- 주석 없는 ORNL 사진에 넣으면 59 – 71% 만 알아본다. ORNL 사진은 **원본 밝기** 로 넣어야 한다 (레이어마다 밝기를 늘린 캐시를 넣으면 결과가 달라진다 — `…_raw` 대 `…_stretched`).

수치와 해석의 정본은 `docs/SYNTHETIC_DATA_NOTES.md` 다.

## 들어 있는 것

| 파일 | 무엇 |
|---|---|
| `real_RS_RH_DB.png` · `real_RS_zoom.png` · `real_SE_Sw_IS.png` · `real_SP_OM_UM.png` | 진짜 결함이 사진에서 어떻게 보이는지 모은 것 (클래스 묶음별) — 규칙을 정하려고 봤다 |
| `fig_se_sources.png` · `fig_new_sources.png` · `fig_swelling.png` · `fig_loso.png` | 규칙으로 만든 결함을 사람 GT 의 사진에 넣어 평가한 그림 — 수치는 `records_eval_gt.json` |
| `fig_ornl_raw_band.png` · `fig_ornl_raw_blob.png` | 주석 없는 ORNL 사진 (원본 밝기) 에 넣어 본 것 — `records_ornl_raw.json` |
| `fig_ornl_stretched_blob.png` | 같은 것을 밝기를 늘린 사진에 — `records_ornl_stretched.json` |

## 알아 둘 것

- 만든 스크립트는 저장소 루트의 `scripts/synth_prototype/` 에 있다. 계획은 `docs/PLAN_RULESYNTH.md` (계획만 — 이 방식으로 분할 모델을 학습한 실험은 없다).
- 그 뒤의 길은 규칙이 아니라 생성 모델이었다 (`gen_photo/…` · `gen_label/…`). 위로: [../README.md](../README.md)
