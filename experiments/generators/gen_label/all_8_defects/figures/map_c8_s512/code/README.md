# code/ — 점검 기록 (그림이 아니다)

이 폴더에는 그림 · 표본이 아니라 **그때 한 번 돌린 점검** 이 들어 있다 — 폴더마다 스크립트와 그 결과 (수치 · 로그 · 시트) 가 함께 있다.
저장소의 코드가 아니다 (학습 · 그리기 코드는 이 폴더를 읽지 않는다). 스크립트에 적힌 경로 · 모듈 이름은 그때의 것이라, 다시 돌리려면 고쳐야 한다.

| 폴더 | 무엇을 점검했나 | 먼저 볼 것 |
|---|---|---|
| `held_check_2026-12-04/` | 점검 ① 양 — 뺀 65 레이어의 배치로 맵을 만들어 결함의 양을 진짜와 견줬다 (가중치 · guidance 별) | `summary.md` · `held_sweep_table.md` |
| `placement_check_2026-12-13/` | 점검 ② 놓이는 방식 — SE · OM 이 부품의 같은 쪽에 놓이는가, 조각의 수, 레이어마다의 양 | `placement_check.json` · `side_direction_gt.json` |
| `rules_check_2026-12-13/` | 점검 ③ 결함 생성 규칙 (`gen_label/rules/`) 을 켠 효과, 규칙의 값을 정한 측정 | `sheet_rules.png` · `sheet_regions.png` · `sheet_size.png` · `sheet_shape.png` · `rules_check.json` |

세 점검에서 나온 값은 위 폴더의 README 에 표로 모았다 — [../README.md](../README.md)
