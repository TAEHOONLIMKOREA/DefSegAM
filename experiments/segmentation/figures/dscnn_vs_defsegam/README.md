# dscnn_vs_defsegam — ORNL 이 배포한 DSCNN 예측과 DefSeg-AM (v4) 을 나란히 놓은 그림

논문 · 학위논문에 넣으려고 그린 정성 비교다 (2026-07-09 – 13, `scripts/figure_dscnn_vs_defsegam`). 줄마다 레이어 하나, 열은 넷 — 용융 직후 사진 · 도포 직후 사진 · DSCNN (ORNL 이 배포한 예측) · DefSeg-AM v4 의 예측. 수치는 없다 — 그림뿐이다.

| 파일 | 무엇 |
|---|---|
| `dscnn_vs_defect_segam_5builds.png` | 다섯 빌드에서 한 레이어씩 (B1 300 · B2 331 · B3 1206 · B4 761 · B5 860 층). 가장 나중에 그린 판 (07-13) |
| `dscnn_vs_defsegam_v4_5builds.png` | 같은 구성의 앞선 판 (07-10) |
| `dscnn_vs_defsegam_v4_B2.png` · `…_B2_diverse_shapes.png` | Build 2 의 레이어 다섯 장 — 두 번째 것은 결함의 모양이 여러 가지인 층을 고른 것 (이름으로 본 것) |
| `thesis_seg_compare_5builds.{png,pdf}` | 학위논문용 — 위의 다섯 빌드 그림에서 제목과 범례의 번호를 뺀 것. **만든 스크립트가 저장소에 없다** |

## 알아 둘 것

- 여기의 "DSCNN" 은 ORNL 이 배포한 예측이다 (DSCNN 재구현이 아니다). v4 는 서빙 중인 11 클래스 모델이다.
- 사람 GT 가 없는 사진이라 어느 쪽이 맞는지는 이 그림으로 알 수 없다.
- PNG · PDF 뿐이라 git 에는 이 README 만 올라간다. 위로: [../README.md](../README.md)
