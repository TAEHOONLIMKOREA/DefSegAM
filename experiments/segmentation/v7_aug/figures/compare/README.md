# compare — v7 의 실행들을 한 표로 모은 비교와 판정

`compare` phase (GPU 불필요) 가 만든다 — 각 실행의 채점 결과를 읽어 fold 마다 표 하나로 모으고, 기준선 (꼬리표 N 의 seed 셋) 과 견주어 판정을 낸다.

| 파일 | 무엇 |
|---|---|
| `sz1036/inlayer.md` | `inlayer` fold — 실행별 클래스 IoU · T · 놓친 비율 · 잘못 짚은 비율, 그리고 W 의 판정. **먼저 볼 것** |
| `sz1036/loso_L21.md` | `loso_L21` fold 의 같은 표 |
| `sz1036/summary.json` | 두 표의 수치 |

## 지금의 결과

| run 폴더 | 꼬리표 | seed | `inlayer` — T / 결함 mIoU | `loso_L21` — T / 결함 mIoU |
|---|---|---:|---:|---:|
| [`…v7-N-s42/`](../vitb14_reg_dpt_dual_sz1036_10cls_v7-N-s42/README.md) | N — 기준선 | 42 | 0.452 / 0.467 (v6 의 실행) | 0.180 / 0.165 |
| [`…v7-N-s43/`](../vitb14_reg_dpt_dual_sz1036_10cls_v7-N-s43/README.md) | N — 기준선 | 43 | 0.458 / 0.463 | 0.156 / 0.165 |
| [`…v7-N-s44/`](../vitb14_reg_dpt_dual_sz1036_10cls_v7-N-s44/README.md) | N — 기준선 | 44 | 0.450 / 0.470 | 0.183 / 0.177 |
| 기준선의 평균 (seed 셋) | | | T 0.453 (σ 0.0042) | T 0.173 (σ 0.0149) |
| [`…v7-W-s42/`](../vitb14_reg_dpt_dual_sz1036_10cls_v7-W-s42/README.md) | **W — 생성 세트 `w600_v1` 을 섞음** | 42 | 0.447 / 0.479 | 0.171 / 0.143 |
| W 의 판정 | | | 문턱 안 (차이 없음) | 부작용 — Spatter IoU −0.133 |
| [`…v7-gen500leak-s42/`](../vitb14_reg_dpt_dual_sz1036_10cls_v7-gen500leak-s42/README.md) | **생성 데이터셋 500 장을 그대로 섞음 — 검증이 새는 빠른 확인 (2026-12-15)** | 42 | 0.445 / 0.482 (증거 아님) | – |

원본 해상도 · 마지막 가중치. **T** = 판정에 쓰는 값 — 생성 세트가 겨냥한 클래스의 IoU 평균 (`inlayer`: RS · RH · SE · DB, `loso_L21`: RS · SE · DB). `inlayer` = 소스마다 몇 레이어씩 뗀 검증 22 레이어, `loso_L21` = 소스 L21 을 통째로 뗀 20 레이어.

## 알아 둘 것

- `inlayer` 의 기준선 seed 42 는 v7 의 실행이 아니라 v6 의 실행 (`…_10cls_v6` 의 `cv/inlayer`) 이다 — 같은 학습이라 그대로 쓴다.
- 판정의 문턱 (+0.030) 은 제안값이다. 다시 만들 때: `cd ../../docker` 에서 `DEFSEG_V7_PHASE=compare`. 위로: [../README.md](../README.md)
