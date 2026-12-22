# compare — v8 의 실행을 기준선과 한 표로 모은 비교와 판정

`compare` phase (GPU 불필요) 가 만든다 — 밝기 맞춤 실행 (B) 을 보정 없는 기준선 (v7 의 꼬리표 N, seed 42 · 43 · 44) 과 fold 마다 한 표로 모은다.

| 파일 | 무엇 |
|---|---|
| `sz1036/inlayer.md` | `inlayer` fold — 실행별 클래스 IoU · 놓친 비율 · 잘못 짚은 비율과 판정. **먼저 볼 것** |
| `sz1036/loso_L21.md` | `loso_L21` fold 의 같은 표 |
| `sz1036/summary.json` | 두 표의 수치 |

## 지금의 결과

| | `inlayer` 결함 mIoU (원본 해상도) | `loso_L21` 결함 mIoU |
|---|---:|---:|
| 기준선 — 보정 없음 (v7 의 N, seed 셋의 평균) | 0.467 | 0.169 |
| **B — 밝기 맞춤** (seed 42) | 0.477 (+0.011) | 0.161 (−0.008) |
| 판정 | 문턱 (+0.02) 아래 · 부작용 — DB IoU −0.087 | 문턱 안 (차이 없음) |

밝기를 맞춰도 오르지 않았다. seed 43 은 돌리지 않았다.

## 알아 둘 것

- 기준선의 `inlayer` seed 42 는 v6 의 실행이다 (같은 학습이라 그대로 쓴다).
- 다시 만들 때: `cd ../../docker` 에서 `DEFSEG_V8_PHASE=compare`. 위로: [../README.md](../README.md)
