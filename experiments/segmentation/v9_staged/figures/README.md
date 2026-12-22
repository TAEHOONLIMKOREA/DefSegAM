# figures — v9 (생성 데이터 → 기존 GT → HBNU GT 를 단계로 이어 학습)

본 적 없는 레이어 (fold 0) 에서는 두 사람 GT 를 섞어 한 번에 학습한 **J 가 가장 높다** — HBNU 0.218 · 기존 GT 0.471. 단계로 이어 학습한 S · GS 는 HBNU 가 0.18 이고 기존 GT 를 잊는다 (0.092 · 0.139). 생성 단계 (S1) 의 효과는 보이지 않는다 (GS − S = +0.002).
배포용 모델 (GS 를 전부 학습한 S3) 의 HBNU 0.824 는 학습한 레이어에서 잰 값이라 성능이 아니다.

실행 이름은 `…_10cls_v9-<구성>-s<seed>-<단계>` — 구성 하나가 단계마다 run 폴더를 하나씩 갖는다.

## 본 적 없는 레이어에서 — 교차검증 fold 0

| run 폴더 | 구성 · 단계 | 여기까지 학습한 것 | HBNU 검증 43 레이어 | 기존 GT 검증 22 레이어 |
|---|---|---|---:|---:|
| [`…v9-GS-s42-S1/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S1/README.md) | GS 의 1 단계 | 생성 세트 + DSCNN 라벨 (사람 GT 없음) | 0.051 | 0.039 |
| [`…v9-GS-s42-S2/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S2/README.md) | GS 의 2 단계 | 생성 세트 → 기존 GT | 0.093 | 0.461 |
| [`…v9-GS-s42-S3/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S3/README.md) | **GS 의 끝** | 생성 세트 → 기존 GT → HBNU | **0.181** | **0.139** |
| [`…v9-S-s42-S2/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-S-s42-S2/README.md) | S 의 1 단계 (= v6 의 `inlayer` 모델) | 기존 GT | 0.101 | 0.467 |
| [`…v9-S-s42-S3/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-S-s42-S3/README.md) | **S 의 끝** | 기존 GT → HBNU | **0.179** | **0.092** |
| [`…v9-J-s42-J/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J/README.md) | **J** (단계 하나) | 기존 GT + HBNU 를 섞어 한 번에 | **0.218** | **0.471** |

## 전부 학습한 모델 (구성 GS)

| run 폴더 (`v6/full/`) | 학습한 것 | HBNU 199 레이어 | 기존 GT 125 레이어 |
|---|---|---:|---:|
| [`…v9-GS-s42-S1/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S1/README.md) | 생성 세트 2,523 장 + DSCNN 라벨 | 0.060 | 0.048 |
| [`…v9-GS-s42-S2/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S2/README.md) | → 기존 GT 125 레이어 전부 | 0.101 | 0.809 † |
| [`…v9-GS-s42-S3/`](vitb14_reg_dpt_dual_sz1036_10cls_v9-GS-s42-S3/README.md) — **배포용 모델** | → HBNU 199 레이어 전부 | 0.824 † | 0.153 † |

† 그 모델이 학습한 레이어에서 잰 값 — 성능이 아니다 (S3 의 기존 GT 0.153 은 S2 에서 배운 것을 S3 을 거치며 잊은 정도다). † 없는 값은 본 적 없는 레이어다.

결함 mIoU · 원본 해상도 · 마지막 가중치 · seed 42. fold 0 의 기존 GT 검증 22 레이어는 v6 – v8 의 기준선이 쓴 것과 같다 (v6 의 값 0.467).
fold 1 – 4 는 아직 돌지 않았다 — 위의 판정은 fold 하나 · seed 하나의 것이다.

| 그 밖의 폴더 | 무엇 |
|---|---|
| [`compare/`](compare/README.md) | fold 0 에서 J · S · GS 를 한 표로 견준 것과 판정 (클래스별 IoU · 1036² 의 값까지) |
| [`checks/`](checks/README.md) | S1 이 쓰는 그려 넣기 세트 `ins_v1` 의 점검 (학습 전에 본 것) |
