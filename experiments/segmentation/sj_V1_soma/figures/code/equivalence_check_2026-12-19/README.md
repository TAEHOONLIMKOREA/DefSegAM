# SoMA 를 건 모델 = 사전학습 모델인가 (2026-12-19, GPU 3)

`check_soma.py equiv` — 560² 입력 (decoder 는 패치 격자가 짝수여야 한다 — 518² 은 안 된다):

- 네 단계 특징의 차이 최대 [0, 9.2e-5, 9.7e-5, 3.4e-5] (값의 크기 1 안팎) · logit 차이 1.5e-4 · 예측 일치 99.97% (무작위 decoder)
- ckpt 저장 → 새 모델에 읽기: 차이 0. 병합한 가중치 (W_res + B·A) 를 원래 DINOv2 에 넣기: 1.4e-4
- 얼린 block 0 – 2 에 gradient 없음 · 학습 텐서 108 개 (block 3 – 11 의 A · B · bias)
- block 3 의 q: 특이값 최대 2.54 · 중앙값 0.44 · 가장 작은 16 개의 최대 0.0093 — 에너지의 9.6e-7

`check_soma.py bench` — 메모리와 속도 (1036²): fp32 · 배치 4 는 32 GB 에 들어가지 않는다 · gradient checkpointing 을 켜면 23.1 GB · 1.93 s/step.
