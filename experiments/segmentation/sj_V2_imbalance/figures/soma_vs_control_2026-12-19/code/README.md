# code/ — 이 그림 폴더를 만든 스크립트 (그림이 아니다)

| 파일 | 무엇 |
|---|---|
| `soma_vs_control_panels.py` | 밤사이 실행 넷 (대조군 seed 42 · 43, SoMA + 가중 CE, SoMA + CE + Tversky) 의 `last.pt` 를 읽어 fold 0 의 검증 65 장을 예측하고, 위 폴더에 `per_layer.json` · `legacy_soma_gain.png` · `hbnu_is_ps.png` 를 쓴다. 예측만 한다 (학습이 아니다 — GPU 한 대, 2분). 모델은 sj_V1 의 `inference.evaluate.load_model` 로 읽는다 (SoMA 의 백본 가중치가 ckpt 에 들어 있어서 v6 의 읽기로는 안 된다) |

실행법은 위 폴더의 `README.md` 에 있다.
