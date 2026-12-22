# sj 실험의 논의 페이지

sj 실험 (`sj_V1_soma` — SoMA, `sj_V2_imbalance` — 클래스 불균형 손실) 의 조사 · 측정 · 결과 · 결정을 한 장에 모은 웹 페이지다.
2026-12-19 에 사용자의 요청으로 만들었다 ("아티팩트 말고 포트 열어서 페이지 만들어줘"). **실험이 아니다 — 학습도 모델도 없다.**

## 보는 법

```bash
bash experiments/segmentation/sj_discussion_page/serve.sh start     # 포트 55320 을 연다 (이미 떠 있으면 그대로 둔다)
bash experiments/segmentation/sj_discussion_page/serve.sh status
bash experiments/segmentation/sj_discussion_page/serve.sh stop
```

- 같은 망에서: `http://<이 컴퓨터의 주소>:55320/` (`serve.sh status` 가 주소를 찍는다).
- VS Code 로 붙어 있으면 "포트" 탭에서 55320 을 전달하고 `http://localhost:55320/` 로 본다.
- 서버는 `python3 -m http.server` 다. **`site/` 폴더 하나만 내보낸다** (저장소의 다른 파일은 보이지 않는다). 이 컴퓨터에서만 열려면 `BIND=127.0.0.1 bash serve.sh start`.
- 로그인이 없다 — 같은 망의 누구나 본다. 페이지에는 실험 수치만 있다.

## 만드는 법

```bash
venv/bin/python experiments/segmentation/sj_discussion_page/build_page.py     # GPU · torch 를 쓰지 않는다 (표준 라이브러리만), 1초
```

- 글은 `sections/NN_<id>.html` 에 있다 (첫 줄 `<!-- title: … -->` 이 절의 제목, 파일 이름의 번호가 순서).
- 글 안의 `{{이름}}` 자리에 `build_page.py` 가 만든 표 · 그림을 끼운다. 수치는 저장소의 채점 파일에서 읽는다:
  재현율 보고서 (`sj_V2_imbalance/figures/recall_report/`), 실행의 `run.json` · `result.json` · `metrics.json`, 1,000 step 시험의 결과, `launch_plan.json` (띄운 실행의 목록), 학습 로그의 step.
- **실행이 끝날 때마다 스스로 다시 만들어진다**: `sj_V2_imbalance/scripts/run_chain_1gpu.sh` 가 실행 하나를 마칠 때마다, `watch_rebuild.sh` 가 10분마다 부른다 (진행 상황 표 · 결과 표 · 자동 요약이 채워진다).
  해석을 적은 글 (`sections/` 의 파일) 은 사람이나 Claude 가 고친다.
- 그림은 inline SVG 다 (바깥 자원 · 라이브러리 없음). 색은 한 벌의 변수로 정해 두었고 (`template.html` 의 `--s1` … — 밝게 / 어둡게 두 벌), 그림마다 "표로 보기" 가 붙는다.

## 파일

| 파일 | 무엇 |
|---|---|
| `build_page.py` | 페이지를 만든다 — 자료 읽기, 그림 (SVG), 자동으로 쓰는 블록 (진행 상황 · 결과 · 요약) |
| `template.html` | 페이지의 틀 (CSS · 목차 · 툴팁 · 밝게 / 어둡게) |
| `sections/*.html` | 절마다의 글 |
| `launch_plan.json` | 띄운 실행의 목록 (`sj_V2_imbalance/scripts/launch_1gpu_factorial.sh` 가 쓴다) |
| `serve.sh` · `watch_rebuild.sh` | 서버 · 주기적으로 다시 만들기 |
| `site/index.html` | 만들어진 페이지 (다시 만들 수 있다) |
| `.run/` | 서버의 pid · 로그 (git 이 추적하지 않는다) |

폴더의 이름과 자리 (`experiments/segmentation/` — sj 실험 옆), 포트 55320, 서버를 `http.server` 로 한 것은 Claude 가 정했다 (사용자의 확인 전).
