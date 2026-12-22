#!/bin/bash
# 정식 조건의 SoMA 실행 (…_sjV1-J-soma-s42) 이 끝난 뒤에 한 번 돌린다 — 추론과 집계뿐이다 (학습 없음 · GPU 한 대 · 5분 안팎).
#   bash after_run.sh [GPU 번호, 기본 3]
# ① 재현율 보고서 (sj_V2 의 도구 — 기준선 J 의 것은 이미 있다)  ② 기준선 J 와의 비교 수치 (formal_vs_J.md · json)
# ③ 예측을 정답 옆에 그린 그림과 레이어마다의 값 (../../formal_soma_vs_J_2026-12-19/)  ④ sj_V1 의 비교 표  ⑤ 논의 페이지
set -u
GPU="${1:-3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=/home/taehoon/DefSeg_AM
PY="$REPO/venv/bin/python"
SEG=DefSeg_AM.experiments.segmentation
RUN=vitb14_reg_dpt_dual_sz1036_10cls_sjV1-J-soma-s42
LOG="$REPO/logs/sj_V1/after_formal_2026-12-19.log"
cd /home/taehoon || exit 1
export PYTHONPATH=/home/taehoon
if [ ! -f "$REPO/checkpoints/$RUN/cv/f0/last.pt" ]; then echo "FATAL: $RUN 의 last.pt 가 없다 — 학습이 끝나지 않았다" >&2; exit 1; fi
if [ ! -f "$REPO/experiments/segmentation/sj_V1_soma/figures/$RUN/v6/cv/f0/val-f0-hbnu_native_last/metrics.json" ]; then
  echo "[after] 채점 결과가 없다 — 채점부터 한다"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -B -m $SEG.sj_V1_soma.inference.evaluate --run-name "$RUN" --fold f0 --img-size 1036 >> "$LOG" 2>&1 || { echo "FAILED: 채점"; exit 1; }
fi
echo "[after $(date '+%T')] ① 재현율 보고서"
CUDA_VISIBLE_DEVICES=$GPU "$PY" -B -m $SEG.sj_V2_imbalance.inference.recall_report --run-name "$RUN" --fold f0 --img-size 1036 --taus -1.5 -1 -0.5 0 0.25 0.5 0.75 1 >> "$LOG" 2>&1 \
  && echo "  끝" || echo "  FAILED: 재현율 보고서 (로그 $LOG)"
echo "[after $(date '+%T')] ② 기준선 J 와의 비교"
"$PY" -B "$HERE/formal_vs_J.py" > "$HERE/formal_vs_J.stdout.txt" 2>&1 && echo "  끝 → $HERE/formal_vs_J.md" || { echo "  FAILED: formal_vs_J.py"; tail -5 "$HERE/formal_vs_J.stdout.txt"; }
rm -f "$HERE/formal_vs_J.stdout.txt"
echo "[after $(date '+%T')] ③ 예측 그림 · 레이어마다의 값"
CUDA_VISIBLE_DEVICES=$GPU "$PY" -B "$HERE/../../formal_soma_vs_J_2026-12-19/code/formal_panels.py" >> "$LOG" 2>&1 \
  && echo "  끝" || echo "  FAILED: formal_panels.py (로그 $LOG)"
echo "[after $(date '+%T')] ④ sj_V1 의 비교 표"
CUDA_VISIBLE_DEVICES="" "$PY" -B -m $SEG.sj_V1_soma.scripts.compare_runs --img-size 1036 >> "$LOG" 2>&1 && echo "  끝" || echo "  FAILED: compare_runs"
echo "[after $(date '+%T')] ⑤ 논의 페이지"
CUDA_VISIBLE_DEVICES="" "$PY" -B "$REPO/experiments/segmentation/sj_discussion_page/build_page.py" | tail -n 1
echo "[after $(date '+%T')] 끝"
