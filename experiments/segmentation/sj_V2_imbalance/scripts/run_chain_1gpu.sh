#!/bin/bash
# GPU 한 대에서 실행을 차례로 돈다 — 실행마다 학습 → 채점 (HBNU 43 · 기존 GT 22, 본 적 없는 레이어) → 재현율 보고서 (τ 훑기) → 비교 표 → 논의 페이지 다시 만들기.
#
# 왜 있나: 풀런의 정식 조건은 GPU 4대 × 4 장이라 한 번에 한 실행만 돈다. 여러 실행을 **동시에** 돌리려고 GPU 마다 이 스크립트를 하나씩 띄운다
# (실행 하나 = GPU 한 대 × 배치 4 × 10,000 step — 꼬리표의 `1gpu`). 유효 배치가 4 라 정식 조건 (16) 의 실행 · 기준선 J 의 0.218 / 0.471 과는
# 바로 견줄 수 없다 — 같은 조건의 대조군 (`J-1gpu-frozen-w10`) 과 견준다.
#
# 사용 (호스트, compose 가 아니다 — 컨테이너 하나가 GPU 한 대씩 넷을 동시에 띄우는 구성이 없어서):
#   setsid nohup bash run_chain_1gpu.sh <GPU 번호> "<꼬리표>|<sj_V2 학습 인자>" ["<꼬리표>|<인자>" …] > <로그> 2>&1 &
#   예:  run_chain_1gpu.sh 3 "J-1gpu-soma-w10-tv0.7|--soma --loss ce+tversky"
# 환경변수: SEED (기본 42) · CHAIN_EXTRA (모든 학습에 붙는 인자 — 스모크의 `--quick`) · CHAIN_IMG (run 이름 · 채점의 크기, 기본 1036 — `--quick` 은 224) · CHAIN_TAUS · CHAIN_MAX_LAYERS (스모크용) · CHAIN_NO_PAGE=1
# 끝난 실행 (result.json 이 있다) 의 학습은 건너뛰고 채점부터 다시 한다. 모든 실행은 **사람 GT 만** 학습한다 (기존 GT 103 + HBNU 156 장, fold 0).
set -u
GPU="$1"; shift
REPO=/home/taehoon/DefSeg_AM
PARENT=$(dirname "$REPO")
PY="$REPO/venv/bin/python"
SEED="${SEED:-42}"
TAUS="${CHAIN_TAUS:--1.5 -1 -0.5 0 0.25 0.5 0.75 1}"
EXTRA="${CHAIN_EXTRA:-}"
IMG="${CHAIN_IMG:-1036}"
LOGDIR="$REPO/logs/sj_V2"
SEG=DefSeg_AM.experiments.segmentation
mkdir -p "$LOGDIR"
cd "$PARENT" || exit 1
export PYTHONPATH="$PARENT" CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
stamp() { date '+%F %T'; }
maxl=""; [ -n "${CHAIN_MAX_LAYERS:-}" ] && maxl="--max-layers ${CHAIN_MAX_LAYERS}"

for spec in "$@"; do
  variant="${spec%%|*}"; targs="${spec#*|}"
  # run 이름의 seed 는 spec 의 `--seed N` 이 있으면 그것, 없으면 $SEED
  seed="$SEED"; case "$targs" in *"--seed "*) seed=$(echo "$targs" | sed -E 's/.*--seed ([0-9]+).*/\1/');; *) targs="$targs --seed $SEED";; esac
  run="vitb14_reg_dpt_dual_sz${IMG}_10cls_sjV2-${variant}-s${seed}"
  fig="$REPO/experiments/segmentation/sj_V2_imbalance/figures/$run/v6/cv/f0"
  log="$LOGDIR/${variant}-s${seed}_$(date +%F).log"
  echo "[chain gpu$GPU $(stamp)] ── $run"
  if [ -f "$fig/result.json" ]; then
    echo "[chain gpu$GPU $(stamp)] 학습은 끝나 있다 — 건너뛴다"
  else
    echo "[chain gpu$GPU $(stamp)] 학습 시작 → $log"
    # shellcheck disable=SC2086
    "$PY" -B -m $SEG.sj_V2_imbalance.training.train --data joint --fold f0 --variant "$variant" $targs $EXTRA >> "$log" 2>&1
    rc=$?
    echo "[chain gpu$GPU $(stamp)] 학습 끝 (exit $rc)"
    if [ $rc -ne 0 ] || [ ! -f "$fig/result.json" ]; then
      echo "[chain gpu$GPU $(stamp)] FAILED: $run — 채점을 건너뛰고 다음 실행으로 간다"; tail -5 "$log"
      continue
    fi
  fi
  # shellcheck disable=SC2086
  "$PY" -B -m $SEG.sj_V1_soma.inference.evaluate --run-name "$run" --fold f0 --img-size "$IMG" $maxl >> "$log" 2>&1 \
    && echo "[chain gpu$GPU $(stamp)] 채점 끝" || echo "[chain gpu$GPU $(stamp)] FAILED: 채점 ($run)"
  # shellcheck disable=SC2086
  "$PY" -B -m $SEG.sj_V2_imbalance.inference.recall_report --run-name "$run" --fold f0 --img-size "$IMG" --taus $TAUS $maxl >> "$log" 2>&1 \
    && echo "[chain gpu$GPU $(stamp)] 재현율 보고서 끝" || echo "[chain gpu$GPU $(stamp)] FAILED: 재현율 보고서 ($run)"
  # 비교 표와 페이지 — 여러 GPU 의 chain 이 함께 쓰므로 잠금을 건다 (GPU 를 쓰지 않는다)
  (
    flock 9
    CUDA_VISIBLE_DEVICES="" "$PY" -B -m $SEG.sj_V2_imbalance.scripts.compare_runs --img-size "$IMG" > "$LOGDIR/compare_latest.log" 2>&1 || echo "[chain gpu$GPU $(stamp)] FAILED: 비교 표"
    if [ -z "${CHAIN_NO_PAGE:-}" ] && [ -f "$REPO/experiments/segmentation/sj_discussion_page/build_page.py" ]; then
      CUDA_VISIBLE_DEVICES="" "$PY" -B "$REPO/experiments/segmentation/sj_discussion_page/build_page.py" > "$LOGDIR/page_latest.log" 2>&1 || echo "[chain gpu$GPU $(stamp)] FAILED: 페이지"
    fi
  ) 9> "$LOGDIR/.chain.lock"
  echo "[chain gpu$GPU $(stamp)] 끝: $run"
done
echo "[chain gpu$GPU $(stamp)] CHAIN DONE"
