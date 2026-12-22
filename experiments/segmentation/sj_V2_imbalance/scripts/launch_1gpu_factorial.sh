#!/bin/bash
# 동시 방식의 2 × 2 실험을 GPU 4대에 한꺼번에 띄운다 — (얼린 백본 | SoMA) × (기준선의 손실 | 고른 손실). 실행 하나 = GPU 한 대 × 4 장 × 10,000 step.
# 얼린 백본의 실행은 약 2시간이면 끝나므로 그 GPU 에는 실행을 더 잇는다 (GPU 1: 둘째 손실 후보 → 고른 손실의 seed 43, GPU 2: 대조군의 seed 43).
#
#   bash launch_1gpu_factorial.sh <고른 손실> <둘째 후보>        손실 = tversky | lovasz
#   예:  bash launch_1gpu_factorial.sh tversky lovasz
#
# **모든 실행은 사람 GT 만 학습한다** (기존 GT 103 + HBNU 156 장, fold 0 — 생성 데이터 · DSCNN 예측 없음). 일곱 실행. GPU 0 · 3 은 약 5시간 40분 (SoMA), GPU 1 은 약 6시간 20분 (얼린 백본 셋), GPU 2 는 약 4시간 15분 (얼린 백본 둘).
# 띄운 뒤에는 이 터미널과 무관하게 돈다 (setsid nohup). 진행: logs/sj_V2/chain_gpu<N>_<날짜>.log · 논의 페이지의 "밤사이 띄운 실행".
# 멈추려면: pkill -f run_chain_1gpu.sh ; pkill -f sj_V2_imbalance.training.train     (이 스크립트가 띄운 것만 그 이름이다)
set -eu
CH="${1:?고른 손실 (tversky | lovasz)}"; RU="${2:?둘째 후보 (tversky | lovasz)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=/home/taehoon/DefSeg_AM
PAGE="$REPO/experiments/segmentation/sj_discussion_page"
LOGDIR="$REPO/logs/sj_V2"; mkdir -p "$LOGDIR"
D=$(date +%F)
tag()  { case "$1" in tversky) echo "w10-tv0.7";; lovasz) echo "w10-lov";; *) echo "unknown loss $1" >&2; exit 1;; esac; }
larg() { case "$1" in tversky) echo "--loss ce+tversky --tversky-fn 0.7 --tversky-fp 0.3";; lovasz) echo "--loss ce+lovasz";; esac; }
lname() { case "$1" in tversky) echo "CE + Tversky (FP 0.3 · FN 0.7)";; lovasz) echo "CE + Lovász (1 : 1)";; esac; }
CT=$(tag "$CH"); RT=$(tag "$RU"); CA=$(larg "$CH"); RA=$(larg "$RU")

if pgrep -f "run_chain_1gpu.sh" > /dev/null; then echo "FATAL: run_chain_1gpu.sh 가 이미 돌고 있다" >&2; exit 1; fi

"$REPO/venv/bin/python" - "$PAGE/launch_plan.json" "$CT" "$RT" "$(lname "$CH")" "$(lname "$RU")" <<'PYEOF'
import json, sys
from datetime import datetime
out, ct, rt, cn, rn = sys.argv[1:6]
base = "가중 CE (가중치 상한 10) — 기준선의 손실"
runs = [
 dict(variant="J-1gpu-frozen-w10", seed=42, gpu=2, order=1, role="control", factorial=True, label="대조군 — 얼린 백본 · 기준선의 손실", short="얼림 · 기준선 손실", backbone="얼림", loss=base),
 dict(variant=f"J-1gpu-frozen-{ct}", seed=42, gpu=1, order=1, role="loss", factorial=True, label="얼린 백본 · 고른 손실", short="얼림 · 고른 손실", backbone="얼림", loss=cn),
 dict(variant="J-1gpu-soma-w10", seed=42, gpu=0, order=1, role="soma", factorial=True, label="SoMA · 기준선의 손실", short="SoMA · 기준선 손실", backbone="SoMA (block 3–11 · rank 16 · fp32 · AWD 없음)", loss=base),
 dict(variant=f"J-1gpu-soma-{ct}", seed=42, gpu=3, order=1, role="soma+loss", factorial=True, label="SoMA · 고른 손실", short="SoMA · 고른 손실", backbone="SoMA (block 3–11 · rank 16 · fp32 · AWD 없음)", loss=cn),
 dict(variant=f"J-1gpu-frozen-{rt}", seed=42, gpu=1, order=2, role="loss2", factorial=False, label="얼린 백본 · 둘째 손실 후보", short="얼림 · 둘째 손실", backbone="얼림", loss=rn),
 dict(variant="J-1gpu-frozen-w10", seed=43, gpu=2, order=2, role="control_s43", factorial=False, label="대조군을 seed 43 으로 (흔들림의 크기)", short="얼림 · 기준선 손실 · seed 43", backbone="얼림", loss=base),
 dict(variant=f"J-1gpu-frozen-{ct}", seed=43, gpu=1, order=3, role="loss_s43", factorial=False, label="얼린 백본 · 고른 손실을 seed 43 으로", short="얼림 · 고른 손실 · seed 43", backbone="얼림", loss=cn),
]
plan = dict(started=datetime.now().strftime("%Y-%m-%d %H:%M") + " KST",
            protocol="실행 하나 = GPU 한 대 × 4 장 × 10,000 step (동시 방식 — 정식 조건은 GPU 4대 × 4 장). 기존 GT 103 + HBNU 156 장을 학습하고 (사람 GT 만), "
                     "본 적 없는 HBNU 43 장 · 기존 GT 22 장에서 채점한다. 얼린 백본의 실행은 하나에 약 2시간 (같은 GPU 에서 차례로), SoMA 의 실행은 약 5시간 40분.",
            chosen_loss=cn, runner_up=rn, runs=runs)
json.dump(plan, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("plan →", out)
PYEOF

chain() {  # $1 = GPU, 나머지 = spec
  local gpu="$1"; shift
  setsid nohup bash "$HERE/run_chain_1gpu.sh" "$gpu" "$@" > "$LOGDIR/chain_gpu${gpu}_${D}.log" 2>&1 < /dev/null &
  echo "GPU $gpu: pid $!  $*"
}
chain 3 "J-1gpu-soma-${CT}|--soma ${CA}"
chain 0 "J-1gpu-soma-w10|--soma --loss ce"
chain 1 "J-1gpu-frozen-${CT}|${CA}" "J-1gpu-frozen-${RT}|${RA}" "J-1gpu-frozen-${CT}|${CA} --seed 43"
chain 2 "J-1gpu-frozen-w10|--loss ce" "J-1gpu-frozen-w10|--loss ce --seed 43"
mkdir -p "$PAGE/.run"
setsid nohup bash "$PAGE/watch_rebuild.sh" 10 14 > "$PAGE/.run/watch.log" 2>&1 < /dev/null &
echo "페이지를 10분마다 다시 만든다: pid $!"
