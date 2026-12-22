#!/bin/bash
# 실행이 도는 동안 페이지를 주기적으로 다시 만든다 (진행 상황 표가 바뀐다). GPU 를 쓰지 않는다.
#   setsid nohup bash watch_rebuild.sh [분, 기본 10] [최대 시간, 기본 14] > .run/watch.log 2>&1 &
# launch_plan.json 의 실행이 모두 끝나면 (또는 최대 시간이 지나면) 한 번 더 만들고 끝난다.
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="$REPO/venv/bin/python"
EVERY="${1:-10}"; MAXH="${2:-14}"
END=$(( $(date +%s) + MAXH * 3600 ))
mkdir -p "$HERE/.run"; echo $$ > "$HERE/.run/watch.pid"
while :; do
  ( flock 9; CUDA_VISIBLE_DEVICES="" "$PY" -B "$HERE/build_page.py" ) 9> "$REPO/logs/sj_V2/.chain.lock"
  left=$("$PY" - "$HERE" "$REPO" <<'PYEOF'
import json, sys
from pathlib import Path
here, repo = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.loads((here / "launch_plan.json").read_text(encoding="utf-8")) if (here / "launch_plan.json").is_file() else {"runs": []}
fig = repo / "experiments/segmentation/sj_V2_imbalance/figures"
n = 0
for r in plan["runs"]:
    run = f"vitb14_reg_dpt_dual_sz1036_10cls_sjV2-{r['variant']}-s{r['seed']}"
    if not (fig / "recall_report" / f"{run}__f0" / "recall_report.json").is_file():
        n += 1
print(n)
PYEOF
)
  echo "[watch $(date '+%F %T')] 남은 실행 ${left}"
  if [ "${left:-1}" = "0" ] || [ "$(date +%s)" -ge "$END" ]; then break; fi
  sleep $(( EVERY * 60 ))
done
echo "[watch $(date '+%F %T')] 끝"
rm -f "$HERE/.run/watch.pid"
