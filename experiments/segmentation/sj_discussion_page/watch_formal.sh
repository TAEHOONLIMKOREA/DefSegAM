#!/bin/bash
# 정식 조건의 실행 (compose 프로젝트 defseg-sj-v1) 이 도는 동안 페이지를 10분마다 다시 만든다 — "정식 조건" 절의 상태 줄과 검증 곡선이 바뀐다. GPU 를 쓰지 않는다.
#   setsid nohup bash watch_formal.sh [분, 기본 10] > .run/watch_formal.log 2>&1 &
# 컨테이너가 끝나면 한 번 더 만들고 끝난다 (최대 9시간).
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="$REPO/venv/bin/python"
EVERY="${1:-10}"
C=defseg-sj-v1-defseg-am-sj-v1-1
END=$(( $(date +%s) + 9 * 3600 ))
mkdir -p "$HERE/.run"; echo $$ > "$HERE/.run/watch_formal.pid"
while docker ps --format '{{.Names}}' | grep -qx "$C" && [ "$(date +%s)" -lt "$END" ]; do
  CUDA_VISIBLE_DEVICES="" "$PY" -B "$HERE/build_page.py" | tail -n 1
  sleep $(( EVERY * 60 ))
done
CUDA_VISIBLE_DEVICES="" "$PY" -B "$HERE/build_page.py" | tail -n 1
echo "[watch_formal $(date '+%F %T')] 끝"
rm -f "$HERE/.run/watch_formal.pid"
