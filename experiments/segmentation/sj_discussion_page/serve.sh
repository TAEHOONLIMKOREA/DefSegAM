#!/bin/bash
# 논의 페이지를 포트로 연다 — `site/` 폴더 하나만 내보낸다 (저장소의 다른 파일은 보이지 않는다).
#   bash serve.sh start | stop | status        (기본 포트 55320 — PORT=… 로 바꾼다. BIND=127.0.0.1 이면 이 컴퓨터에서만 열린다)
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-55320}"; BIND="${BIND:-0.0.0.0}"
RUN_DIR="$HERE/.run"; PIDF="$RUN_DIR/server.pid"; LOG="$RUN_DIR/server.log"
mkdir -p "$RUN_DIR"
alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
case "${1:-status}" in
  start)
    if alive; then echo "이미 떠 있다 (pid $(cat "$PIDF"), 포트 $PORT)"; exit 0; fi
    [ -f "$HERE/site/index.html" ] || { echo "site/index.html 이 없다 — 먼저 build_page.py 를 돌린다" >&2; exit 1; }
    setsid nohup python3 -m http.server "$PORT" --bind "$BIND" --directory "$HERE/site" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"; sleep 1
    if alive; then echo "열었다: http://$(hostname -I | awk '{print $1}'):$PORT/  (pid $(cat "$PIDF"))"; else echo "뜨지 않았다 — $LOG" >&2; cat "$LOG" >&2; exit 1; fi ;;
  stop)
    if alive; then kill "$(cat "$PIDF")" && echo "닫았다 (pid $(cat "$PIDF"))"; else echo "떠 있지 않다"; fi; rm -f "$PIDF" ;;
  status)
    if alive; then echo "떠 있다: http://$(hostname -I | awk '{print $1}'):$PORT/  (pid $(cat "$PIDF"))"; else echo "떠 있지 않다"; fi ;;
  *) echo "사용: bash serve.sh start | stop | status" >&2; exit 1 ;;
esac
