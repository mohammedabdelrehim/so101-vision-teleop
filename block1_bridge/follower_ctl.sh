#!/usr/bin/env bash
# Jetson: start/stop the SO-101 follower in the background, tracked by PID file (survives SSH drops).
#   bash block1_bridge/follower_ctl.sh start [follower args...]   e.g. start --dry-run
#   bash block1_bridge/follower_ctl.sh stop      # SIGTERM -> park to start pose, torque off
#   bash block1_bridge/follower_ctl.sh status

DIR=/home/mohammed/Projects/lerobot
PID=/tmp/so101_follower.pid
LOG=/tmp/so101_follower.log
running() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }
case "${1:-status}" in
  start)
    shift
    if running; then echo "already running (pid $(cat $PID))"; exit 1; fi
    cd "$DIR" || exit 1
    source block1_bridge/env_net.sh >/dev/null
    nohup python block1_bridge/so101_follower_node.py "$@" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    sleep 8
    grep -vE "Warning|warn\(" "$LOG" | head -6
    running && echo "running (pid $(cat $PID))" || echo "NOT running - see $LOG"
    ;;
  stop)
    if ! running; then echo "not running"; exit 0; fi
    kill -TERM "$(cat "$PID")"
    for _ in $(seq 1 40); do running || break; sleep 0.5; done
    running && echo "still running after 20 s (pid $(cat $PID))" || { echo "stopped"; rm -f "$PID"; }
    grep -vE "Warning|warn\(" "$LOG" | tail -3
    ;;
  status)
    running && echo "running (pid $(cat $PID))" || echo "not running"
    grep -vE "Warning|warn\(" "$LOG" 2>/dev/null | tail -4
    ;;
esac
