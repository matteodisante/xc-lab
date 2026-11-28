#!/bin/bash
# Run a command and kill it (with its children) when their total RSS exceeds a limit.
# Usage: common/memguard.sh <limit_GB> <command...>
# Why: the Mac has 8.6 GB and freezes when a run takes it all; a killed run is resumable, a frozen Mac is not.
limit_kb=$(awk "BEGIN{print int($1*1024*1024)}"); shift
"$@" &
pid=$!
tree() { local p=$1; echo "$p"; for c in $(pgrep -P "$p"); do tree "$c"; done; }
while kill -0 "$pid" 2>/dev/null; do
  rss=0
  for p in $(tree "$pid"); do r=$(ps -o rss= -p "$p" 2>/dev/null); rss=$((rss + ${r:-0})); done
  if [ "$rss" -gt "$limit_kb" ]; then
    echo "memguard: RSS $((rss/1024)) MB above limit, killing $pid" >&2
    for p in $(tree "$pid"); do kill -9 "$p" 2>/dev/null; done
    exit 137
  fi
  sleep 0.5
done
wait "$pid"
