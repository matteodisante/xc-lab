#!/bin/bash
# Run a command and kill it (with its children) when their total RSS exceeds a limit,
# or when the swap in use exceeds MEMGUARD_SWAP_GB (default 15).
# Usage: common/memguard.sh <limit_GB> <command...>
# Why: the Mac has 8.6 GB and freezes when swap in use passes ~15 GB; going into swap below that is fine; a killed run is resumable, a frozen Mac is not.
limit_kb=$(awk "BEGIN{print int($1*1024*1024)}"); shift
swap_limit_mb=$(awk "BEGIN{print int(${MEMGUARD_SWAP_GB:-15}*1024)}")
swap_used_mb() { sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used") {gsub("M","",$(i+2)); print int($(i+2))}}'; }
"$@" &
pid=$!
tree() { local p=$1; echo "$p"; for c in $(pgrep -P "$p"); do tree "$c"; done; }
kill_all() { for p in $(tree "$pid"); do kill -9 "$p" 2>/dev/null; done; exit 137; }
while kill -0 "$pid" 2>/dev/null; do
  rss=0
  for p in $(tree "$pid"); do r=$(ps -o rss= -p "$p" 2>/dev/null); rss=$((rss + ${r:-0})); done
  if [ "$rss" -gt "$limit_kb" ]; then
    echo "memguard: RSS $((rss/1024)) MB above limit, killing $pid" >&2
    kill_all
  fi
  swap=$(swap_used_mb)
  if [ "${swap:-0}" -gt "$swap_limit_mb" ]; then
    echo "memguard: swap ${swap} MB above limit, killing $pid" >&2
    kill_all
  fi
  sleep 0.5
done
wait "$pid"
