#!/bin/bash
# llama-swap cmd for the IQ1_M serve with the shadow upgrade layer (2026-12-01): CONFIG PORT.
# 1. makes sure the engine-side bridge runs (ds41_remote_tcp --engine-side --persist --listen 5041, segment ds41_remote_pc).
#    It is started once, detached (setsid), and outlives the serve: the PC helper stays connected across model swaps and
#    reconnects by itself after a PC restart / helper restart.  Log: $DS41_SHADOW_LOG (default /root/ds41-shadow/bridge.log).
# 2. execs the production start script (/root/xolotl-1215/.../start-ds41-llamaswap.sh), which waits for the previous engine
#    to exit and runs serve_ds41.py with CONFIG (a json whose env has STRATA_DS41_REMOTE=ds41_remote_pc + _SHADOW=1 and the
#    1215 build).  Without the PC (helper down, parked, link gone) the engine computes everything itself: the output is the
#    production one bit for bit.
# The bridge waits on the shared segment by spinning only within 50 ms of the last request and naps 200 us otherwise.
# Stop the bridge (only when no serve uses it): tmux-less, by PID: pgrep -x ds41_remote_tcp, check its args, kill PID.
C=$1; P=$2
B=/root/xolotl-1215/build-xolotl-1215/ds41_remote_tcp
L=${DS41_SHADOW_LOG:-/root/ds41-shadow/bridge.log}
mkdir -p "$(dirname "$L")"
if ! pgrep -x ds41_remote_tcp >/dev/null; then
  echo "$(date -u) start-ds41-shadow: starting the engine-side bridge" >> "$L"
  setsid nohup "$B" --engine-side --persist --listen 5041 --name ds41_remote_pc >> "$L" 2>&1 < /dev/null &
  for i in $(seq 1 20); do [ -e /dev/shm/ds41_remote_pc ] && break; sleep 0.25; done
fi
exec /root/xolotl-1215/tools/v41/serve/start-ds41-llamaswap.sh "$C" "$P"
