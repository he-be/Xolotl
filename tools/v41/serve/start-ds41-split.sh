#!/bin/bash
# llama-swap cmd for DS4.1-1214 IQ3_XXS with the PC (gazebo, RTX 5080) taking layers 27-39 (2026-12-16):
#   start-ds41-split.sh WORKER_CONFIG ONE_CONFIG PORT
# 1. waits for the previous engine to exit (as start-ds41-llamaswap.sh).
# 2. asks the PC over ssh (5GbE, 10.0.0.2) whether it is free (ds41-split-parent.ps1 -Mode check: the 5080 unused,
#    no ComfyUI / PC llama-swap model, free RAM).  If not (or the PC does not answer): the one-box serve of ONE_CONFIG
#    (exec start-ds41-llamaswap.sh), the same model on llm-server alone.
# 3. else the split: this machine's worker (layers 0-26, STRATA_SPLIT_NET_FRONT, run_ds41_worker.py WORKER_CONFIG) and,
#    over one ssh session, the PC's master (-Mode run: serve_ds41.py, DSpark, the head, layers 27-39, vision) whose
#    127.0.0.1:8156 is forwarded to this machine's 127.0.0.1:PORT, where llama-swap talks to it.
# 4. when either side ends (the PC gives the card back to ComfyUI / its llama-swap, a crash, the link): both are stopped
#    and this process turns into the one-box serve for the rest of its life (in-flight requests fail; llama-swap keeps
#    the same process).  SIGTERM from llama-swap stops both sides and exits.
# Log: /root/ds41-split/split.log (the worker's engine log is the WORKER_CONFIG's "log").
set -u
W=$1; ONE=$2; P=$3
D=$(cd "$(dirname "$0")/../../.." && pwd)
PC=${DS41_SPLIT_PC:-masah@10.0.0.2}
PS1='C:\LLM\xolotl-1216-win\tools\v41\serve\ds41-split-parent.ps1'
PSRUN="powershell -NoProfile -ExecutionPolicy Bypass -File $PS1"
PCPORT=${DS41_SPLIT_PCPORT:-8156}
L=${DS41_SPLIT_LOG:-/root/ds41-split/split.log}
mkdir -p "$(dirname "$L")"
log() { echo "$(date '+%F %T') [$$] $*" >> "$L"; }
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$PC")

for i in $(seq 1 240); do pgrep -x strata >/dev/null || pgrep -x ds41_generate >/dev/null || break; sleep 0.5; done

one() { log "one-box serve on $P ($1)"; exec "$D/tools/v41/serve/start-ds41-llamaswap.sh" "$ONE" "$P"; }

out=$(timeout 40 "${SSH[@]}" "$PSRUN -Mode check" 2>&1)
case "$out" in *"[check] free:"*) log "PC: ${out//$'\n'/ | }" ;; *) one "PC not free: ${out//$'\n'/ | }" ;; esac

wpid=; spid=
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
cleanup() {
    alive "$spid" && kill "$spid" 2>/dev/null
    timeout 90 "${SSH[@]}" "$PSRUN -Mode stop" >> "$L" 2>&1
    # the worker exits on the master's disconnect; else TERM, then KILL
    for i in $(seq 1 60); do alive "$wpid" || break; sleep 1; done
    alive "$wpid" && { log "worker $wpid still up: TERM"; kill "$wpid"; }
    for i in $(seq 1 30); do alive "$wpid" || break; sleep 1; done
    alive "$wpid" && { log "worker $wpid: KILL"; kill -9 "$wpid"; }
    wait 2>/dev/null
}
trap 'log "SIGTERM: stopping the split"; cleanup; log "stopped"; exit 0' TERM INT

python3 "$D/tools/v41/serve/run_ds41_worker.py" "$W" &
wpid=$!
"${SSH[@]}" -o ExitOnForwardFailure=yes -L "127.0.0.1:$P:127.0.0.1:$PCPORT" "$PSRUN -Mode run" >> "$L" 2>&1 &
spid=$!
log "split: worker pid $wpid, PC master over ssh pid $spid, port $P -> PC $PCPORT"
wait -n "$wpid" "$spid"
log "split ended: worker $(alive "$wpid" && echo up || echo gone), ssh $(alive "$spid" && echo up || echo gone)"
cleanup
trap - TERM INT
for i in $(seq 1 120); do pgrep -x ds41_generate >/dev/null || break; sleep 0.5; done
one "after the split ended"
