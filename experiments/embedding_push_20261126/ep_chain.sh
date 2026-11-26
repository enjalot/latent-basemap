#!/bin/bash
# Sequential GPU queue for the campaign (one GPU job at a time; each step takes the lease itself and
# arms its own 3x-forecast watchdog at acquisition). Stops at the first failing step.
# Usage (under systemd-run via ep_run_chain): ep_chain.sh <wait-for-unit|-> step1 step2 ...
#   step = module[:args]   e.g. e4_embed:--arms,fw120
set -uo pipefail
ROOT=/data2/latent-basemap-research/embedding-push-20261126
PY=/home/enjalot/code/latent-basemap/.venv/bin/python
WAIT="$1"; shift
if [ "$WAIT" != "-" ]; then
  while systemctl --user is-active --quiet "$WAIT"; do sleep 30; done
  echo "$(date -u +%T) [chain] $WAIT finished: $(systemctl --user show "$WAIT" -p Result --value 2>/dev/null)"
fi
for step in "$@"; do
  mod="${step%%:*}"; args=""
  [[ "$step" == *:* ]] && args="${step#*:}" && args="${args//,/ }"
  tag="${mod}${args:+_${args// /_}}"; tag="${tag//--/}"
  echo "$(date -u +%T) [chain] start $mod $args -> logs/chain-$tag.log"
  cd /home/enjalot/code/latent-basemap
  $PY -m experiments.embedding_push_20261126.$mod $args >> "$ROOT/logs/chain-$tag.log" 2>&1
  rc=$?
  echo "$(date -u +%T) [chain] end $mod rc=$rc"
  if [ $rc -ne 0 ]; then echo "$(date -u +%T) [chain] STOP: $mod failed"; exit $rc; fi
done
echo "$(date -u +%T) [chain] all steps done"
