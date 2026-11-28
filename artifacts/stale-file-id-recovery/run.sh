#!/bin/bash
# Model-free real-client stale Files-API id recovery scenario.
#
#   ./run.sh installed|checkout <out-dir>
#
# Phase A uploads two images through the shipped DSH adapter and gets the
# forced capacity refusal. The Runtime is then stopped and started again, which
# empties its process-local Files store while the client's durable upload index
# still holds both file ids. Phase B reuses that index, so the resumed request
# carries two stale ids and shows how the client's bounded stale-id retry behaves.
set -euo pipefail
MODE=${1:?installed|checkout}
OUT=${2:?output directory}
cd /Volumes/SDXC-512/ds41f-mlx
PYTHON=/Volumes/SDXC-512/ds41f-1017/bin/python
DSH_NODE="/Applications/DeepSeek Harness.app/Contents/MacOS/DeepSeek Harness"
CHECKPOINT=/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
PORT=18621
HARNESS=artifacts/deployed-client-verification/harness/server.py
DRIVE=artifacts/stale-file-id-recovery/drive.mjs
INDEX=$OUT/upload-index.json
mkdir -p "$OUT"
rm -f "$INDEX"

start_server() {
  local phase=$1
  if [ "$MODE" = checkout ]; then
    DS41F_CHECKPOINT=$CHECKPOINT $PYTHON "$HARNESS" --checkout "$PWD" --port "$PORT" \
      --log "$OUT/server-requests-$phase.jsonl" --force-capacity \
      > "$OUT/server-$phase.log" 2>&1 &
  else
    DS41F_CHECKPOINT=$CHECKPOINT $PYTHON "$HARNESS" --port "$PORT" \
      --log "$OUT/server-requests-$phase.jsonl" --force-capacity \
      > "$OUT/server-$phase.log" 2>&1 &
  fi
  SERVER=$!
  for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then return 0; fi
    sleep 0.5
  done
  echo "server did not become ready" >&2
  cat "$OUT/server-$phase.log" >&2
  exit 1
}

stop_server() {
  kill "$SERVER" 2>/dev/null || true
  wait "$SERVER" 2>/dev/null || true
  for _ in $(seq 1 100); do
    if ! lsof -nP -iTCP:$PORT -sTCP:LISTEN > /dev/null 2>&1; then return 0; fi
    sleep 0.2
  done
  echo "port $PORT still bound after stop" >&2
  exit 1
}

echo "== $MODE phase A: upload two images, then the forced capacity refusal"
start_server a
echo "server-a=$(pgrep -f "harness/server.py.*--port $PORT" | head -1)"
ELECTRON_RUN_AS_NODE=1 "$DSH_NODE" "$PWD/$DRIVE" "$PORT" "$INDEX" "$OUT/phase-a.json" || true
stop_server

echo "== $MODE phase B: restart emptied the Files store; resume with the durable index"
start_server b
echo "server-b=$(pgrep -f "harness/server.py.*--port $PORT" | head -1)"
ELECTRON_RUN_AS_NODE=1 "$DSH_NODE" "$PWD/$DRIVE" "$PORT" "$INDEX" "$OUT/phase-b.json" || true
stop_server
echo "== $MODE done"
