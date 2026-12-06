#!/bin/bash
# DFlash2 canary on GPU5 :5805 — target Qwen4 + DFlash2 draft (replaces MTP)
# target/model.py + config.py are bind-mounted patched copies (read-only).
# usage: bash launch-dflash2-canary.sh up|down|stop|status|logs
# env:   MAXLEN (default 262144), NSPEC (default 8), UTIL (default 0.92),
#        AUX_SHIFT (default 0; -1 = capture entry stream one layer earlier)
set -u
IMG=localhost/vllm-sm80-engram-direct:782
NAME=qwen4-dflash2-canary-gpu5
PORT=5807
GPU_ID=5
MODEL=Qwen4-35B-A3B-FP8-Exp
DRAFT=Qwen4-35B-A3B-Dflash2-FP8
SERVED_NAME=qwen4-35b
SHM=20g
SM80_PATCH=/mnt/data/hq-170hx/prod/qwen4-sm80/mamba_hybrid.py
CHAT_TPL=/mnt/nvme-model/hq-models/qwen4-chat-template.jinja
PATCHDIR=/mnt/data/hq-170hx/prod/dflash2-canary/patch
MAXLEN=${MAXLEN:-262144}
NSPEC=${NSPEC:-8}
UTIL=${UTIL:-0.92}
METHOD=${METHOD:-dflash}
if [ "$METHOD" = "dflash" ]; then
  SPEC_ARG="{\"method\":\"dflash\",\"model\":\"/app/models/${DRAFT}\",\"num_speculative_tokens\":${NSPEC}}"
else
  SPEC_ARG="{\"method\":\"${METHOD}\",\"num_speculative_tokens\":${NSPEC}}"
fi

start() {
  docker run --rm --privileged --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 \
    nvidia-smi -i "$GPU_ID" -pl 200 >/dev/null 2>&1 || echo "[start] WARN: set 200W failed"
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" \
    --gpus "device=$GPU_ID" \
    --shm-size "$SHM" \
    -p "${PORT}:${PORT}" \
    -v /mnt/nvme-model/hq-models:/app/models \
    -v "$SM80_PATCH":/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:ro \
    -v "$CHAT_TPL":/qwen4-chat-template.jinja:ro \
    -v "$PATCHDIR/model.py":/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/nvidia/model.py:ro \
    -v "$PATCHDIR/config.py":/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/config.py:ro \
    -v "$PATCHDIR/qwen3_dflash2.py":/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash2.py:ro \
    -e Q4_DFLASH_AUX_SHIFT="${AUX_SHIFT:-0}" \
    ${EXTRA_ENV:-} \
    -e VLLM_LOGGING_LEVEL=INFO \
    "$IMG" \
      /app/models/${MODEL} \
      --host=0.0.0.0 --port="$PORT" \
      --served-model-name="$SERVED_NAME" \
      --trust-remote-code \
      --tensor-parallel-size=1 \
      --gpu-memory-utilization="$UTIL" \
      --max-model-len="$MAXLEN" \
      --chat-template=/qwen4-chat-template.jinja \
      --language-model-only \
      --disable-custom-all-reduce \
      --speculative-config "$SPEC_ARG" \
      ${EXTRA_ARGS:-} \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      --compilation-config "{\"mode\":\"VLLM_COMPILE\",\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}"
  echo "[start] $NAME on GPU$GPU_ID :$PORT (draft=$DRAFT nspec=$NSPEC maxlen=$MAXLEN util=$UTIL, patched target)"
}

case "${1:-up}" in
  up) start ;;
  down) docker rm -f "$NAME" 2>/dev/null; echo "[down] $NAME removed" ;;
  stop) docker stop "$NAME" 2>/dev/null; echo "[stop] $NAME stopped" ;;
  status)
    docker ps --filter "name=$NAME" --format "{{.Names}} {{.Status}} {{.Ports}}"
    curl -s -o /dev/null -w "health=%{http_code}\n" -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null || true
    nvidia-smi --query-gpu=index,memory.used,power.draw --format=csv,noheader -i "$GPU_ID"
    ;;
  logs) docker logs --tail 80 "$NAME" 2>&1 ;;
  *) echo "usage: $0 up|down|stop|status|logs"; exit 1 ;;
esac
