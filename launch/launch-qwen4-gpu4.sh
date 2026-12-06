#!/bin/bash
# Qwen4-35B-A3B-FP8 single-GPU (GPU4) vLLM launch script
# usage: bash launch-qwen4-gpu4.sh up|down|stop|status|logs
# standalone docker run; does NOT touch qwen38-hq-gpu4 (kept as rollback anchor)
#
# Config shim needed: /mnt/nvme-model/hq-models/Qwen4-35B-A3B-FP8-Exp
#   (config.json: architectures=Qwen4ExpForConditionalGeneration, text_config.model_type=qwen4_exp_text)
# SM80 patch: /mnt/data/hq-170hx/prod/qwen4-sm80/mamba_hybrid.py (mounted)
set -u
IMG=localhost/vllm-sm80-engram-direct:782
NAME=qwen4-vllm-gpu4
PORT=5804
GPU_ID=4
MODEL_DIR=/app/models
MODEL=Qwen4-35B-A3B-FP8-Exp
SERVED_NAME=qwen4-35b
SHM=20g
SM80_PATCH=/mnt/data/hq-170hx/prod/qwen4-sm80/mamba_hybrid.py
CHAT_TPL=/mnt/nvme-model/hq-models/qwen4-chat-template.jinja
PATCHDIR=/mnt/data/hq-170hx/prod/dflash2-canary/patch

start() {
  # GPU4 生产独占：确保功率帽 200W（矿工 loop 曾把 GPU4 设 180W，1204 已从矿工循环摘除）
  docker run --rm --privileged --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 \
    nvidia-smi -i "$GPU_ID" -pl 200 >/dev/null 2>&1 || echo "[start] WARN: 设置 200W 失败(需特权容器)，当前功率帽见 status"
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
    -e VLLM_LOGGING_LEVEL=INFO \
    "$IMG" \
      /app/models/${MODEL} \
      --host=0.0.0.0 --port="$PORT" \
      --served-model-name="$SERVED_NAME" \
      --trust-remote-code \
      --tensor-parallel-size=1 \
      --gpu-memory-utilization=0.95 \
      --max-model-len=800000 \
      --chat-template=/qwen4-chat-template.jinja \
      --disable-custom-all-reduce \
      --speculative-config '{"method":"dflash","model":"/app/models/Qwen4-35B-A3B-Dflash2-FP8","num_speculative_tokens":3}' \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      --enable-prompt-tokens-details \
      --compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY"}'
  echo "[start] $NAME launched on GPU$GPU_ID :$PORT (model=$MODEL)"
}

case "${1:-up}" in
  up) start ;;
  down) docker rm -f "$NAME" 2>/dev/null; echo "[down] $NAME removed" ;;
  stop) docker stop "$NAME" 2>/dev/null; echo "[stop] $NAME stopped" ;;
  status)
    docker ps --filter "name=$NAME" --format "{{.Names}} {{.Status}} {{.Ports}}"
    curl -s -o /dev/null -w "health=%{http_code}\n" -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null || true
    curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | head -c 300; echo
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i "$GPU_ID"
    ;;
  logs) docker logs --tail 50 "$NAME" 2>&1 ;;
  *) echo "usage: $0 up|down|stop|status|logs"; exit 1 ;;
esac
