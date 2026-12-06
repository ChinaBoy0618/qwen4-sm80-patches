---
base_model: RadixArk/Qwen4-35B-A3B-Dflash2
library_name: sglang
license: apache-2.0
pipeline_tag: text-generation
tags:
- speculative-decoding
- dflash2
- fp8
- qwen4
- sglang
tasks: []
---

# Qwen4-35B-A3B-Dflash2-FP8

High-precision **FP8 E4M3** quantized checkpoint of [**RadixArk/Qwen4-35B-A3B-Dflash2**](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) ([ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2)), built for high-speed speculative decoding of **Qwen4-35B-A3B-FP8** in SGLang (e.g., on a single RTX 4090 48GB via [sglang-Qwen4-35B-A3B-4090](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090)).

## Quantization Summary

- **Source Model**: `RadixArk/Qwen4-35B-A3B-Dflash2` (BF16, 790.3 MB, 81 tensors)
- **Quantized Format**: `compressed-tensors` Per-Channel MSE-Optimal FP8 E4M3 weights + dynamic per-token FP8 activations (`533.8 MB`, **-32.5%** VRAM)
- **BF16 Preserved Layers**: Sensitive `attention_conv.kernel_projection`, `mlp_conv.kernel_projection`, `candidate_selector` codebooks/projections, and RMSNorms stay in BF16
- **Layer-wise Accuracy**: Every quantized linear layer achieves **cosine similarity = 0.99966** vs original BF16 weights, preserving DFlash2 acceptance length (`block_size=8`, `sliding_window=2048`)

## Usage with SGLang

```bash
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./Qwen4-35B-A3B-Dflash2-FP8
```

Pass to SGLang (`--speculative-algorithm DFLASH`):

```bash
python -m sglang.launch_server \
  --model-path /path/to/Qwen4-35B-A3B-FP8 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path ./Qwen4-35B-A3B-Dflash2-FP8 \
  --speculative-num-draft-tokens 8 \
  --speculative-draft-kv-cache-dtype bfloat16 \
  --trust-remote-code
```

For full single-GPU RTX 4090 48GB extreme optimization (`20,000+ tok/s` prefill, `257+ tok/s` B=1 decode, `873–957 tok/s` 10-conc decode, `1.84M` KV context), see [yhfgyyf/sglang-Qwen4-35B-A3B-4090](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090).

