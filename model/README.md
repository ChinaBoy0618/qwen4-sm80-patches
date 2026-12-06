# 模型与 shim 说明

## 1. 主模型：Qwen4-35B-A3B-FP8（60.2GB）

- 源：ModelScope `Qwen/Qwen4-35B-A3B`（BF16 原版）→ FP8 版 `Qwen4-35B-A3B-FP8`（33 shards，compressed-tensors block fp8 128x128）
- 760 落盘：`/mnt/nvme-model/hq-models/Qwen4-35B-A3B-FP8/`
- **本仓库不含权重**，只含 shim 配置（见下）

## 2. config shim（硬性前提）

正式架构名 `Qwen4MoeForConditionalGeneration` **没进任何 vLLM**（上游 PR #71659 open），
必须 shim 成 vLLM 已实现的 Qwen4Exp 家族：

| 字段 | 原值 | shim 后 |
|---|---|---|
| `architectures` | `Qwen4MoeForConditionalGeneration` | `Qwen4ExpForConditionalGeneration` |
| `model_type` | `qwen4_moe` | `qwen4_exp` |
| `text_config.model_type` | — | `qwen4_exp_text`（transformers 5.23 认这个） |

shim 目录做法（760 现役）：
```
/mnt/nvme-model/hq-models/Qwen4-35B-A3B-FP8-Exp/
├── config.json                 ← 改过（本仓库 Qwen4-35B-A3B-FP8-Exp.config.json）
├── generation_config.json      ← 软链 ../Qwen4-35B-A3B-FP8/（本仓库有实副本）
├── preprocessor_config.json    ← 从 FP8 目录拷（12-06 坑：缺它开 vision 直接 OSError）
├── processor_config.json       ← 同上
├── video_preprocessor_config.json / tokenizer* / tiktoken.model / encoding_qwen4.py 等
└── model-000NN-of-00033.safetensors → 相对软链 ../Qwen4-35B-A3B-FP8/（零拷贝）
```

**多模态注意**：shim config 本身带 `vision_config`/`image_token_id` 等完整键，
`patch/model.py` 原生实现 vision 路径——去掉 `--language-model-only` 即开识图，无需改代码。
但 **`preprocessor_config.json` + `processor_config.json` 必须在 shim 目录里**（纯文本部署时可不配，开 vision 必须有）。

## 3. chat 模板

原版 `tokenizer_config.json` **不带 chat template**。从 ModelScope repo 的
`tokenizer-compat/chat_template.jinja` 拉取（760：`/mnt/nvme-model/hq-models/qwen4-chat-template.jinja`，
本仓库 `qwen4-chat-template.jinja`），起服 `--chat-template` 显式指定。
模板内含 `tool_call`/`tool_calls` 工具调用格式，与 `--tool-call-parser qwen3_coder` 匹配。

## 4. DFlash2 草稿模型（534MB，非完整模型）

- 源：ModelScope `yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8`（HF 同名：`RadixArk/Qwen4-35B-A3B-Dflash2` 的 FP8 E4M3 量化版）
- 760 落盘：`/mnt/nvme-model/hq-models/Qwen4-35B-A3B-Dflash2-FP8/`（config.json + model.safetensors + README）
- 只用于 `--speculative-config` 的 draft；量化保留 BF16 的敏感层：
  `attention_conv.kernel_projection`、`mlp_conv.kernel_projection`、`candidate_selector` codebooks、RMSNorm
  （与 vLLM 侧补丁 3「conv kernel_projection 强制 BF16」对应——**draft checkpoint 本来就是 BF16 conv，
  是 vLLM 加载路径把它错误量化了，所以要在 `qwen3_dflash2.py` 补丁里 `quant_config=None`**）
- sm80 最优 `num_speculative_tokens=3`（接受率 43-49%，accept length 2.3-2.5）

## 5. 下载命令（ModelScope 优先）

```bash
pip install modelscope
modelscope download --model Qwen/Qwen4-35B-A3B --local_dir ./Qwen4-35B-A3B          # BF16 原版
# FP8 版与 DFlash2 draft 按同名 repo 拉取；拉完做 shim（第 2 节）
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./Qwen4-35B-A3B-Dflash2-FP8
```
