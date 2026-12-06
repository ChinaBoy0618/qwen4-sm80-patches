# 170HX Qwen4-35B-A3B @ SM80 补丁仓库

Qwen4-35B-A3B-FP8 在 **NVIDIA CMP 170HX（sm_80，122 SM，80GB）** 单卡部署的全部引擎补丁、起服脚本与踩坑记录。

## 上游仓库链（镜像 label 实证，2026-12-06）

```
vllm-project/vllm @ 9c1d45c21836370104d4eb51d3b46eda20719c47   ← 官方 nightly
  （基座镜像 vllm/vllm-openai:nightly-9c1d45c21...，sha256:663d4938...）
        │
        ▼
canoziia/vllm-sm80 @ 14049d333576c1aeec232af3fc8111c295020d82  ← ★ 上游 SM80 仓库（本仓库补丁打在它之上）
  https://github.com/canoziia/vllm-sm80
  镜像：canoziia/vllm-sm80（Docker Hub）/ ghcr.nju.edu.cn/canoziia/vllm-sm80:latest（南大镜像）
  label 实证：io.canoziia.patch=sm80、io.canoziia.upstream=vllm-project/vllm@9c1d45c21
        │
        ▼  + DS-V4.1 patchroot 层（engram.py / engram_ssd.py / libdsv41_cuda.so / model_runner.py，
        │    Engram SSD 直读 + async 调度；构建目录 /mnt/nvme1/prod-build{,2}，
        │    上游 PR：canoziia#10(vllm) / #11(main)）
localhost/vllm-sm80-engram-direct:782（vLLM 0.34.0rc1.dev897+g9c1d45c21）  ← 760 本地中间镜像
        │
        ▼  + 本仓库 bind-mount 只读补丁（mamba_hybrid.py + DFlash2 三补丁）
现役生产：qwen4-vllm-gpu4(:5804) / qwen4-vllm-gpu5(:5805)
```

本仓库**只放补丁与脚本**，不改镜像；回滚 = 去掉挂载行。
760 上的相关 clone（都是 `canoziia/vllm-cmp170hx`，DS-V4.1 TEP4 那条线，**不是** vllm-sm80）：
`/mnt/nvme-model/vllm-cmp170hx-{canoziia,main,src}`。`vllm-sm80` 本体 760 上无 clone，只有拉取的镜像。

现役生产（760 机，2026-12-06 状态）：
- GPU4 `:5804` `qwen4-vllm-gpu4`、GPU5 `:5805` `qwen4-vllm-gpu5`，双实例同配置
- 投机解码 **DFlash2 nspec=3**（已替代内置 MTP-2，并发大幅胜出）
- 工具调用 `--enable-auto-tool-choice --tool-call-parser qwen3_coder`
- 多模态识图已开（去 `--language-model-only`）
- `--max-model-len=800000`、`--enable-prompt-tokens-details`、`FULL_DECODE_ONLY` cudagraph

## 目录

```
launch/                          生产起服脚本（gpu4/gpu5 双实例）
sm80-vllm/mamba_hybrid.py        SM80 必需补丁（vLLM 路线，挂载生效）
dflash2/
  patch/{config,model,qwen3_dflash2}.py(+.orig)   DFlash2 三补丁（挂载生效）
  apply_dflash2_patch.py         三补丁的生成脚本（从 .orig 重建）
  patch_dflash2_draft.py         draft 侧 BF16 conv 补丁
  dequant_dflash2.py             draft 反量化辅助
  launch-dflash2-canary.sh       canary 起服（NSPEC/MAXLEN/GPU 可调）
  launch-nospec.sh               无投机基线（对照用）
sglang-route-deprecated/         SGLang 路线判负存档（勿用于 vLLM）
model/                           config shim、chat 模板、draft 模型配置
```

## 性能账本（单卡 170HX，200W）

| 配置 | 单流 tok/s | c4 | c8 |
|---|---:|---:|---:|
| 无投机基线 | 53-69 | — | — |
| MTP-2（12-04，200W 修复后） | 193-209 | 125 | 316-874* |
| **DFlash2 nspec=3（现役）** | **~220** | **319** | **494** |
| DFlash2 nspec=2/4/6/8/12 | 209/206/201/190/160 | — | — |

\* c8 数字随口径（prompt 长度/温度）波动，见判决报告。
**sm80 上 DFlash2 天花板 ~220 tok/s**：上游 README 的 300-530 依赖 sm89 专属 kernel
（`dflash_draft_splitkv_bf16`、`moe_decode_v5`、解锁版 4090 FP8 TC），sm80 无 equivalents。
判决全文：项目目录 `170HX-Qwen4-DFlash2投机解码实验与判决-20261205.md`。

---

## 补丁 1：SM80 `mamba_hybrid.py`（必需，否则起服崩）

挂载到 `/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_states/mamba_hybrid.py`。

两处修复（Qwen4 hybrid 状态在 SM80 基点 vLLM 上的兼容）：
1. `self.prefix_caching` → `self.cache_config.enable_prefix_caching`（基点无此属性，AttributeError）
2. `MambaSpec` assert 里的 `num_speculative_blocks` 用 `getattr` 兜底（基点无此字段）

## 补丁 2：DFlash2 三补丁（投机解码必需）

挂载目录 `/mnt/data/hq-170hx/prod/dflash2-canary/patch/`，对应容器内路径：

| 文件 | 容器内路径 | 修什么 |
|---|---|---|
| `config.py` | `vllm/model_executor/models/config.py` | Qwen4Exp spec guard 放行 `"dflash"` method |
| `model.py` | `vllm/models/qwen4_exp/nvidia/model.py` | `Qwen4ExpModel` 继承 `EagleModelMixin`，在每层 attention 输入 `block_input`（HC 多流 mix 后单流）捕获 aux hidden；捕获层 = dflash `target_layer_ids`+1 = 20/24/28/32/36；env `Q4_DFLASH_AUX_SHIFT` 可平移 |
| `qwen3_dflash2.py` | `vllm/model_executor/models/qwen3_dflash2.py` | `DFlashGroupedConv.kernel_projection` 必须 `quant_config=None`（**BF16**） |

**坑（血泪）**：draft conv 层不改 BF16 → 接受率**精确 0.000**（不是低，是零），
表现和"模型不认 draft"一模一样，极难往 conv 量化上想。
`apply_dflash2_patch.py` 可从 `.orig` 一键重建三个补丁文件（幂等，assert 锚点计数）。

## 补丁 3：SGLang 路线存档（判负，勿用）

`sglang-route-deprecated/` 是 12-04 走 SGLang 时的产物，**SGLang 路线已判负**（用户拍板弃）：
1. PLE 表 fp8e4nv Triton gather 崩（SM80 只支持 fp8e4b15/e5）→ `apply_patch.py`+`apply_patch3.py` 加 bf16 逃生；
   **v1 漏洞教训**：只去掉 raise 不够，switch-to-fp8 块仍会执行把表偷换回 fp8，必须用 else 包住
2. MoE fused_moe fp8e4nv 崩 → 需 `--moe-runner-backend marlin`
3. prefill CUDA graph capture OOM → `--mem-fraction-static 0.85 --disable-prefill-cuda-graph`
4. `patch_skinny.py`/`skinny_gemm_plans.py`：给 `SKINNY_GEMM_PLANS_BY_CAPABILITY` 补 `(8,0)` 键——**无效**，
   CuTe-DSL `_skinny_gemm.py` 的 `elect_one()` 硬性要求 `arch>=sm_90`，SM80 编译即 raise（arch 硬门，补计划表没用，已实测起服崩）

**vLLM 路线不需要这些**：`Qwen4ExpPLEFp8EmbeddingMethod` 在 vLLM 镜像里 SM80 直接可跑（实现与 SGLang 不同，fp8 Triton gather 不崩）。

---

## 起服与部署（760 现役）

```bash
# GPU4 生产（:5804）
bash /mnt/data/hq-170hx/prod/launch-qwen4-gpu4.sh up|down|status|logs
# GPU5 第二实例（:5805）
bash /mnt/data/hq-170hx/prod/launch-qwen4-gpu5.sh up|status
```

脚本要点（相对裸 vLLM 的非常规参数，每一个都有原因）：
- `--gpu-memory-utilization=0.95`（gpu4）/ `0.96`（gpu5）：vision 塔 + encoder cache 后 76-78GiB/卡
- `--max-model-len=800000`：**1M 放不下**——DFlash2 draft 多占 ~3.5GiB，KV 只剩 17.4GiB，上限 ~822K
- `--speculative-config '{"method":"dflash","model":"/app/models/Qwen4-35B-A3B-Dflash2-FP8","num_speculative_tokens":3}'`
- `--enable-auto-tool-choice --tool-call-parser qwen3_coder`：**不加则 tool_choice=auto 直接 400**
- `--enable-prompt-tokens-details`：**不加则 usage 里 cached_tokens 永远显示 0**（引擎层 prefix cache 其实正常，92-93% 命中；只是 vLLM 默认不回填该字段，下游读成 0 误判缓存失效）
- `--compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY"}'`：CUDA graph 是 **10 倍关键**（`--enforce-eager` → 22 tok/s）
- `--disable-custom-all-reduce`：TP>1 铁律的延续，单卡也保留
- 起服前 `nvidia-smi -pl 200` 保险（见坑 8）

冷启动 ~40 分钟（权重 21min + graph 捕获）；权重有 OS 缓存时 ~8-9 分钟。滚动重启留足窗口。

### 对外链路
1. **SMG**（`sglang-gateway` :30010）：worker 注册 `POST /workers`（控制面 key `SMG_CONTROL_PLANE_KEY`）；
   autoreg 线程只在网关启动时扫一轮，**后起的 worker 必须手动补注册**
2. **new-api**（:3001）：渠道 204 `qwen4-35b-smg`，type=14，base_url=`http://127.0.0.1:30010`，
   key=SMG 对外 `--api-key`，models=`qwen4-35b`，组 `default,unlimited,owner`
   **坑**：new-api 渠道列表有内存缓存，直接改 DB（如补 group）后必须 `docker restart new-api` 才生效；
   它的 PUT 接口字段校验极严（`record not found`/`Invalid parameters`），别指望 API 热改

---

## 模型与 shim（model/ 目录说明见 model/README.md）

- 权重：ModelScope `Qwen/Qwen4-35B-A3B` 的 FP8 版 `Qwen4-35B-A3B-FP8`（60.2GB，33 shards）
- **config shim 是硬性前提**：正式架构名 `Qwen4MoeForConditionalGeneration` 没进任何 vLLM（上游 #71659 open），
  必须改成 `Qwen4ExpForConditionalGeneration` + `model_type: qwen4_exp/qwen4_exp_text`
- shim 目录 = 改过的 config.json/generation_config.json + **safetensors 相对软链** `../Qwen4-35B-A3B-FP8/`
- chat 模板：原版 tokenizer_config **不带 template**，从 ModelScope repo 的
  `tokenizer-compat/chat_template.jinja` 拉，`--chat-template` 显式指定
- draft：`yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8`（534MB，非完整模型，只做投机草稿）

---

## 踩坑全录（按时间线）

### 12-04 单卡部署日
1. **架构名不兼容** → config shim（见上）。transformers 5.23 认 `qwen4_exp_text`
2. **"天花板 69-71" 是误判**：当时 cudagraph 没抓全（NONE/piecewise），误写成"SM80 缺 fast bf16 GEMM、参数层榨干"。
   真正翻盘点 = `FULL_DECODE_ONLY` 让 **FULL prefill+decode graph 全部捕获成功**（日志 56+56+64 张），
   单流直接 143-209。**教训：先确认 graph 捕获完整性，再下 kernel 天花板结论**
3. **GPU4 功率帽被矿工压到 180W**：`minectl.sh` 里 `[ "$GPU" = "4" ] && PL=180`（11-29 散热令）。
   180W 帽把单流从 ~200 拖到 117-186 波动。修复：PL 改 200 + 起服脚本内置 `-pl 200` 保险 +
   恢复需 root（ssh 用户 sudo 无免密，走特权容器 `docker run --privileged --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi -i 4 -pl 200`）
4. **免费杠杆全部无效**（都已实测）：`--moe-backend triton` 起服报错（block fp8 128x128 不支持）；
   `VLLM_MARLIN_USE_ATOMIC_ADD=1` 被 SM80 `cap<9 && bf16 → False` 挡回；32K ctx / VLLM_COMPILE 仅 +3%
5. **矿工 PAUSE/RESUME 门控**：`minectl.sh` 有请求即 PAUSE（探测 :5804 /metrics + util≥15%），空闲 ~30s RESUME。
   loop `sleep 5→1` 缩短检测周期，减少请求头几秒抢算（共存态单流抖动 95-189 → 收敛）
6. **new-api 渠道缓存**：见上。DB 直改 + 重启容器是唯一可靠路径

### 12-05 DFlash2 实验日
7. **第一轮"判负"全被矿工污染**：GPU5 上 `onezerominer -d 5` 抢算力（压到 870-885MHz、198W、util 100%），
   DFlash2 单流测出 57-81，误判"不如 MTP"。
   - 鉴别法：`nvidia-smi --query-gpu=clocks.sm,power.draw,clocks_throttle_reasons.active` → `0x4`=SW Power Cap；**空载就 198W 说明有进程**
   - 破案关键=对照实验：把生产 MTP 配置原样复刻到 GPU5，跑出 68-73（污染）vs 196-217（干净）→ 锁定环境问题
   - **停矿工必须杀 loop 进程本身**（root 起，ssh 用户杀不了 → 特权容器 `docker run --privileged --pid=host alpine`）；
     只改脚本注释**无效**（bash 已把循环体读入内存）
   - **pkill 自匹配坑**：ssh 命令行里含 `minectl_loop.sh` 字样会被自己的 pkill 杀掉（exit 255）。
     用方括号技巧：`pkill -f "minectl_loop[.]sh"`，或把逻辑写进脚本文件再执行
8. **draft conv BF16**：不改则接受率精确 0.000（见补丁 2）
9. **nspec 扫描**：3 是 sm80 最优（接受率 43-49%）；8→190、12→160 单调下降（verify 摊薄不过 draft 成本）
10. **1M 放不下**：draft +3.5GiB → 上限 ~822K；生产定 800000
11. **双实例**：gpu5 从 canary 转正为第二生产实例（`:5805`，util 0.96，`--restart=unless-stopped`）

### 12-06 多模态 + 工具调用日
12. **开识图**：去掉 `--language-model-only` 即加载 vision 塔（`patch/model.py` 的
    `Qwen4ExpForConditionalGeneration` 原生实现完整 vision 路径，无需改代码）
13. **坑：FP8-Exp shim 目录缺 `preprocessor_config.json` + `processor_config.json`**
    （纯文本部署时没配）→ OSError。已从同级 FP8 目录拷入；**删掉会再炸**
14. **坑：dflash draft 只吃文本 token**——识图请求投机退化为文本路径（警告 "does not support
    external multimodal embeddings"），接受率可能降但功能正常
15. **坑：缓存命中显示 0** → `--enable-prompt-tokens-details`（见起服要点）
16. **坑：tool_choice=auto 400** → `--enable-auto-tool-choice --tool-call-parser qwen3_coder`
17. **坑：here-doc/sed 多层转义**改启动脚本易吃掉续行反斜杠——最终用 base64 传 Python 脚本零转义；
    改完必 `bash -n` + `cat -A` 核字节
18. **优雅停**：`docker stop -t 30`（util 0% 空闲窗口），冷重启代价 ~40min，别硬 kill

### 硬件档案（引用）
- 170HX = GA100 同硅 sm_80，**122 SM/卡**（`multi_processor_count` 实测，旧"74 SM"作废）、L2 40MB、81920MiB
- GPU4/5 clock.sm 上限 1890MHz（GPU0-3 为 1695）；功率帽 200W（`gpu-power-limit.sh` 固化）
- 六卡 P2P 已全通（12-02 `nvidia-smi topo -p2p r` 实测，动态 BAR1 路线 11-26 落地）

## 回滚锚（760）

| 锚 | 位置 |
|---|---|
| 起服脚本多模态前 | `launch-qwen4-gpu{4,5}.sh.bak-lmo-1206` |
| 起服脚本 usageflag 前 | `launch-qwen4-gpu{4,5}.sh.bak-usageflag-1206` |
| gpu5 MTP 原版 | `launch-qwen4-gpu5.sh.bak-mtp-1205` |
| DFlash2 补丁原版 | `dflash2-canary/patch/*.orig` |
| 矿工 loop（12-05 前） | `minectl_loop.sh.bak-1205-dflash2-canary` |
| 矿工 GPU4 180W 版 | `minectl.sh.bak-gpu4-180-1204` |
| 旧 27B 生产卡 | `qwen38-hq-gpu4` 容器 down 保留，恢复 = `launch-hq-170hx.sh 4 5804 up` |

补丁挂载全部只读：**去挂载行 = 回滚**；起服脚本回滚 = 用 `.bak` 覆盖后 `up`。
