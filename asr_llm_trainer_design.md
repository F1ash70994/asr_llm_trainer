# 音频大模型（Audio-LLM）训练框架架构设计文档

本框架面向 **Audio Encoder + Adaptor + LLM** 范式的音频大模型研发，参考 SLAM-LLM、SALMONN 与 Qwen2-Audio 等成熟工程实践，以**高度模块化（Registry 注册表驱动）**、**变长音频高吞吐训练**、**开箱即用的单机多卡并行**为核心设计原则，原生支持 **Conformer、Whisper、WavLM** 等声学编码器与 **Qwen3-1.7B** 等新一代大语言模型底座。

---

## 1. 核心特性概览

*   **组件热插拔**：通过全局注册表（Registry）解耦 Encoder、Adaptor、LLM、Dataset 与 Metric，切换模型组合（如 `Conformer + ConvAdaptor + Qwen3-1.7B`）仅需修改 YAML 配置。
*   **细粒度参数冻结**：支持通过配置文件独立控制 `encoder`、`adaptor`、`llm` 的冻结状态、部分层解冻及 LoRA 注入，并内置 `train()` 状态锁死与 `no_grad()` 显存隔离。
*   **变长音频吞吐优化**：内置 WebDataset 顺序读取、分布式长度分桶采样（Length-Grouped Sampling）与按总时长/总 Token 动态组 Batch，彻底缓解多卡木桶效应。
*   **单机多卡并行引擎**：统一由 `torchrun` 拉起，无缝切换 **PyTorch DDP**、**DeepSpeed ZeRO-2** 与 **PyTorch FSDP**，支持增量 Checkpoint（仅落盘可训练参数）。
*   **规范监控与可视化**：梯度累积期间零通信开销，全局步 All-Reduce 精确统计 Loss，Rank-0 统一输出规范化的 TensorBoard 指标看板。
*   **训推评一体化**：推理 Demo 与多卡评测共享同一套 `PromptBuilder` 与 `AudioLLMPredictor`，杜绝训练与推理的特征/模板不一致。

---

## 2. 完整项目目录结构

```text
audio_llm_trainer/
├── configs/                             # 分层声明式配置 (Hydra / YAML)
│   ├── base.yaml                        # 全局默认参数与路径配置
│   ├── model/                           # 模型架构组合配置
│   │   ├── conformer_qwen3_1.7b.yaml    # Conformer + ConvAdaptor + Qwen3-1.7B
│   │   ├── whisper_qwen3_1.7b.yaml      # Whisper-Large-v3 + MLP + Qwen3-1.7B
│   │   └── wavlm_qformer_qwen3.yaml     # WavLM + Q-Former + Qwen3-8B
│   ├── data/                            # 数据集与预处理配置
│   │   ├── asr_librispeech.yaml         # ASR 任务配置
│   │   └── audio_qa_mix.yaml            # 多任务混合音频 QA 配置
│   ├── train/                           # 训练阶段与冻结策略配置
│   │   ├── stage1_align.yaml            # 阶段1：冻结 Encoder & LLM，仅训 Adaptor
│   │   ├── stage2_sft_lora.yaml         # 阶段2：Adaptor + LLM LoRA 微调
│   │   └── stage3_full_ft.yaml          # 阶段3：解冻部分 Encoder + 全量微调
│   └── parallel/                        # 单机多卡并行后端配置
│       ├── ddp.yaml                     # PyTorch DDP 配置 (1.7B~3B 推荐)
│       ├── deepspeed_zero2.yaml         # DeepSpeed ZeRO-2 配置 (7B~14B 推荐)
│       └── fsdp.yaml                    # PyTorch FSDP 配置 (32B+ 推荐)
│
├── src/
│   ├── core/                            # 基础设施层
│   │   ├── registry.py                  # 全局组件注册表 (ENCODER/ADAPTOR/LLM/METRIC)
│   │   ├── config.py                    # YAML 配置加载、合并与校验
│   │   ├── dist_utils.py                # NCCL 初始化、Rank/WorldSize、All-Reduce/Gather
│   │   ├── logger.py                    # 分布式 MetricTracker 与 TensorBoardLogger
│   │   └── metrics.py                   # 评测指标注册表 (WER / CER / BLEU / Acc)
│   │
│   ├── data/                            # 高效音频数据管线
│   │   ├── datasets/
│   │   │   ├── base.py                  # 抽象数据集基类
│   │   │   ├── jsonl_dataset.py         # 轻量 JSONL + 本地音频读取器
│   │   │   └── webdataset_loader.py     # 万小时级 .tar 顺序分片读取器
│   │   ├── processor.py                 # 重采样、80/128维 Fbank/Mel 提取、SpecAugment
│   │   ├── sampler.py                   # 分布式长度分桶与动态 Token/时长 Batch 采样器
│   │   └── collator.py                  # 动态 Padding、<audio> 占位对齐、-100 Loss Mask
│   │
│   ├── models/                          # 核心模型架构层
│   │   ├── encoders/                    # 声学编码器统一封装
│   │   │   ├── base.py                  # BaseAudioEncoder (统一输出 feats, feat_lens)
│   │   │   ├── conformer.py             # Conformer / FastConformer (支持 NeMo/FunASR/Wenet)
│   │   │   ├── whisper.py               # OpenAI / HuggingFace Whisper Encoder
│   │   │   ├── wavlm_hubert.py          # WavLM / HuBERT (原始波形输入)
│   │   │   └── beats.py                 # BEATs 通用音频事件编码器
│   │   ├── adaptors/                    # 模态对齐与时间压缩层
│   │   │   ├── base.py                  # BaseAdaptor (统一输出 embeds, embed_lens)
│   │   │   ├── conv_subsampler.py       # 1D/2D 卷积下采样 + Linear (高效首选)
│   │   │   ├── frame_stack_mlp.py       # 相邻帧拼接 (Frame Stacking) + SwiGLU/MLP
│   │   │   └── qformer.py               # Q-Former 交叉注意力压缩器 (定长输出)
│   │   ├── llms/                        # 大语言模型底座封装
│   │   │   ├── base.py                  # BaseLLM (封装 Embedding、Forward、Generate)
│   │   │   ├── qwen3.py                 # Qwen3 系列适配 (1.7B/4B/8B, FlashAttn2, 思考模式控制)
│   │   │   └── hf_causal_lm.py          # 通用 HuggingFace CausalLM (Qwen2.5 / Llama3 等)
│   │   └── audio_llm.py                 # 顶层拼装：冻结管理、多模态拼接、Loss 与 Generate
│   │
│   ├── trainer/                         # 训练与并行引擎层
│   │   ├── engine.py                    # 训练主循环 (梯度累积、混合精度、日志调度)
│   │   ├── parallel_wrapper.py          # 统一封装 DDP / DeepSpeed / FSDP
│   │   ├── optimizer.py                 # 分模块差异化学习率 (Adaptor/Encoder/LLM) 与 Scheduler
│   │   └── checkpoint.py                # 增量权重保存 (仅存可训练参数) 与断点续训
│   │
│   ├── inference/                       # 统一推理引擎 (Demo 与评测复用)
│   │   ├── prompt_builder.py            # 训练与推理 100% 一致的 ChatML / Prompt 构造器
│   │   └── predictor.py                 # 增量权重热加载、Left-Padding 批量推理、KV-Cache
│   │
│   └── evaluation/                      # 多卡并行评测模块
│       └── evaluator.py                 # 分布式批量生成、All-Gather 汇总、Badcase 落盘
│
├── scripts/                             # 可执行入口脚本
│   ├── train.py                         # 训练入口 (由 torchrun 拉起)
│   ├── infer_demo.py                    # 单音频快速推理 CLI / 交互式 Demo
│   ├── eval.py                          # 多卡评测集评测入口 (由 torchrun 拉起)
│   ├── launch_train.sh                  # 单机多卡训练启动脚本
│   └── launch_eval.sh                   # 单机多卡评测启动脚本
│
└── tests/                               # 单元测试
    ├── test_models_alignment.py         # 测试 Conformer/Whisper + Adaptor + Qwen3 维度对齐
    ├── test_collator_mask.py            # 测试 <audio> 替换与 Labels Mask 准确性
    └── test_freeze_policy.py            # 测试冻结策略与 train() 状态锁死
```

---

## 3. 支持的模型生态与标准化接口

为实现任意 `Encoder + Adaptor + LLM` 自由组合，框架在各层之间定义了严格的张量契约（Tensor Contract）。

### 3.1 Audio Encoder 统一接口 (`src/models/encoders/`)

所有 Encoder 继承 `BaseAudioEncoder`，屏蔽不同声学模型在输入特征（Fbank vs 原始波形）和下采样倍率上的差异：

```python
class BaseAudioEncoder(nn.Module):
    @property
    def output_dim(self) -> int: ...        # 输出特征维度 (如 Conformer 为 512)
    @property
    def frame_rate(self) -> float: ...      # 输出帧率 Hz (如 Conformer 4x 为 25.0Hz)

    def forward(
        self, audio_inputs: torch.Tensor, audio_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            audio_inputs: [B, T_in, D_in] (Fbank/Mel) 或 [B, T_wav] (原始波形)
            audio_lens:   [B] 每条样本的有效输入长度
        Returns:
            feats:        [B, T_enc, D_enc] 编码后的声学特征
            feat_lens:    [B] 下采样后的有效帧长 (用于后续精确 Mask)
        """
```

| Encoder 架构 | 典型权重来源 | 输入类型 | 输出帧率 | 输出维度 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Conformer / FastConformer** | NeMo / FunASR / Wenet | 80 维 Log-Mel Fbank ($100\text{Hz}$) | $25\text{Hz}$ (4x) 或 $12.5\text{Hz}$ (8x) | $512$ | 语音识别 (ASR)、流式/低延迟语音理解、中文/多语种高效训练 |
| **Whisper Encoder** | HuggingFace `openai/whisper-*` | 80/128 维 Log-Mel ($100\text{Hz}$) | $50\text{Hz}$ (2x) | $768 \sim 1280$ | 强泛化多语种 ASR、语音翻译、零样本鲁棒性 |
| **WavLM / HuBERT** | HuggingFace `microsoft/wavlm-*` | $16\text{kHz}$ 原始波形 | $50\text{Hz}$ | $768 / 1024$ | 说话人识别、情感与副语言特征理解 |
| **BEATs** | Microsoft BEATs | 128 维 Fbank Patch | $50\text{Hz}$ | $768$ | 环境音事件检测、音乐理解（可与语音 Encoder 双路拼接） |

### 3.2 Adaptor 对齐与压缩层 (`src/models/adaptors/`)

音频帧率过高会导致 LLM 上下文急剧膨胀。Adaptor 负责将声学特征在时间维进一步压缩至 $6.25\text{Hz} \sim 12.5\text{Hz}$（约每秒 $6 \sim 12$ 个 Token），并将特征维度精准映射至 LLM 的 `hidden_size`。

| Adaptor 类型 | 核心机制 | 典型下采样率 | 工程优势 |
| :--- | :--- | :--- | :--- |
| **`conv_subsampler`** | 1~2 层 `Conv1d(stride=2)` + `GELU` + `Linear` | 2x / 4x | 保留局部时序平移不变性，吞吐最高，适合 Conformer 与 Whisper |
| **`frame_stack_mlp`** | 相邻 $k$ 帧通道拼接 (`[B, T//k, k*D]`) + 2 层 MLP | 2x / 4x / 5x | 结构最简、无卷积边界填充误差，对齐效率极高 |
| **`qformer`** | 固定数量 Learnable Queries 交叉注意力抽取 | 固定输出 $N$ 个 Token | 适合超长音频（>30s）摘要与分类，显存占用恒定 |

### 3.3 LLM 底座与 Qwen3-1.7B 专项适配 (`src/models/llms/`)

框架通过 `src/models/llms/qwen3.py` 与 `hf_causal_lm.py` 适配主流开源底座，并针对 **Qwen3-1.7B** 做了专门的工程优化：

*   **维度与轻量化优势**：Qwen3-1.7B 的 `hidden_size = 2048`（28 层，GQA 注意力），在单机 4 卡或 8 卡（如 24GB/40GB/80GB GPU）上训练吞吐极高，配合 `Conformer (512d)` 仅需轻量级 `ConvSubsampler (512 -> 2048)` 即可完成特征映射。
*   **对话模板与 `<think>` 模式控制**：Qwen3 原生支持思考模式（`<think>...</think>`）与非思考模式。在 `prompt_builder.py` 中通过配置项 `enable_thinking: false/true` 显式控制：
    *   **ASR / 字幕转录任务**：默认关闭思考模式（`enable_thinking=False`），直接输出转录文本，避免推理延迟飙升。
    *   **复杂音频推理 / QA 任务**：可按需开启思考模式，激发逻辑推理能力。
*   **高效注意力与 LoRA**：默认启用 `attn_implementation="flash_attention_2"` 与 `bfloat16`，支持对 `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` 注入 PEFT LoRA。

#### 典型链路维度变换示例（`Conformer + ConvAdaptor + Qwen3-1.7B`）

以一段 $10$ 秒的 $16\text{kHz}$ 音频为例：
1.  **特征提取**：提取 $10\text{ms}$ 帧移的 80 维 Fbank $\rightarrow$ `[1, 1000, 80]`
2.  **Conformer Encoder（4x 下采样）**：输出 $25\text{Hz}$ 声学表征 $\rightarrow$ `[1, 250, 512]`
3.  **ConvSubsampler Adaptor（2x 下采样 + 投影）**：输出 $12.5\text{Hz}$ 对齐特征 $\rightarrow$ `[1, 125, 2048]`
4.  **多模态拼接与 Qwen3-1.7B**：替换 Prompt 中的 `<audio>` 占位符，与文本 Embedding `[1, L_text, 2048]` 拼接为 `[1, L_text - 1 + 125, 2048]` 送入 Qwen3-1.7B 计算自回归交叉熵 Loss。

---

## 4. 核心模块详细设计

### 4.1 声明式配置示例 (`configs/model/conformer_qwen3_1.7b.yaml`)

```yaml
model:
  encoder:
    name: "conformer"                     # 注册表名称
    pretrained_path: "pretrained/fastconformer_ctc_large"
    input_feat_dim: 80
    output_dim: 512
    subsampling_factor: 4                 # 4x 下采样 -> 25Hz
  adaptor:
    name: "conv_subsampler"
    in_dim: 512
    out_dim: 2048                         # 对齐 Qwen3-1.7B hidden_size
    downsample_rate: 2                    # 再降 2x -> 12.5Hz
    hidden_dim: 1024
  llm:
    name: "qwen3"
    pretrained_path: "Qwen/Qwen3-1.7B"
    attn_implementation: "flash_attention_2"
    torch_dtype: "bfloat16"
    enable_thinking: false                # ASR 任务关闭思考标签

freeze:
  encoder: true                           # 冻结 Conformer 主干
  encoder_unfreeze_last_n: 0              # 可选：解冻最后 N 层 Conformer Block
  adaptor: false                          # 训练 Adaptor
  llm: true                               # 冻结 Qwen3 主干
  llm_lora: false                         # 不冻结 LoRA（注入/训练 LoRA）

lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]

logging:
  log_interval: 10                        # 每 10 个 global_step 同步并记录一次
  tensorboard_dir: "runs/conformer_qwen3_1.7b_stage2"
```

### 4.2 高效音频数据管线 (`src/data/`)

*   **双轨存储读取 (`datasets/`)**：
    *   开发与中小规模实验：直接读取 JSONL 清单（`{"id", "audio_path", "duration", "prompt", "target"}`）。
    *   大规模训练（>5000 小时）：使用 WebDataset 将音频与元数据打包为顺序 `.tar` 分片，彻底消除海量小文件的磁盘随机 I/O 瓶颈。
*   **分布式长度分桶与动态 Batch (`sampler.py`)**：
    *   基于元数据中的 `duration` 实现 `DistributedLengthGroupedSampler`。
    *   不采用固定 `batch_size`，而是按 **`max_audio_seconds_per_batch`**（例如单卡每步最多 $120$ 秒音频）动态拼装 Batch，既防长音频 OOM 又榨干短音频算力。
    *   同一 Global Step 内各卡抽取的音频长度区间接近，大幅降低多卡同步等待时间（Straggler 效应）。
*   **多模态对齐与精确 Loss Mask (`collator.py`)**：
    *   在 Prompt 文本中以特殊 Token `<audio>` 标记音频插入位置。
    *   构建 `labels` 时，将 System Prompt、User Prompt 以及音频占据的所有时间步全部置为 `-100`，仅对 Assistant 回复及 `<|im_end|>` 计算 Loss。

### 4.3 配置化模块冻结与三层防护 (`src/models/audio_llm.py`)

仅设置 `requires_grad = False` 在工程中容易出现隐性 Bug（如外部调用 `model.train()` 导致冻结的 Conformer 内的 BatchNorm 统计量漂移或 Dropout 生效）。框架实施三层防护：

1.  **初始化参数过滤与统计**：按 `freeze` 配置递归设置 `requires_grad`，支持 `encoder_unfreeze_last_n` 局部解冻及冻结 LLM 后的 LoRA 注入；在 Rank-0 自动打印各模块可训练参数占比。
2.  **覆写 `train()` 锁死评估态**：在 `AudioLLM.train(mode)` 中，强制将完全冻结的子模块保持在 `.eval()` 状态。
3.  **前向计算图隔离**：当 `encoder` 完全冻结时，使用 `with torch.no_grad():` 包裹声学特征提取，彻底免除 Encoder 侧的反向激活值显存占用。
4.  **优化器参数隔离**：构建优化器时仅传入 `[p for p in model.parameters() if p.requires_grad]`，并支持为 `encoder`、`adaptor`、`llm` 配置差异化学习率（例如 Adaptor 用 $1\times 10^{-4}$，LoRA 用 $2\times 10^{-5}$）。

### 4.4 单机多卡并行策略选型 (`src/trainer/`)

统一使用 `torchrun --nproc_per_node=N scripts/train.py` 启动，根据底座规模灵活切换后端：

| 并行后端 | 推荐底座规模 | 显存开销 | 通信效率 | 音频框架适配要点 |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch DDP** | **Qwen3-1.7B / 4B**（主力推荐） | 适中 | **最高** | 1.7B 模型单卡轻松容纳，DDP 通信开销最小；需设 `find_unused_parameters=False` |
| **DeepSpeed ZeRO-2** | **Qwen3-8B / 14B** | 较低（分片梯度与优化器） | 高 | 对变长音频动态 Batch 兼容性极佳，单机 NVLink 几乎无损 |
| **PyTorch FSDP** | **Qwen3-32B+** | 最低（全分片） | 中 | 按 Transformer Layer 配置 `auto_wrap_policy`，Conformer 保持整体包裹不切分 |

*   **增量 Checkpoint (`checkpoint.py`)**：保存时自动过滤冻结参数，仅持久化 `adaptor.safetensors`、`lora_adapter/`（或解冻层的权重）及可选的优化器断点状态。以 `Conformer + Qwen3-1.7B` 为例，单次保存的权重文件仅需 **30MB ~ 150MB**，秒级落盘。

### 4.5 规范化 Loss 记录与 TensorBoard 可视化 (`src/core/logger.py`)

为解决梯度累积与多卡并行下的 Loss 统计失真和并发写冲突，设计如下机制：

*   **双层聚合**：在梯度累积（`grad_accum_steps`）的 Micro-Step 内，各卡仅在本地累加 `micro_loss.detach()`，**零卡间通信**；仅在执行 Optimizer Step 且满足 `global_step % log_interval == 0` 时，执行一次 `dist.all_reduce(..., op=ReduceOp.AVG)` 得到精确的全局均值 Loss。
*   **Rank-0 单点写入**：仅 `rank == 0` 实例化 `SummaryWriter`，其余 Rank 使用 No-Op 占位对象。
*   **规范化 TensorBoard Tag 体系**：
    *   `train/loss_step`、`train/loss_ema`：全局步 Loss 与指数滑动平均 Loss。
    *   `train/grad_norm`：梯度裁剪前的全局梯度范数（监控训练稳定性）。
    *   `train/lr_adaptor`、`train/lr_llm`、`train/lr_encoder`：各模块实时学习率。
    *   `val/loss`、`val/wer`、`val/cer`、`val/acc`：验证集 Loss 与下游业务指标。
    *   `perf/audio_hours_per_sec`、`perf/tokens_per_sec`、`perf/gpu_mem_gb`：音频训练吞吐与显存监控。

### 4.6 统一推理引擎、单音频 Demo 与分布式评测 (`src/inference/` & `src/evaluation/`)

*   **核心复用层 (`AudioLLMPredictor` & `PromptBuilder`)**：
    *   **热加载**：先以 `bf16` 加载基础 Encoder 与 LLM，再叠加轻量级训练 Checkpoint（`adaptor` + `lora`）。
    *   **高效批处理**：强制开启 `torch.inference_mode()` 与 `use_cache=True`（KV-Cache）；批量生成时在文本侧执行 **Left-Padding**，确保 Batch 内各样本尾部对齐后再送入 `llm.generate()`。
*   **单音频快速推理 Demo (`scripts/infer_demo.py`)**：
    *   支持命令行单次推理与交互式多轮问答，终端实时打印生成文本、音频时长、推理耗时及 **RTF（Real-Time Factor）**。
*   **多卡分布式评测 (`scripts/eval.py` + `src/evaluation/evaluator.py`)**：
    1.  通过 `torchrun` 启动多卡进程，`DistributedSampler(shuffle=False)` 按音频长度排序后均匀分片。
    2.  各卡并行调用 `AudioLLMPredictor.predict_batch()` 执行贪婪搜索或 Beam Search。
    3.  调用 `dist.all_gather_object()` 将各卡的 `(id, pred, ref)` 收集至 Rank-0 并按 `id` 去重排序。
    4.  通过 `METRIC_REGISTRY` 自动计算对应指标（如英文 ASR 算 WER、中文 ASR 算 CER、音频 QA 算 Accuracy），输出汇总报告，将完整预测与 Badcase 写入 `outputs/eval_results.jsonl`，并同步写入 TensorBoard 的 `val/` 面板。

---

## 5. 典型工程工作流与启动命令

### 5.1 渐进式多阶段训练策略

1.  **Stage 1（模态对齐）**：`freeze.encoder=true, freeze.adaptor=false, freeze.llm=true, freeze.llm_lora=true`。使用大规模 ASR / 音频描述数据快速训练 Adaptor，将 Conformer 声学空间对齐至 Qwen3-1.7B 词嵌入空间。
2.  **Stage 2（指令微调）**：加载 Stage 1 的 Adaptor 权重，设置 `freeze.llm_lora=false`（解冻/训练 LoRA），使用多任务音频指令数据联合微调 Adaptor 与 LLM LoRA。
3.  **Stage 3（领域精调，可选）**：设置 `freeze.encoder_unfreeze_last_n=4`，小学习率端到端微调声学前端与语言底座，冲刺极限精度。

### 5.2 命令行使用示例

```bash
# 1. 单机 8 卡启动训练 (Conformer + ConvAdaptor + Qwen3-1.7B)
torchrun --nproc_per_node=8 scripts/train.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --data_cfg configs/data/asr_librispeech.yaml \
  --train_cfg configs/train/stage1_align.yaml \
  --parallel_cfg configs/parallel/ddp.yaml

# 2. 启动 TensorBoard 实时查看 Loss 与吞吐指标
tensorboard --logdir runs/ --port 6006

# 3. 单音频快速推理 Demo
python scripts/infer_demo.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --ckpt checkpoints/stage1_step5000/ \
  --audio assets/test_zh.wav \
  --prompt "请将这段语音准确转录为中文。"

# 4. 单机 8 卡并行评测集评测 (自动计算 WER/CER 并落盘 Badcase)
torchrun --nproc_per_node=8 scripts/eval.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --ckpt checkpoints/stage1_step5000/ \
  --eval_data data/aishell_test.jsonl \
  --metric cer \
  --output_dir outputs/eval_aishell/
```