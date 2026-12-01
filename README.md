# Audio-LLM Trainer

A modular, high-throughput **Audio Encoder + Adaptor + LLM** training, inference, and distributed evaluation framework designed for NVIDIA H200 (1x → multi-GPU) Linux servers.

See [asr_llm_trainer_design.md](asr_llm_trainer_design.md) for the full architecture specification.

---

## Key Capabilities

- **Registry-Driven Modularity**: Hot-swap Encoders (`conformer`, `whisper`, `wavlm`, `hubert`, `beats`), Adaptors (`conv_subsampler`, `frame_stack_mlp`, `qformer`), LLMs (`qwen3`, `hf_causal_lm`), Datasets (`jsonl`, `webdataset`), and Metrics (`wer`, `cer`, `bleu`, `acc`) purely through YAML configs.
- **3-Layer Module Freeze Protection**: Declarative `freeze` config with partial encoder unfreezing (`encoder_unfreeze_last_n`), PEFT LoRA injection, overridden `AudioLLM.train()` locking frozen BatchNorm/Dropout in `.eval()`, and `torch.no_grad()` encoder graph isolation.
- **High-Throughput Variable-Length Audio Pipeline**: JSONL (with multi-manifest weighted mixtures) + sequential WebDataset `.tar` shard streaming, `DistributedLengthGroupedSampler` dynamic duration-budget batching (`max_audio_seconds_per_batch`), and SpecAugment.
- **Seamless 1× H200 → Multi-H200 Scaling**: Unified `ParallelEngine` supporting zero-overhead single-GPU mode (`world_size=1`), PyTorch DDP (`no_sync()` grad accumulation), DeepSpeed ZeRO-2, and PyTorch FSDP (`use_orig_params=True`, keeping audio encoder unsharded).
- **Incremental Checkpointing**: Persists only trainable parameters (`adaptor.safetensors`, `lora_adapter/`, unfrozen slices) — ~30MB–150MB per checkpoint for fast saves and Stage 1 → Stage 2 → Stage 3 transfer.
- **Unified Train / Inference / Eval**: Shared `PromptBuilder` (including Qwen3 `enable_thinking: false/true` support) and `AudioLLMPredictor` with Left-Padding batched KV-Cache generation and multi-GPU `DistributedEvaluator`.

---

## Linux H200 Server Setup

```bash
# 1. Create Python 3.11+ environment with CUDA 12.x PyTorch
conda create -n audio_llm python=3.11 -y
conda activate audio_llm

# 2. Install PyTorch + torchaudio matching your CUDA version (e.g. CUDA 12.4+)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 3. Install framework dependencies (editable install)
pip install -e ".[metrics,webdataset,dev]"

# 4. (Recommended on H200) Install FlashAttention-2 & DeepSpeed
pip install flash-attn --no-build-isolation
pip install deepspeed
```

---

## Data Preparation

Supported dataset formats (registered in `DATASET_REGISTRY`, unified via `build_dataset()` / `build_dataloader()` in `src/data/__init__.py` for both training and evaluation):

| Format | Registry Name | Key Config Fields | Notes |
| :--- | :--- | :--- | :--- |
| **JSONL** | `"jsonl"` | `manifest_path`, optional `field_map` | Single manifest or weighted `manifests` |
| **HuggingFace / Parquet** | `"huggingface"` / `"hf"` | `path`, `subset`, `split`, `field_map` | Zero-copy in-memory audio loading (`{"array", "sampling_rate"}`) |
| **Kaldi** | `"kaldi"` | `data_dir` (`wav.scp`, `text`, `utt2dur`) | Standard Kaldi directory |
| **CSV / TSV** | `"csv"` / `"tsv"` | `manifest_path`, `field_map` | CommonVoice `.tsv` or custom CSVs |
| **WebDataset** | `"webdataset"` | `shards` (`.tar` glob / brace range) | >5000h sequential shard streaming |
| **Cross-Format Mixture** | `"mixture"` | `datasets: [{name, weight, ...}]` | Mixes ANY formats (e.g., local JSONL ZH + HF EN replay) |

### JSONL Example
Each line in `data/*.jsonl`:
```json
{"id": "utt_0001", "audio_path": "wavs/utt_0001.wav", "duration": 6.42, "prompt": "请将这段语音准确转录为中文。", "target": "今天天气很好"}
```

---

## `nvidia/canary-qwen-2.5b` Baseline Evaluation & Chinese Continual Fine-Tuning

Install NeMo SpeechLM2 on your Linux H200 server first:
```bash
pip install -e ".[datasets,metrics,webdataset,dev]"
pip install "nemo_toolkit[asr,tts] @ git+https://github.com/NVIDIA/NeMo.git"
```

### 1. Measure Baseline English WER & Chinese CER (Zero Fine-Tuning)
```bash
# English baseline directly on HuggingFace LibriSpeech test-clean (no JSONL conversion needed)
python scripts/eval.py \
  --model_cfg configs/model/canary_qwen_2.5b.yaml \
  --eval_data openslr/librispeech_asr --eval_format huggingface \
  --eval_subset clean --eval_split test \
  --metric wer \
  --output_dir outputs/canary_baseline_en/

# Chinese baseline on local JSONL / Kaldi / CSV test set
python scripts/eval.py \
  --model_cfg configs/model/canary_qwen_2.5b.yaml \
  --eval_data data/aishell_test.jsonl \
  --metric cer \
  --output_dir outputs/canary_baseline_zh/
```

### 2. Continual Chinese Fine-Tuning with English Replay (Preserves English LoRA)
```bash
python scripts/train.py \
  --model_cfg configs/model/canary_qwen_2.5b.yaml \
  --data_cfg configs/data/canary_zh_en_mix.yaml \
  --train_cfg configs/train/canary_zh_continual.yaml \
  --parallel_cfg configs/parallel/ddp.yaml
```

### 3. Re-Evaluate English WER & Chinese CER with Incremental Checkpoint
Add `--ckpt checkpoints/canary_zh_continual/best` to the two `scripts/eval.py` commands above to compare before vs. after with identical metric normalization.

---

## Multi-Stage Training Workflow

### Single H200 (1 GPU) or Multi-H200 (auto-detected)

```bash
# Stage 1: Modality Alignment (Adaptor only, Encoder & LLM frozen)
bash scripts/launch_train.sh

# Or invoke directly on 1x H200:
python scripts/train.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --data_cfg configs/data/asr_librispeech.yaml \
  --train_cfg configs/train/stage1_align.yaml \
  --parallel_cfg configs/parallel/ddp.yaml

# Stage 2: Instruction Fine-Tuning (Load Stage 1 Adaptor + Train Adaptor & Qwen3 LoRA)
torchrun --nproc_per_node=8 scripts/train.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --data_cfg configs/data/audio_qa_mix.yaml \
  --train_cfg configs/train/stage2_sft_lora.yaml \
  --parallel_cfg configs/parallel/ddp.yaml \
  --init_from checkpoints/stage1_align/best

# Stage 3: End-to-End Fine-Tuning (Unfreeze top 4 Encoder blocks + Full LLM FT)
torchrun --nproc_per_node=8 scripts/train.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --data_cfg configs/data/asr_librispeech.yaml \
  --train_cfg configs/train/stage3_full_ft.yaml \
  --parallel_cfg configs/parallel/deepspeed_zero2.yaml \
  --init_from checkpoints/stage2_sft_lora/best
```

Any config parameter can be overridden on the CLI via `--override`, e.g.:
```bash
--override data.sampler.max_audio_seconds_per_batch=360 train.grad_accum_steps=2
```

### TensorBoard Monitoring

```bash
tensorboard --logdir runs/ --port 6006
```

---

## Inference Demo & Distributed Evaluation

### Single-Audio CLI / Interactive Demo
```bash
python scripts/infer_demo.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --ckpt checkpoints/stage1_align/best \
  --audio assets/test_zh.wav \
  --prompt "请将这段语音准确转录为中文。"

# Interactive multi-turn Audio QA:
python scripts/infer_demo.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --ckpt checkpoints/stage2_sft_lora/best \
  --audio assets/test_zh.wav \
  --interactive
```

### Single/Multi-GPU Distributed Evaluation
```bash
torchrun --nproc_per_node=8 scripts/eval.py \
  --model_cfg configs/model/conformer_qwen3_1.7b.yaml \
  --ckpt checkpoints/stage1_align/best \
  --eval_data data/aishell_test.jsonl \
  --metric cer \
  --output_dir outputs/eval_aishell/
```
Generates `eval_results.jsonl`, `badcases.jsonl`, and `eval_summary.json`.

---

## Running Unit Tests

```bash
pytest tests/
```
