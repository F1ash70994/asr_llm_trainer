# TS-ASR 评测对比总表（Xiaomi-CocktailASR-1 论文 vs 实测 vs 自研 Stage 2）

> **维护说明**：本文档持久化记录论文《Xiaomi-CocktailASR-1 Technical Report》（arXiv:2609.11274v1）全部 14 个官方评测集以及扩展压测集的最新真实数据。所有实测值均严格区分口径，绝不混用不同采样规模或评测协议。
>
> - **当前自研主力模型**：`stage2_final`（`checkpoints/ts_stage2_ts_asr/final`，Whisper-Large-v3 Separate Conv + BERT `seg_id=0/1` + FrameStackMLP 4x + Qwen3-8B LoRA r=64，推理模式 `concat_mode=segment`）
> - **小米基线模型**：`Xiaomi-CocktailASR-1`（`/mnt/yanshuchang/lizhou/models/Xiaomi-CocktailASR-1`，推理模式 `concat_mode=concat`）
> - **最后更新**：2026-12-24

---

## 一、 论文官方 14 个评测集对照表（Tables 1–5）

### 1.1 合成多说话人基准（论文 Table 1 & Table 5，指标：TS-WER % ↓）

| 论文评测集 | 指标 | Xiaomi（论文 Std / CoT） | Xiaomi（实测） | 我们 Stage 2 (`final`) | 口径与状态 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LibriMix 2mix** | TS-WER ↓ | `4.11%` / `3.87%` | 待测 | 待测 | 官方 SNR 0~15dB，双说话人轮流作目标 |
| **LibriMix 3mix** | TS-WER ↓ | `12.29%` / `12.29%` | 待测 | 待测 | 论文 Table 5 精确值 `12.287% / 12.285%` |
| **LibriSpeechMix 2mix** | TS-WER ↓ | `2.90%` / `2.88%` | 待测 | 待测 | 官方随机起始时间偏移混合 |
| **LibriSpeechMix 3mix** | TS-WER ↓ | `4.91%` / `4.81%` | 待测 | 待测 | 官方随机起始时间偏移混合 |

### 1.2 真实场景多说话人会议基准（论文 Table 2，指标：TS-WER / TS-CER % ↓）

| 论文评测集 | 指标 | Xiaomi（论文） | Xiaomi（实测 Std） | 我们 Stage 2 (`final`) | 口径与状态 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **AMI-SDM**（英文远场单麦会议） | TS-WER ↓ | `21.81%` | 待测 | 待测 | 需下载 HF `edinburghcstr/ami (sdm/test)` |
| **AliMeeting-Far**（中文远场 8 麦，Ch 0） | TS-CER ↓ | `20.63%` | **Test**: **`19.86%`** *(FRR `0.01%`, RTF `0.0808`)*<br>**Eval**: **`14.86%`** *(FRR `0.00%`, RTF `0.0759`)* | **Test**: `61.79%` *(Non-empty `46.67%`, FRR `33.12%`, RTF `0.0167`)*<br>**Eval**: `49.41%` *(Non-empty `31.99%`, FRR `34.87%`, RTF `0.0106`)* | ✅ 全量 `Test_Ali` (N=16,356) & `Eval_Ali` (N=6,456)；小米 Test 实测 `19.86%` 高度对齐论文 `20.63%`；我方暴露近场 Ref→远场 Mix 严重误拒与复读短板 |

### 1.3 单说话人基准（论文 Table 3，指标：FRR % ↓ / Non-empty WER·CER % ↓）

| 论文评测集 | 指标 | Xiaomi（论文） | Xiaomi（实测 Std） | 我们 Stage 2 (`final`) | 口径与状态 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LibriSpeech** (`test-clean`) | FRR / Non-empty WER | `0.36%` / `1.73%` | **`0.37%` / `1.54%`** *(TS-WER `1.76%`, RTF `0.0968`)* | `1.49%` / `1.98%` *(TS-WER `3.39%`, RTF **`0.0090`**)* | ✅ 全量 `test-clean` **N=2,417**（小米实测 FRR `0.37%` 与论文 `0.36%` 严丝合缝） |
| **AliMeeting-Near**（中文近场头戴） | FRR / Non-empty CER | `0.38%` / `6.57%` | **Test**: **`0.00%` / `6.10%`** *(RTF `0.0610`)*<br>**Eval**: **`0.00%` / `5.06%`** *(RTF `0.0781`)* | **Test**: `1.42%` / `47.30%` *(TS-CER `47.38%`, RTF `0.0291`)*<br>**Eval**: `1.75%` / `12.59%` *(TS-CER `12.78%`, RTF `0.0117`)* | ✅ 全量 `Test_Ali` (N=16,356) & `Eval_Ali` (N=6,456)；小米 Test `6.10%` 高度对齐论文 `6.57%`；我方 Test Near 疑似触发复读循环待查 badcases |
| **AMI-IHM**（英文近场头戴） | FRR / Non-empty WER | `0.01%` / `8.89%` | 待测 | 待测 | 需下载 HF `edinburghcstr/ami (ihm/test)` |
| **WenetSpeech (meeting)** | FRR / Non-empty CER | `0%` / `5.81%` | 待测 | 待测 | 需下载 `wenet-e2e/WenetSpeech (TEST_MEETING)` |
| **CommonVoice (zh)** | FRR / Non-empty CER | `0.73%` / `4.95%` | 待测 | 待测 | 需下载 CommonVoice 中文测试集 |

### 1.4 负样本拒识基准（论文 Table 4，指标：RR % ↑）

| 论文评测集 | 指标 | Xiaomi（论文） | Xiaomi（实测 Std） | 我们 Stage 2 (`final`) | 口径与状态 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LibriSpeech Neg** | RR ↑ | `79.59%` | `79.60%` *(1,924/2,417, RTF `0.0412`)* | **`96.48%`** *(2,332/2,417, RTF **`0.0055`**)* | ✅ 全量 `test-clean` **N=2,417**（小米实测与论文仅差 `0.01%`！） |
| **Aishell Neg** | RR ↑ | `75.35%` | `75.20%` *(752/1,000, RTF `0.0269`)* | **`97.60%`** *(976/1,000, RTF **`0.0049`**)* | ✅ `AISHELL-1 test` **N=1,000**（小米实测与论文仅差 `0.15%`！） |
| **Chinese in-house Neg** | RR ↑ | `68.54%` | 不可测（未开源） | 不可测（未开源） | 小米内部私有集；开源真实替代见下表 `AISHELL-4 real_negative` |

---

## 二、 扩展实测对比表（论文未报，同口径正面 PK）

### 2.1 总体指标总览

| 实测评测集 | 样本数 | 指标 | 模型 | TS-ERR (%) ↓ | Non-empty ERR (%) ↓ | FRR (%) ↓ | RR (%) ↑ | RTF ↓ |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`ts_eval_aishell`**（中文 10 场景） | 1,000 | `ts_cer` | `Qwen3-ASR-1.7B` | 50.97% | 50.97% | 0.00% | 0.00% | 0.0151 |
| **`ts_eval_aishell`**（中文 10 场景） | 1,000 | `ts_cer` | `Xiaomi-CocktailASR-1 (std)` | 14.36% | **7.37%** | 9.44% | 75.00% | 0.0663* |
| **`ts_eval_aishell`**（中文 10 场景） | 1,000 | `ts_cer` | `Xiaomi-CocktailASR-1 (cot)` | 16.65% | 14.04% | 3.67% | 76.00% | 0.7276* |
| **`ts_eval_aishell`**（中文 10 场景） | 1,000 | `ts_cer` | **自研 `stage2_final`** | **11.86%** | 11.78% | **0.11%** | **98.00%** | **0.0082** |
| **`ts_eval_librispeech`**（英文 10 场景） | 1,000 | `ts_wer` | `Qwen3-ASR-1.7B` | 41.95% | 41.95% | 0.00% | 0.00% | 0.0176 |
| **`ts_eval_librispeech`**（英文 10 场景） | 1,000 | `ts_wer` | `Xiaomi-CocktailASR-1 (std)` | **6.03%** | **5.99%** | **0.11%** | 77.00% | 0.1413* |
| **`ts_eval_librispeech`**（英文 10 场景） | 1,000 | `ts_wer` | `Xiaomi-CocktailASR-1 (cot)` | 6.19% | 6.18% | **0.11%** | 79.00% | 0.6944* |
| **`ts_eval_librispeech`**（英文 10 场景） | 1,000 | `ts_wer` | **自研 `stage2_final`** | 8.13% | 6.61% | 3.33% | **99.00%** | **0.0127** |
| **`AISHELL-4 real`**（真实 8 麦远场会议） | 3,877 | `ts_cer` | `Xiaomi-CocktailASR-1 (std)` | 67.97% | 67.97% | **0.03%** | 0.37% | 0.0423 |
| **`AISHELL-4 real`**（真实 8 麦远场会议） | 3,877 | `ts_cer` | **自研 `stage2_final`** | **24.47%** | **23.55%** | 3.02% | **58.82%** | **0.0108** |
| **`VoxPopuli EN OOD`**（100% 跨源盲测） | 1,000 | `ts_wer` | `Xiaomi-CocktailASR-1 (std)` | 35.92% | 35.74% | **0.67%** | 29.00% | 0.0488 |
| **`VoxPopuli EN OOD`**（100% 跨源盲测） | 1,000 | `ts_wer` | **自研 `stage2_final`** | **13.13%** | **12.58%** | 1.44% | **80.00%** | **0.0101** |

> \* 注：带 `*` 的 RTF 是在早期 2×20GB 卡 `device_map="auto"` 串行条件下测得；`AISHELL-4 real` 与 `VoxPopuli EN OOD` 为同台 H200、同 `NPROC=2`、同 `batch_size=16` 公平实测（同硬件下我们比小米 `std` 快 **3.9~4.8 倍**）。

### 2.2 关键细分场景对比

#### A. 真实远场会议 `AISHELL-4 real`（3,877 条）

| Scenario | N | Xiaomi (`std`) TS-CER ↓ | 自研 `stage2_final` TS-CER ↓ | Xiaomi (`std`) RR ↑ | 自研 `stage2_final` RR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `real_single` | 595 | **9.26%** | 13.84% | — | — |
| `real_multi_turn` | 574 | 71.17% | **23.44%** | — | — |
| `real_overlap` | 2,436 | 93.16% | **29.35%** | — | — |
| `real_negative` | 272 | — | — | 0.37% | **58.82%** |

#### B. 100% 跨源盲测 `VoxPopuli EN OOD`（1,000 条）

| Scenario | N | Xiaomi (`std`) TS-WER ↓ | 自研 `stage2_final` TS-WER ↓ |
| :--- | :---: | :---: | :---: |
| `single_speaker` | 100 | 20.20% | **6.50%** |
| `mix_2spk_5db` / `0db` | 100 / 100 | 10.90% / 20.77% | **7.52% / 7.76%** |
| `mix_2spk_neg5db` / `neg10db` | 100 / 100 | 33.94% / 61.69% | **9.09% / 14.70%** |
| `mix_3spk_5db` / `0db` | 100 / 100 | 14.71% / 22.30% | **10.78% / 14.01%** |
| `mix_3spk_neg5db` / `neg10db` | 100 / 100 | 49.61% / 92.79% | **19.56% / 29.66%** |
| `negative` (RR ↑) | 100 | 29.00% | **80.00%** |

#### C. 合成 10 场景压测（`ts_eval_aishell` & `ts_eval_librispeech`）

| Scenario | 中文 Xiaomi (`std`) ↓ | 中文自研 `stage2_final` ↓ | 英文 Xiaomi (`std`) ↓ | 英文自研 `stage2_final` ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `single_speaker` | **1.30%** | 2.26% | **1.95%** | 2.29% |
| `mix_2spk_5db` / `0db` | 2.41% / **4.14%** | **2.28%** / 6.79% | **2.80% / 2.87%** | 2.89% / **2.87%** |
| `mix_2spk_neg5db` / `neg10db` | 10.87% / 27.31% | **6.88% / 19.44%** | **3.80%** / 5.10% | 8.66% / **4.93%** |
| `mix_3spk_5db` / `0db` | **3.58% / 8.90%** | 6.09% / 10.26% | **3.02% / 4.24%** | 4.51% / 9.09% |
| `mix_3spk_neg5db` / `neg10db` | 24.03% / 45.98% | **18.06% / 34.05%** | **10.05% / 19.94%** | 14.23% / 24.68% |
| `negative` (RR ↑) | 75.00% | **98.00%** | 77.00% | **99.00%** |

#### D. `AliMeeting-Far`（Ch 0）细分场景对比（`Eval_Ali` N=6,456 & `Test_Ali` N=16,356）

| Split & Scenario | N | Xiaomi (`std`) TS-CER ↓ | Xiaomi (`std`) FRR ↓ | 自研 `stage2_final` TS-CER ↓ | 自研 `stage2_final` Non-empty ↓ | 自研 `stage2_final` FRR ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Eval_Ali` · `overlap` | 4,675 | **17.84%** | **0.00%** | 56.78% | 38.70% | 42.52% |
| `Eval_Ali` · `single` | 1,781 | **5.58%** | **0.00%** | 26.46% | 14.98% | 14.77% |
| `Test_Ali` · `overlap` | 11,224 | **26.47%** | **0.00%** | 76.50% | 64.96% | 41.05% |
| `Test_Ali` · `single` | 5,132 | **4.53%** | **0.02%** | 27.63% | 12.07% | 15.78% |

---

## 三、 更新日志

- **2026-12-25（第 3 次更新）**：回填 `AliMeeting-Far (Ch 0)` 与 `AliMeeting-Near` 全量 `Eval_Ali` (N=6,456) / `Test_Ali` (N=16,356) 实测结果。小米实测 `Test_Ali Far = 19.86%`（论文 `20.63%`）、`Test_Ali Near = 6.10%`（论文 `6.57%`），再次完美复现论文；同时暴露我方 Stage 2 两大致命根因待核验：（1）`prepare_real_ts_data.py` 疑似因同一 `Rxxxx_Mxxxx_MSxxx` 命名不匹配导致训练期漏掉 AliMeeting 或漏配近场 Ref；（2）`Test_Ali Near` 疑似因 `repetition_penalty=1.0` 出现长复读循环拉爆 CER 至 `47.38%`。
- **2026-12-24（第 2 次更新）**：回填论文 Table 3 / Table 4 全量实测结果：`LibriSpeech`（N=2,417）、`LibriSpeech Neg`（N=2,417）、`Aishell Neg`（N=1,000），小米实测值与论文误差均在 `0.01%~0.19%` 内；`AliMeeting` 因目录/文件名未匹配导致生成 0 条，待修复重跑。
- **2026-12-24（初始版本）**：初始化总表，录入论文全部 14 项官方数字与已实测的 `ts_eval_aishell`、`ts_eval_librispeech`、`AISHELL-4 real`、`VoxPopuli EN OOD` 结果。
