# TS-ASR 评测对比总表（Xiaomi-CocktailASR-1 论文 vs 实测 vs 自研 Stage 2 / 2.5）

> **维护说明**：本文档持久化记录论文《Xiaomi-CocktailASR-1 Technical Report》（arXiv:2609.11274v1）全部 14 个官方评测集以及扩展压测集的最新真实数据。所有实测值均严格区分口径，绝不混用不同采样规模或评测协议。
>
> - **当前自研主力模型**：
>   - `stage2_final`（`checkpoints/ts_stage2_ts_asr/final`，Whisper-Large-v3 Separate Conv + BERT `seg_id=0/1` + FrameStackMLP 4x + Qwen3-8B LoRA r=64，推理模式 `concat_mode=segment`）
>   - `stage2_5_ep1`（`checkpoints/ts_stage2_5_refine/step_0006000`，热启自 `stage2_final`，完成 1 Epoch 跨通道会议+低拒识精修，LR 尚未完全退火）
> - **小米基线模型**：`Xiaomi-CocktailASR-1`（`/mnt/yanshuchang/lizhou/models/Xiaomi-CocktailASR-1`，推理模式 `concat_mode=concat`）
> - **最后更新**：2026-12-28

---

## 一、 论文官方 14 个评测集对照表（Tables 1–5）

### 1.1 合成多说话人基准（论文 Table 1 & Table 5，指标：TS-WER % ↓）

| 论文评测集 | 指标 | Xiaomi（论文 Std / CoT） | Xiaomi（实测 Std） | 我们 Stage 2 (`final`) | Stage 2.5 Ep1 (`step_6000`) | 口径与状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **LibriMix 2mix** | TS-WER ↓ | `4.11%` / `3.87%` | **`4.55%`** *(Non-empty `4.52%`, FRR `0.10%`, RTF `0.0679`)* | `7.13%` *(Non-empty **`3.66%`**, FRR `4.50%`, RTF `0.0123`)* | `7.02%` *(Non-empty `5.25%`, FRR `2.10%`, RTF **`0.0080`**)* | ✅ N=1,000；Ep1 将 FRR 腰斩（`4.50%→2.10%`），但因干净 LibriSpeech 占比偏低且 LR 未退火，Non-empty 暂升至 `5.25%`，待 Ep2 退火拉回 `<4.4%` |
| **LibriMix 3mix** | TS-WER ↓ | `12.29%` / `12.29%` | **`14.88%`** *(Non-empty `14.88%`, FRR `0.00%`, RTF `0.0580`)* | `16.82%` *(Non-empty **`13.30%`**, FRR `6.67%`, RTF **`0.0130`**)* | 待 Ep2 完结全测 | ✅ N=1,500（500 混音×3 人轮流作目标，0~15dB） |
| **LibriSpeechMix 2mix** | TS-WER ↓ | `2.90%` / `2.88%` | **`2.55%`** *(Non-empty `2.44%`, FRR `0.30%`, RTF `0.0578`)* | `4.95%` *(Non-empty `2.50%`, FRR `3.40%`, RTF **`0.0116`**)* | 待 Ep2 完结全测 | ✅ N=1,000（500 混音×2 人随机起始偏移） |
| **LibriSpeechMix 3mix** | TS-WER ↓ | `4.91%` / `4.81%` | **`5.04%`** *(Non-empty `4.97%`, FRR `0.13%`, RTF `0.0467`)* | `9.84%` *(Non-empty `6.79%`, FRR `5.07%`, RTF **`0.0103`**)* | 待 Ep2 完结全测 | ✅ N=1,500（小米实测 `5.04%` 精确复现论文 `4.91%`） |

### 1.2 真实场景多说话人会议基准（论文 Table 2，指标：TS-WER / TS-CER % ↓）

| 论文评测集 | 指标 | Xiaomi（论文） | Xiaomi（实测 Std） | 我们 Stage 2 (`final`) | Stage 2.5 Ep1 (`step_6000`) | 口径与状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **AMI-SDM**（英文远场单麦会议） | TS-WER ↓ | `21.81%` | `18.73%` *(Non-empty `18.06%`, FRR `4.42%`, RTF `0.1035`)* | `31.92%` *(Non-empty `28.55%`, FRR `19.05%`, RTF `0.0128`)* | **`18.06%`** *(Non-empty **`17.75%`**, FRR **`2.04%`**, RR `82.30%`, RTF **`0.0081`**)* | 🔥 **反超小米！** 全量 `test` N=12,334；较 Stage 2 暴降 **-13.86pp**，FRR 比小米低一半以上，速度快 **12.8×** |
| **AliMeeting-Far**（中文远场 8 麦，Ch 0） | TS-CER ↓ | `20.63%` | **Test**: **`19.86%`** *(FRR `0.01%`, RTF `0.0808`)*<br>**Eval**: **`14.86%`** *(FRR `0.00%`, RTF `0.0759`)* | **Test**: `52.57%` *(Non-empty `33.79%`, FRR `33.12%`, RTF `0.0101`)*<br>**Eval**: `48.25%` *(Non-empty `30.44%`, FRR `34.87%`, RTF `0.0091`)* | **Eval**: `21.16%` *(Non-empty `21.14%`, FRR **`0.06%`**, RTF **`0.0104`**)*<br>**Test**: 待 Ep2 全测 | 🔥 **单 Epoch 暴降 -27.09pp！** FRR 从 `34.87%` 清零到 **`0.06%`**，仅看 1 遍 AliMeeting 且未退火，Ep2 补看第 2 遍+退火有望迫近小米 |

### 1.3 单说话人基准（论文 Table 3，指标：FRR % ↓ / Non-empty WER·CER % ↓）

| 论文评测集 | 指标 | Xiaomi（论文） | Xiaomi（实测 Std） | 我们 Stage 2 (`final`) | 口径与状态 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LibriSpeech** (`test-clean`) | FRR / Non-empty WER | `0.36%` / `1.73%` | **`0.37%` / `1.54%`** *(TS-WER `1.76%`, RTF `0.0968`)* | `1.49%` / `1.98%` *(TS-WER `3.39%`, RTF **`0.0090`**)* | ✅ 全量 `test-clean` **N=2,417**（小米实测 FRR `0.37%` 与论文 `0.36%` 严丝合缝） |
| **AliMeeting-Near**（中文近场头戴） | FRR / Non-empty CER | `0.38%` / `6.57%` | **Test**: **`0.00%` / `6.10%`** *(RTF `0.0610`)*<br>**Eval**: **`0.00%` / `5.06%`** *(RTF `0.0781`)* | **Test**: `1.42%` / `17.38%` *(TS-CER `17.51%`, RTF **`0.0081`**)*<br>**Eval**: `1.75%` / `10.61%` *(TS-CER `10.81%`, RTF **`0.0086`**)* | ✅ 全量 `Test_Ali` (N=16,356) & `Eval_Ali` (N=6,456)；开防复读后 `Test Near` 从 `47.38%` 骤降到 `17.51%`，RTF 快 7.5~9.1 倍 |
| **AMI-IHM**（英文近场头戴） | FRR / Non-empty WER | `0.01%` / `8.89%` | **`0.68%` / `7.60%`** *(TS-WER `7.72%`, RTF `0.1131`)* | `5.76%` / `14.34%` *(TS-WER `15.17%`, RTF **`0.0190`**)* | ✅ 全量 `test` **N=12,334**；我方未训 AMI 会议短口语，速度比小米快 **6.0×** |
| **WenetSpeech (meeting)** | FRR / Non-empty CER | `0%` / `5.81%` | `8.27%` / `5.56%` *(TS-CER `10.22%`, RTF `0.0518`)* | `79.78%` / `50.56%` *(TS-CER `89.46%`, RTF **`0.0111`**)* | ⚠️ **口径失效提醒（N=8,369）**：公开 `TEST_MEETING` 无说话人 ID，脚本退化按视频 `aid` 配 `ref` 导致 ~80% 样本实为**跨人负样本**（我方高拒识模型忠实拒识了 79.78%；论文 Table 3 连 Gemini-2.5-pro 的 FRR 都是 `0%`，说明论文未配跨句 `ref`） |
| **CommonVoice (zh)** | FRR / Non-empty CER | `0.73%` / `4.95%` | `2.04%` / **`3.73%`** *(TS-CER `5.57%`, RTF `0.0467`)* | **`0.52%`** / `10.37%` *(TS-CER `10.87%`, RTF **`0.0105`**)* | ✅ 全量 `zh-CN test` **N=10,301**（按 `client_id` 严格同人异句配 `ref`）；我方 FRR `0.52%` 优于小米 `2.04%`、速度快 **4.4×**，短板在多元口音/书面词 CER |

### 1.4 负样本拒识基准（论文 Table 4，指标：RR % ↑）

| 论文评测集 | 指标 | Xiaomi（论文） | Xiaomi（实测 Std） | 我们 Stage 2 (`final`) | Stage 2.5 Ep1 (`step_6000`) | 口径与状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **LibriSpeech Neg** | RR ↑ | `79.59%` | `79.60%` *(1,924/2,417, RTF `0.0412`)* | **`96.48%`** *(2,332/2,417, RTF **`0.0055`**)* | `86.93%` *(2,101/2,417, RTF `0.0073`)* | ✅ 全量 `test-clean` N=2,417；Ep1 在 FRR 暴降后仍高出小米 **+7.33pp** |
| **Aishell Neg** | RR ↑ | `75.35%` | `75.20%` *(752/1,000, RTF `0.0269`)* | **`97.60%`** *(976/1,000, RTF **`0.0049`**)* | 待 Ep2 完结全测 | ✅ `AISHELL-1 test` N=1,000 |
| **Chinese in-house Neg** | RR ↑ | `68.54%` | 不可测（未开源） | 不可测（未开源） | 不可测（未开源） | 小米内部私有集；开源真实替代见下表 `AISHELL-4 real_negative` |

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

#### D. `AliMeeting-Far`（Ch 0）细分场景对比（`Eval_Ali` N=6,456 & `Test_Ali` N=16,356，已开防复读）

| Split & Scenario | N | Xiaomi (`std`) TS-CER ↓ | Stage 2 (`final`) TS-CER ↓ *(FRR)* | Stage 2.5 Ep1 (`step_6000`) TS-CER ↓ *(FRR)* |
| :--- | :---: | :---: | :---: | :---: |
| `Eval_Ali` · `overlap` | 4,675 | **17.84%** *(0.00%)* | 55.15% *(42.52%)* | **24.74%** *(**0.09%**)* |
| `Eval_Ali` · `single` | 1,781 | **5.58%** *(0.00%)* | 26.81% *(14.77%)* | **10.02%** *(**0.00%**)* |
| `Test_Ali` · `overlap` | 11,224 | **26.47%** *(0.00%)* | 63.28% *(41.05%)* | 待 Ep2 完结全测 |
| `Test_Ali` · `single` | 5,132 | **4.53%** *(0.02%)* | 27.70% *(15.78%)* | 待 Ep2 完结全测 |

#### E. `AMI-SDM`（英文真实远场单麦会议）细分场景对比（N=12,334）

| Scenario | N | Xiaomi (`std`) TS-WER ↓ *(FRR)* | Stage 2 (`final`) TS-WER ↓ *(FRR)* | Stage 2.5 Ep1 (`step_6000`) TS-WER ↓ *(FRR)* |
| :--- | :---: | :---: | :---: | :---: |
| `overlap` | 8,234 | 23.74% *(5.52%)* | 39.16% *(24.27%)* | **22.40%** *(**2.44%**)* |
| `single` | 4,100 | **10.94%** *(2.25%)* | 20.67% *(8.85%)* | 11.33% *(**1.27%**)* |

---

## 三、 更新日志

- **2026-12-28（第 10 次更新 — Stage 2.5 Ep1 `step_0006000` 4 项核心摸底捷报！）**：
  - **`AMI-SDM`（N=12,334）直接反超小米！**：总 TS-WER 从 Stage 2 的 `31.92%` 暴降 **-13.86pp** 至 **`18.06%`**（优于小米实测 `18.73%` & 论文 `21.81%`），其中 `overlap` `22.40%` 击败小米 `23.74%`，FRR 从 `19.05%` 降至 **`2.04%`**（不足小米 `4.42%` 一半），RTF `0.0081` 比小米快 **12.8×**！
  - **`AliMeeting-Far Eval`（N=6,456）单 Epoch 暴降 -27.09pp！**：TS-CER 从 `48.25%` 跌到 **`21.16%`**，FRR 从 `34.87%` 几乎清零至 **`0.06%`**（仅看 1 遍 AliMeeting 且 LR 尚未退火，Ep2 补看第 2 遍 + 余弦退火后将进一步迫近小米 `14.86%`）。
  - **`LibriSpeech Neg`（N=2,417）**：RR 稳在 **`86.93%`**，仍领先小米 `79.60%` **+7.33pp**。
  - **`LibriMix 2mix`（N=1,000）**：FRR 腰斩（`4.50%→2.10%`），但因 Ep1 中干净 LibriSpeech 占比偏低且 LR 停在半山腰，Non-empty 暂升至 `5.25%`（总分 `7.02%`），恰恰指明了 Ep2 提速收尾的最佳配比（AMI 降为 `weight: 1.0`、扩回 LibriSpeech-PC 干净英文 + `neg_prob: 0.02` + 余弦退火）。

- **2026-12-27（第 9 次更新 — 论文 13 项公开基准 100% 闭环！）**：回填最后 2 项中文单人基准 `CommonVoice (zh)`（N=10,301）与 `WenetSpeech (meeting)`（N=8,369）。`CommonVoice (zh)` 我方 `FRR=0.52%`（优于小米 `2.04%`）、速度快 4.4×，但多口音/书面词 `Non-empty CER=10.37%` 落后于小米 `3.73%`；同时核实 `WenetSpeech TEST_MEETING` 公开集缺少说话人 ID 导致按 `aid` 配 `ref` 产生 ~80% 误配负样本（需以 `mix_only` 或同人聚类口径重测方具可比性）。至此论文全部 13 项公开基准 + 4 项扩展压测（共 17 套）全部测试完毕！
- **2026-12-27（第 8 次更新）**：回填论文 Table 2 `AMI-SDM`（N=12,334）与 Table 3 `AMI-IHM`（N=12,334）全量实测结果（小米实测 `AMI-SDM 18.73% / IHM 7.60%` 均略优于论文 `21.81% / 8.89%`；我方未训过 AMI，实测 `SDM 31.92% / IHM 15.17%`，速度比小米快 6~8×）。至此论文 13 项公开基准已完成 **11 项**（仅剩第 3 批 `WenetSpeech meeting` 与 `CommonVoice zh` 尚未跑）。
- **2026-12-26（第 7 次更新）**：补全 `LibriSpeechMix 3mix` 我方实测（`TS-WER 9.84%`, `Non-empty 6.79%`, `FRR 5.07%`, `RTF 0.0103`），**论文 Table 1 全部 4 项现已 100% 测完**。
- **2026-12-26（第 6 次更新）**：回填 `LibriSpeechMix 3mix`（N=1,500）小米实测 `5.04%`（高度复现论文 `4.91%`）；仅剩我方 `librispeechmix_3mix_stage2_final` 待补跑 3 分钟。
- **2026-12-26（第 5 次更新）**：回填论文 Table 1 合成多说话人基准 3 项（`LibriMix 2mix` N=1,000、`LibriMix 3mix` N=1,500、`LibriSpeechMix 2mix` N=1,000）。重大发现：在 3 项上我方 Stage 2 的 **纯识别精度 `Non-empty WER`（`3.66% / 13.30% / 2.50%`）与高错样本数均已超越或打平小米最终版（`4.52% / 14.88% / 2.44%`）**，总分落后唯一原因是拒识阈值过于激进（`FRR = 3.4%~6.7%`，对应 `RR = 96.5%~97.6%`）。
- **2026-12-26（第 4 次更新）**：开启防复读（`repetition_penalty=1.1, no_repeat_ngram_size=6`）重测 `AliMeeting`：`Test_Ali Near` 从 `47.38% → 17.51%`（RTF 提速 3.6× 至 `0.0081`），`Eval_Ali Near` 从 `12.78% → 10.81%`，`Test_Ali Far` 从 `61.79% → 52.57%`（Non-empty `33.79%`）。同时修复 `prepare_real_ts_data.py` 召回 `72,705` 条 AliMeeting 远近场训练数据（`all_real_train.jsonl` 扩充至 `193,889` 条）。
- **2026-12-25（第 3 次更新）**：回填 `AliMeeting-Far (Ch 0)` 与 `AliMeeting-Near` 全量 `Eval_Ali` (N=6,456) / `Test_Ali` (N=16,356) 实测结果。小米实测 `Test_Ali Far = 19.86%`（论文 `20.63%`）、`Test_Ali Near = 6.10%`（论文 `6.57%`），再次完美复现论文；同时暴露我方 Stage 2 两大致命根因待核验：（1）`prepare_real_ts_data.py` 疑似因同一 `Rxxxx_Mxxxx_MSxxx` 命名不匹配导致训练期漏掉 AliMeeting 或漏配近场 Ref；（2）`Test_Ali Near` 疑似因 `repetition_penalty=1.0` 出现长复读循环拉爆 CER 至 `47.38%`。
- **2026-12-24（第 2 次更新）**：回填论文 Table 3 / Table 4 全量实测结果：`LibriSpeech`（N=2,417）、`LibriSpeech Neg`（N=2,417）、`Aishell Neg`（N=1,000），小米实测值与论文误差均在 `0.01%~0.19%` 内；`AliMeeting` 因目录/文件名未匹配导致生成 0 条，待修复重跑。
- **2026-12-24（初始版本）**：初始化总表，录入论文全部 14 项官方数字与已实测的 `ts_eval_aishell`、`ts_eval_librispeech`、`AISHELL-4 real`、`VoxPopuli EN OOD` 结果。
