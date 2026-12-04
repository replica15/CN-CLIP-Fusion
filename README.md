# CN-CLIP-Fusion

面向电商素材库的**低资源中文图文双向检索与融合重排系统**。项目以
Chinese-CLIP ViT-B/16 和 Flickr30K-CN 为基础，逐步实现文本侧 LoRA、Top-50
重排、listwise 学习、硬负样例、双塔残差融合与结构化属性负实验。

课程：多模态信息处理

GPU：NVIDIA GeForce RTX 4060 Laptop 8 GB

## 项目简介

系统保留 Chinese-CLIP 双塔作为高召回第一阶段，在 Top-50 候选上训练轻量级
门控重排器，并将重排分数与双塔先验进行逐查询标准化融合。

主要目标：

- 在 8 GB 显存内完成可复现的中文图文检索训练与评测；
- 比较 BCE、listwise、硬负样例和双塔残差融合；
- 使用验证集完成所有选型，测试集只用于固定模型的最终报告；
- 明确报告负结果、统计不确定性和错误类型。

## 核心结果

测试集 R@1 从 E0 零样本的 **62.38 / 74.00** 提升至 E5 主方法的
**72.7733 / 88.1667**（文搜图 / 图搜文，三种子均值）。

![Retrieval progress](results/metrics_comparison.png)

| 阶段 | 方法 | 状态 | T2I R@1 | I2T R@1 | 双向宏召回 |
|---|---|---|---:|---:|---:|
| E0 | Chinese-CLIP 零样本双塔 | 完成 | 62.38 | 74.00 | 82.42 |
| E1 | 文本侧 LoRA | 完成 | 69.54 | 86.00 | 89.86 |
| E2 | Top-50 门控 MLP + BCE | 完成，负结果 | 69.28 | 85.90 | 89.41 |
| E3 | Top-50 listwise softmax | 完成 | 72.0533 | 87.4667 | 90.5222 |
| E4 | 排名偏置硬负样例 | 完成 | 72.3400 | 88.0000 | 90.7778 |
| E5 | E4 + E1 双塔先验残差融合 | **主方法** | **72.7733** | **88.1667** | **90.9122** |
| E6 | caption 结构化属性残差 | 完成，拒绝 | — | — | — |

E6 在验证集选择 β=0，因此未准备或评测测试集；E5 保持最终主方法。
机器可读结果见 [results/experiments_summary.csv](results/experiments_summary.csv)。

## 项目结构

<pre>
CN-CLIP-Fusion/
├── src/cn_clip_fusion/          # 核心 Python 模块（E0-E6）
├── scripts/                     # 数据准备、训练、评测、汇总入口
├── tests/                       # 23 项自动化测试
├── docs/                        # 实验报告、交接文档、方案 PDF、结果 JSON
├── artifacts/                   # 适配器、重排器与融合配置
├── results/                     # 人工可读结果表和对比图
├── code/vendor/Chinese-CLIP/    # 官方代码与许可证
├── datasets/Flickr30k-CN/       # 数据说明与校验清单
├── pretrained_weights/          # 权重说明与校验清单
├── contribution.txt             # 成员与分工说明
├── requirements.txt             # 核心依赖
├── requirements-lock.txt        # 完整环境锁文件
├── THIRD_PARTY.md               # 第三方组件说明
└── README.md
</pre>

<code>experiments/</code>、<code>logs/</code>、完整数据集和预训练权重由
<code>.gitignore</code> 排除。仓库只保留代码、文档、结果和小型模型工件。

## 代码与文件说明

| 文件 | 作用 |
|---|---|
| <code>src/cn_clip_fusion/e0.py</code> | Chinese-CLIP 特征、Top-K 检索和指标 |
| <code>src/cn_clip_fusion/e1.py</code> | 文本侧 LoRA 训练与评测 |
| <code>src/cn_clip_fusion/e2.py</code> | Top-50 候选、门控 MLP 和 BCE |
| <code>src/cn_clip_fusion/e3.py</code> | listwise softmax 训练与选点 |
| <code>src/cn_clip_fusion/e4.py</code> | 排名偏置硬负样例 |
| <code>src/cn_clip_fusion/e5.py</code> | 双塔先验残差融合 |
| <code>src/cn_clip_fusion/e6.py</code> | 结构化属性抽取和负实验 |
| <code>src/cn_clip_fusion/closeout.py</code> | 固定模型 rank 变化分析 |
| <code>scripts/check_assets.py</code> | 数据、权重与 LMDB 校验 |
| <code>scripts/run_smoke_tests.py</code> | 运行全部自动化测试 |
| <code>scripts/select_e5_residual.py</code> | E5 融合权重验证集选型 |
| <code>scripts/finalize_closeout.py</code> | 结项文件、JSON、链接和语义校验 |

## 环境要求

- Python 3.9
- PyTorch 1.12.1+cu113
- torchvision 0.13.1+cu113
- Transformers 4.30.2
- timm 1.0.27
- PEFT 0.4.0
- CUDA 可用，显存建议 8 GB

环境细节见 [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) 和
[PROJECT_STATUS.md](PROJECT_STATUS.md)。

PEFT 0.4.0 的元数据要求 <code>torch&gt;=1.13</code>，但项目已在 torch 1.12.1
上完成 E1-E6 的训练、保存、加载和评测。兼容差异见
[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)。

## 数据集与权重

Flickr30K-CN：

- train：29,783 images / 148,915 pairs
- valid：1,000 images / 5,000 pairs
- test：1,000 images / 5,000 pairs
- 原始包 SHA-256：
  <code>9980372e81437eaed30dd7145c886fe3a50e537345d4ca44cebf8ab9febb1ee0</code>

数据说明见 [datasets/Flickr30k-CN/README.md](datasets/Flickr30k-CN/README.md)。
完整数据和 ViT-B/16 权重未提交到 Git，需按文档准备或从交付归档恢复。

## 快速开始

### 1. 克隆仓库

<pre>
git clone https://github.com/replica15/CN-CLIP-Fusion.git
cd CN-CLIP-Fusion
</pre>

### 2. 安装依赖

<pre>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
</pre>

### 3. 准备数据与权重

按 [datasets/Flickr30k-CN/README.md](datasets/Flickr30k-CN/README.md) 放置数据，
并将 ViT-B/16 权重放到：

<pre>
pretrained_weights/chinese-clip-vit-b16/clip_cn_vit-b-16.pt
</pre>

### 4. 校验环境

<pre>
.\.venv\Scripts\python.exe scripts\check_assets.py
.\.venv\Scripts\python.exe scripts\run_smoke_tests.py
</pre>

最新验证结果：**23 项测试通过，8.610 秒**。

### 5. 关键实验入口

<pre>
# E0 零样本基线
.\.venv\Scripts\python.exe scripts\run_e0.py --split test --batch-size 32 --device cuda

# E5 验证集选型
.\.venv\Scripts\python.exe scripts\select_e5_residual.py

# E5 固定权重评测
.\.venv\Scripts\python.exe scripts\evaluate_e5.py --seed 42 --weight 0.20 --splits valid,test

# E5 多种子汇总与错误分析
.\.venv\Scripts\python.exe scripts\summarize_e5_seeds.py
.\.venv\Scripts\python.exe scripts\analyze_e5_errors.py
</pre>

完整 E0-E6 命令、每一步运行结果和输出路径见
[docs/CLOSEOUT_RUNBOOK.md](docs/CLOSEOUT_RUNBOOK.md)。

## 实验结论

- **E1**：文本 LoRA 显著提升双向检索。
- **E2**：pointwise BCE 直接替换双塔分数不稳定，作为负结果保留。
- **E3**：listwise softmax 明显优于 BCE 和单独双塔重排。
- **E4**：硬负样例对 E3 呈一致性正向信号，但三种子配对区间仍跨零。
- **E5**：双塔先验残差融合成为最终主方法；文搜图较稳定，图搜文增益较温和。
- **E6**：结构化 caption 属性覆盖率为 94.9%，但所有非零 β 都降低验证集宏召回，
  因此拒绝采用且不评测测试集。

## 错误分析

固定的 seed-42 E5 主模型在测试集上：

文搜图相对 E1：

- 改善 746 条
- 不变 3,789 条
- 退化 465 条
- Top-1 纠正 323 条，误伤 163 条

图搜文相对 E1：

- 改善 79 条
- 不变 872 条
- 退化 49 条
- Top-1 纠正 48 条，误伤 28 条

详见 [docs/E5_ERROR_ANALYSIS.md](docs/E5_ERROR_ANALYSIS.md)。

## 报告与文档

- 最终方案 PDF：[docs/CN-CLIP-Fusion_V2_Proposal.pdf](docs/CN-CLIP-Fusion_V2_Proposal.pdf)
- 当前项目状态：[PROJECT_STATUS.md](PROJECT_STATUS.md)
- 实验索引：[docs/EXPERIMENT_INDEX.md](docs/EXPERIMENT_INDEX.md)
- 完整时间线：[docs/PROJECT_TIMELINE.md](docs/PROJECT_TIMELINE.md)
- 验证记录：[docs/VERIFICATION.md](docs/VERIFICATION.md)
- 已知问题：[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)
- E5 实现级交接：[docs/E5_HANDOFF.md](docs/E5_HANDOFF.md)
- E6 实现级交接：[docs/E6_HANDOFF.md](docs/E6_HANDOFF.md)
- 结项运行手册：[docs/CLOSEOUT_RUNBOOK.md](docs/CLOSEOUT_RUNBOOK.md)

## 模型工件

- E1 LoRA：<code>artifacts/adapters/e1_text_lora/final.pt</code>
- E2 BCE：<code>artifacts/rerankers/e2_bce/final.pt</code>
- E3 listwise：<code>artifacts/rerankers/e3_listwise/</code>
- E4 hard-negative：<code>artifacts/rerankers/e4_hard_negatives/</code>
- E5 最终配置：<code>artifacts/fusion/e5_residual/config.json</code>
- E6 拒绝配置：<code>artifacts/fusion/e6_attributes/config.json</code>

## 已知限制

- E3-E5 只有三个随机种子，置信区间仍较宽。
- E5 图搜文 R@1 和总体宏召回的提升区间跨零。
- E5 图搜文 R@10 三种子均值仍略低于 E1。
- 训练候选的 Top-50 召回低于评测候选召回。
- 完整复现依赖外部大数据、预训练权重和兼容 CUDA 环境。
- E6 是负实验，没有测试集结果，不应补做追溯性 test 调参。

## 贡献说明

见 [contribution.txt](contribution.txt)。当前可从仓库确认的 GitHub 账号为
<code>replica15</code>；其他成员姓名、课程学期和具体分工需由项目组补充。

## 许可与第三方组件

Chinese-CLIP 官方代码使用 MIT License，详见
[code/vendor/Chinese-CLIP/MIT-LICENSE.txt](code/vendor/Chinese-CLIP/MIT-LICENSE.txt)
与 [THIRD_PARTY.md](THIRD_PARTY.md)。

原始项目代码目前未声明独立开源许可证。公开分发前应根据课程和团队要求补充许可证。
