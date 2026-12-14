# CN-CLIP-Fusion

**多模态信息处理课程作业**

成员：张博钰、陶冶

**课程论文：**
[CN-CLIP-Fusion_Course_Paper.pdf](https://github.com/replica15/CN-CLIP-Fusion/raw/main/paper/CN-CLIP-Fusion_Course_Paper.pdf)

**论文源文件：**
[CN-CLIP-Fusion_Course_Paper.tex](paper/CN-CLIP-Fusion_Course_Paper.tex)

## 1. 项目内容

题目：**面向低资源中文图文检索的 LoRA 与双塔先验残差融合方法**

本项目研究中文图文双向检索：

- 文搜图（Text-to-Image，T2I）：给定中文描述，从图像库中检索匹配图片；
- 图搜文（Image-to-Text，I2T）：给定图片，从文本库中检索匹配描述。

实验在 NVIDIA RTX 4060 Laptop 8 GB 显存环境中完成，以
Chinese-CLIP ViT-B/16 和 Flickr30K-CN 为基础，目标是在有限显存下兼顾候选召回、
排序质量和实现复杂度。

## 2. 相对于参考文献的改进

Chinese-CLIP 提供了较强的中文零样本双塔表示，但直接使用全局向量进行 Top-1
排序时，缺少候选级细粒度比较。ALBEF、BLIP 等交叉编码方法能够增强图文交互，
但计算成本不适合本次 8 GB 显存条件。因此，本项目采用“高召回双塔 + 轻量重排 +
双塔先验残差融合”的折中方案。

| 环节 | 本项目的做法 | 改进目的 |
|---|---|---|
| 模型适配 | 冻结图像塔，只在文本塔 Q/V 投影中加入 LoRA | 降低训练参数和显存开销，保留预训练视觉能力 |
| 候选生成 | Chinese-CLIP 先取全局 Top-50 | 保留双塔的高召回与快速检索能力 |
| 训练目标 | 使用完整 Top-50 列表的 listwise softmax | 让优化目标与检索排序一致，避免独立二分类忽略候选间竞争 |
| 负例设计 | 全部正例 + 当前最难 16 个负例 + 8 个随机控制负例 | 集中优化困难排序区域，同时保留随机对照 |
| 最终排序 | 逐查询 z-score 后计算 `z(E4) + 0.20 * z(E1)` | 恢复双塔先验信息，降低重排器误伤 |
| 模型选择 | λ、温度、正负例设计均只使用 valid 选择 | 避免 test 信息参与选型 |

## 3. 方法概述

```mermaid
flowchart LR
    A[Chinese-CLIP<br/>ViT-B/16] --> B[文本侧 LoRA]
    B --> C[E1 图文特征<br/>Top-50 候选]
    C --> D[门控 MLP<br/>listwise 重排]
    D --> E[E4 重排分数]
    C --> F[E1 双塔相似度]
    E --> G[逐查询 z-score]
    F --> G
    G --> H[残差融合<br/>λ = 0.20]
    H --> I[双向检索结果<br/>R@K / MRR]
```

主要阶段：

1. **E0 零样本基线**：Chinese-CLIP 双塔直接计算图文相似度。
2. **E1 文本侧 LoRA**：LoRA rank=8、alpha=16、dropout=0.05，仅训练 294,912 个参数。
3. **E2 BCE 对照**：在 Top-50 上使用门控 MLP 和 pointwise BCE，作为负结果保留。
4. **E3 listwise 重排**：以完整候选列表为优化对象，温度选择 0.10。
5. **E4 困难负样例**：从 E3 seed-42 热启动，加入最难负例与随机控制负例。
6. **E5 残差融合**：最终主方法，不使用新的神经网络，只融合 E4 logits 与 E1 相似度。
7. **E6 属性负实验**：验证集选择 β=0，因此 E6 等价于 E5，未评测测试集。

E5 的核心公式为：

```text
z_r(i) = (r_i - mean(r)) / std(r)
z_b(i) = (b_i - mean(b)) / std(b)
s_i    = z_r(i) + 0.20 * z_b(i)
```

其中 `r_i` 是 E4 重排分数，`b_i` 是 E1 双塔相似度；均值和标准差在每条查询的
Top-50 候选列表内计算。

## 4. 实验设置

数据集为 Flickr30K-CN：

| split | images | image-text pairs |
|---|---:|---:|
| train | 29,783 | 148,915 |
| valid | 1,000 | 5,000 |
| test | 1,000 | 5,000 |

两个检索方向使用的候选池不同：

| 方向 | 查询池 | 候选池 |
|---|---|---|
| 文搜图 T2I | 文本描述 | 图像 |
| 图搜文 I2T | 图像 | 文本描述 |

因此，Top-50 候选召回不能只按数据集总记录数解释。文搜图训练集的候选池是
29,783 张图像，而验证集和测试集各为 1,000 张图像；图搜文训练集的候选池才是
148,915 条描述，而验证集和测试集各为 5,000 条描述。训练集文搜图候选竞争更强，
主要应归因于图像候选池扩大了约 29.78 倍；查询数量增加则同时改变了被汇总查询的分布。

候选池方向、规模与召回率可由
[`candidate_pool_audit.json`](results/data/candidate_pool_audit.json)复核，审计脚本为
[`scripts/audit_candidate_pools.py`](scripts/audit_candidate_pools.py)。

主要环境：

- Python 3.9.25
- PyTorch 1.12.1+cu113
- torchvision 0.13.1+cu113
- Transformers 4.30.2
- PEFT 0.4.0
- GPU：NVIDIA GeForce RTX 4060 Laptop，8 GB

评价指标为双向 R@1、R@5、R@10、MRR，以及两个方向六项召回指标的宏平均。
所有模型选型和超参数选择只使用验证集；E5 权重固定后才读取测试集结果。

## 5. 主要结果

![实验结果](results/metrics_comparison.png)

Flickr30K-CN 测试集结果：

| 阶段 | 方法 | T2I R@1 | I2T R@1 | 宏召回 |
|---|---|---:|---:|---:|
| E0 | Chinese-CLIP 零样本双塔 | 62.3800 | 74.0000 | 82.4222 |
| E1 | 文本侧 LoRA | 69.5400 | 86.0000 | 89.8600 |
| E2 | Top-50 BCE | 69.2800 | 85.9000 | 89.4067 |
| E3 | listwise softmax | 72.0533 | 87.4667 | 90.5222 |
| E4 | 困难负样例 | 72.3400 | 88.0000 | 90.7778 |
| **E5** | **E4 + E1 残差融合** | **72.7733** | **88.1667** | **90.9122** |
| E6 | 结构化属性残差 | — | — | — |

E0、E1、E2 为单次固定配置结果，E3–E5 为 seed 42、43、44 的均值。
因此 E2 与 E3 的跨阶段比较只能表述为不同实验协议下的点估计比较；由于现有结果
没有进行同一批种子的配对检验，不应使用“统计显著优于 BCE”的措辞。

主要结论：

- 相对 E0，E5 的 T2I R@1 提高 10.3933 个百分点，I2T R@1 提高 14.1667 个百分点。
- E2 直接替换双塔排序没有得到稳定提升，说明 listwise 目标和先验融合是必要的。
- E4 对 E3 呈一致性正向点估计，但配对置信区间仍跨零，不能宣称已统计显著。
- E5 相对 E4 的 T2I R@1 增益为 `+0.4333`，95% 区间 `[0.1883, 0.6784]`；
  I2T R@1 增益为 `+0.1667`，95% 区间 `[-0.7057, 1.0391]`。
- E5 在文搜图方向更稳定；图搜文的收益温和且仍有不确定性。

机器可读结果：

- [实验汇总](results/experiments_summary.csv)
- [结果数据目录](results/data)
- [E5 错误分析（官方 E1 基线）](results/data/E5_error_analysis.json)
- [候选池方向审计](results/data/candidate_pool_audit.json)
- [真实检索案例与元数据](results/qualitative_cases/cases.json)

## 6. 应用场景

从应用角度看，该系统适合以下三类场景：

1. **电商素材检索**：用中文需求检索商品图、海报和历史活动素材，适合冻结图像塔后进行离线索引。
2. **图搜文与元数据辅助**：根据商品图召回候选标题、卖点和描述，供人工选择或修改。
3. **可信度分层与人工复核**：当 Top-1 与 Top-2 分数接近时展示 Top-5，而不是自动确认；
   图搜文结果应比文搜图设置更严格的人工审核条件。

上述应用属于方案讨论，未在真实电商系统中部署验证。跨领域使用前需要重新建立业务验证集。

## 7. 仓库结构

```text
CN-CLIP-Fusion/
├── README.md                    # 项目说明
├── paper/                       # 课程论文 PDF、LaTeX 源文件与配图
├── src/cn_clip_fusion/          # E0–E6 核心代码
├── scripts/                     # 数据准备、训练、选型与评测入口
├── tests/                       # 自动化测试
├── artifacts/                   # LoRA、重排器与融合配置
├── results/
│   ├── experiments_summary.csv  # 最终结果汇总
│   ├── metrics_comparison.png   # 主结果图
│   ├── data/                    # 指标、审计、错误分析与官方 E1 rank 参考
│   └── qualitative_cases/       # 确定性成功/误伤案例图和案例 JSON
├── code/vendor/Chinese-CLIP/    # 第三方 Chinese-CLIP 源码
├── datasets/Flickr30k-CN/       # 数据校验文件
├── pretrained_weights/          # 权重校验文件
├── requirements.txt
└── requirements-lock.txt
```

## 8. 运行与验证

完整数据、预训练权重和实验缓存体积较大，不随 Git 仓库提交。若需要检查当前环境：

```powershell
.\.venv\Scripts\python.exe scripts\check_assets.py
.\.venv\Scripts\python.exe scripts\run_smoke_tests.py
```

运行最终 E5 评测：

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_e5.py --seed 42 --weight 0.20 --splits valid,test
```

复现补充结果与测试：

```powershell
# 生成官方 E1 指标与逐查询 rank 参考
.\.venv\Scripts\python.exe scripts\evaluate_e1.py `
  --checkpoint artifacts\adapters\e1_text_lora\final.pt `
  --splits test --batch-size 64

# 重算 E5 错误分析、候选池审计和定性案例
.\.venv\Scripts\python.exe scripts\analyze_e5_errors.py
.\.venv\Scripts\python.exe scripts\audit_candidate_pools.py
.\.venv\Scripts\python.exe scripts\export_retrieval_cases.py

# 运行测试与交付一致性检查
.\.venv\Scripts\python.exe scripts\run_smoke_tests.py
.\.venv\Scripts\python.exe scripts\finalize_closeout.py
```

论文使用 XeLaTeX 编译：

```powershell
cd paper
latexmk -xelatex "CN-CLIP-Fusion_Course_Paper.tex"
```

## 9. 已知限制

- E3–E5 只有三个随机种子，统计区间较宽。
- E5 的图搜文 R@1 和总体宏召回相对 E4 的置信区间跨零。
- E5 的图搜文 R@10 三种子均值仍略低于 E1。
- 重排只能改善 Top-50 内部顺序，不能找回候选集合之外的正例。
- E6 是验证集拒绝的负实验，没有测试集结果，不应补充 test 后再包装为主方法。
- 项目只在 Flickr30K-CN 上完成正式评测，不保证对电商长文本、海报文字或跨领域数据具有同等效果。

## 10. 成员与第三方资源

成员分工：

| 成员 | 主要工作 |
|---|---|
| 张博钰 | 项目总体方案与实验路线设计；Chinese-CLIP 基线、文本侧 LoRA、BCE/listwise 重排与门控重排器实现；主要实验训练与结果整理；论文方法、实验及结果部分撰写 |
| 陶冶 | 数据预处理与候选缓存管理；困难负例、残差融合和属性负实验；评测流程、多随机种子统计、置信区间与错误分析；结果图表整理、README 维护和论文审校 |

两位成员共同完成课题选题、方案讨论、实验结论分析和论文最终检查。

第三方组件遵循其原始许可：

- Chinese-CLIP：MIT License，许可见
  [code/vendor/Chinese-CLIP/MIT-LICENSE.txt](code/vendor/Chinese-CLIP/MIT-LICENSE.txt)
- Chinese-CLIP 权重：
  [ModelScope 模型页](https://modelscope.cn/models/AI-ModelScope/chinese-clip-vit-base-patch16)
- Flickr30K-CN：仅用于课程学习和非商业研究，图片与文本仍受原始数据许可约束

数据包 SHA-256：

```text
9980372e81437eaed30dd7145c886fe3a50e537345d4ca44cebf8ab9febb1ee0
```

ViT-B/16 权重 SHA-256：

```text
5997ef32c50de18f3ac06eb5d746c324a639053c3bed8f2986f97ebb22b2ecde
```
