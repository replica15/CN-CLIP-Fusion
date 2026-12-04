# CN-CLIP-Fusion

面向电商素材库的低资源中文图文双向检索与融合重排系统。课程基线采用 Chinese-CLIP ViT-B/16，在 Flickr30K-CN 上先复现双塔检索，再逐步加入文本侧 LoRA、硬负样例重排、listwise softmax、残差融合和属性感知特征。

## 文档导航

- 当前状态与继续入口：[PROJECT_STATUS.md](PROJECT_STATUS.md)
- 完整工作时间线：[docs/PROJECT_TIMELINE.md](docs/PROJECT_TIMELINE.md)
- 实验、代码与结果索引：[docs/EXPERIMENT_INDEX.md](docs/EXPERIMENT_INDEX.md)
- 验证证据：[docs/VERIFICATION.md](docs/VERIFICATION.md)
- 已知限制：[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)
- E5 实现级交接：[docs/E5_HANDOFF.md](docs/E5_HANDOFF.md)
- E6 属性负实验：[docs/E6_ATTRIBUTE_FUSION.md](docs/E6_ATTRIBUTE_FUSION.md)
- E6 实现级交接：[docs/E6_HANDOFF.md](docs/E6_HANDOFF.md)
- 结项运行手册：[docs/CLOSEOUT_RUNBOOK.md](docs/CLOSEOUT_RUNBOOK.md)
- E5 测试 rank 变化分析：[docs/E5_ERROR_ANALYSIS.md](docs/E5_ERROR_ANALYSIS.md)

## 当前结果

当前最新阶段为 **E5 E1 双塔先验残差融合已完成**。E5 对每个 Top-50 列表分别
标准化 E4 重排分数和 E1 双塔相似度，再使用：

```text
fused = z(E4) + 0.20 * z(E1)
```

seed-42 测试集 R@1：

- 文搜图：72.78%（E4 为 72.30%）
- 图搜文：88.00%（E4 为 88.20%）

E5 三个随机种子的测试 R@1 均值：

- 文搜图：72.7733 ± 0.0503（95% CI 72.6483–72.8984）
- 图搜文：88.1667 ± 0.1528（95% CI 87.7872–88.5461）
- 双向宏召回：90.9122（E4 为 90.7778）

文搜图 R@1 和 MRR 相对 E4 的配对区间排除零；图搜文 R@1 与宏召回差值区间仍
跨零。融合系数只在 valid 上选择；细网格与三次留一种子验证均再次选中 0.20。方法见
[docs/E5_RESIDUAL_FUSION.md](docs/E5_RESIDUAL_FUSION.md)，完整统计见
[docs/E5_REPLICATION.md](docs/E5_REPLICATION.md)。

E6 进一步测试了 caption 的颜色、场景、人物/物体、动作、图案和数量属性。属性
覆盖率为 94.9%，但 valid 选择 β=0；最低非零 β=0.05 已使三种子宏召回下降
0.0067。因此 E6 作为负结果保留，测试集未评测，当前主方法仍是 E5。详见
[docs/E6_ATTRIBUTE_FUSION.md](docs/E6_ATTRIBUTE_FUSION.md)。


详细指标、耗时和官方脚本交叉验证见 [docs/E0_BASELINE.md](docs/E0_BASELINE.md)。
与正确的 ViT-B/16 官方参考相比，R@1 仅相差 0.32 和 0.60 个百分点。
E1 训练与显存结果见 [docs/E1_TEXT_LORA.md](docs/E1_TEXT_LORA.md)。

本目录是已完成基线归档的可写交付副本，包含项目环境、Flickr30K-CN、Chinese-CLIP 官方代码与 ViT-B/16 权重。环境与 GPU 推理冒烟测试均已通过。

原课程目录仍保留且未破坏；由于原目录 ACL 无法由当前沙箱刷新，基线归档与验证在本目录完成。迁移说明和详细测试记录见 PROJECT_STATUS.md 与 docs/VERIFICATION.md。

项目权威位置和迁移规则见 [PROJECT_LOCATION.md](PROJECT_LOCATION.md)。

## 目录结构

    CN-CLIP-Fusion/
    ├─ code/vendor/Chinese-CLIP/       # Chinese-CLIP 官方代码
    ├─ datasets/Flickr30k-CN/          # TSV、JSONL 和 LMDB 数据
    ├─ pretrained_weights/             # ViT-B/16 权重及校验文件
    ├─ src/cn_clip_fusion/             # 项目自有代码
    ├─ scripts/                        # 数据检查、训练和评测入口
    ├─ tests/                          # 冒烟测试
    ├─ experiments/                    # 训练输出，不进入 Git
    ├─ logs/                           # 运行日志，不进入 Git
    └─ outputs/                        # 评测结果和演示，不进入 Git

## 环境

项目使用项目内 .venv：

- Python 3.9.25
- PyTorch 1.12.1+cu113
- torchvision 0.13.1+cu113
- CUDA 可用，目标显卡为 RTX 4060 Laptop 8 GB

激活环境：

    ./.venv/Scripts/Activate.ps1

运行 E0 基线：

    .\.venv\Scripts\python.exe scripts\run_e0.py --split test --batch-size 32 --device cuda --force

E1 适配器位于：

    artifacts/adapters/e1_text_lora/final.pt

E2 重排器位于：

    artifacts/rerankers/e2_bce/final.pt

E3 重排器位于：

    artifacts/rerankers/e3_listwise/final.pt

当前主重排器与三种子检查点位于：

    artifacts/rerankers/e4_hard_negatives/

## 数据

Flickr30K-CN 原始包 SHA-256：

    9980372e81437eaed30dd7145c886fe3a50e537345d4ca44cebf8ab9febb1ee0

数据包含 train、valid、test 的图片/文本记录以及对应 LMDB。大数据和模型权重由 .gitignore 排除，仓库只提交校验清单、读取脚本和实验代码。

## 复现原则

- 训练集用于参数拟合。
- 验证集用于学习率、温度和融合系数选择。
- 测试集只用于最终报告。
- 商品定性集不参与训练或调参。
- 每次实验保留配置、Git 提交、指标和资源占用记录。

## 许可

官方代码、模型和数据来源及许可注意事项见 THIRD_PARTY.md。
