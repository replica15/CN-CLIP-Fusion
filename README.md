# CN-CLIP-Fusion

面向电商素材库的低资源中文图文双向检索与融合重排系统。课程基线采用 Chinese-CLIP ViT-B/16，在 Flickr30K-CN 上先复现双塔检索，再逐步加入文本侧 LoRA、硬负样例重排、listwise softmax、残差融合和属性感知特征。

## 文档导航

- 当前状态与继续入口：[PROJECT_STATUS.md](PROJECT_STATUS.md)
- 完整工作时间线：[docs/PROJECT_TIMELINE.md](docs/PROJECT_TIMELINE.md)
- 实验、代码与结果索引：[docs/EXPERIMENT_INDEX.md](docs/EXPERIMENT_INDEX.md)
- 验证证据：[docs/VERIFICATION.md](docs/VERIFICATION.md)
- 已知限制：[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)

## 当前结果

当前最新阶段为 **E3 Top-50 listwise softmax 重排已完成**。测试集 R@1：

- 文搜图：72.16%（E1 为 69.54%）
- 图搜文：87.30%（E1 为 86.00%）

E3 listwise 重排在六个测试 R@K 指标上均不低于 E1，双向 R@1 均提升。
详细配置、温度和对照结果见 [docs/E3_LISTWISE.md](docs/E3_LISTWISE.md)。

三个随机种子的测试 R@1 均值：

- 文搜图：72.0533 ± 0.2759（95% CI 71.3679–72.7388）
- 图搜文：87.4667 ± 0.2887（95% CI 86.7496–88.1838）

完整统计见 [docs/E3_REPLICATION.md](docs/E3_REPLICATION.md)。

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
