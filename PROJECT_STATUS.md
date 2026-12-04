# CN-CLIP-Fusion 项目交接状态

## 文档用途

本文件是项目当前状态的唯一入口。它回答：

- 项目现在在哪里；
- 哪些阶段已完成；
- 当前主模型是什么；
- 结果如何复现；
- 哪些限制不能忽略；
- 下一位开发者或 AI 应从哪一步继续。

完整时间线见 [`docs/PROJECT_TIMELINE.md`](docs/PROJECT_TIMELINE.md)，实验与代码入口
索引见 [`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md)。

## 一分钟交接

| 项目 | 当前状态 |
|---|---|
| 当前权威目录 | `D:/codex file/2026-12-04/new-chat/outputs/CN-CLIP-Fusion` |
| Git 分支 | `main` |
| 当前阶段 | 实验与结项验证完成；E5 主方法、E6 负结果、全量 rank 变化已归档 |
| 下一阶段 | 最终报告、答辩/演示材料与独立定性案例展示 |
| GPU | NVIDIA GeForce RTX 4060 Laptop，8 GB |
| 当前测试主结果 | E5 三种子 T2I R@1 = 72.7733；I2T R@1 = 88.1667 |
| 当前主模型 | E4 seed-42 step 600 重排器 + E5 λ=0.20 残差融合配置 |
| 测试通过数 | 23 |
| 工作区状态 | 以最终 Git 提交后的 `git status` 为准 |

## 项目位置迁移

| 用途 | 路径 | 状态 |
|---|---|---|
| 当前权威项目 | `D:/codex file/2026-12-04/new-chat/outputs/CN-CLIP-Fusion` | 可写本地 Git 克隆；E5 新结果在此生成 |
| E4 归档项目 | `D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion` | E0-E4 历史与大数据归档；当前沙箱只读 |
| 原始课程目录 | `D:/harness workspace/01_Coursework/Multimodal_Information_Processing/CN-CLIP-Fusion` | 保留；ACL 限制，不再作为执行位置 |

迁移原因：原 E4 目录虽包含完整历史，但 Windows ACL 属于上一沙箱身份，当前账户
无法写入。E5 使用可写本地 Git 克隆，并通过目录联接复用归档中的 `.venv`、
processed 数据和 E0-E4 缓存。具体依赖和迁移规则见 `PROJECT_LOCATION.md`。

## 实验总览

| ID | 方法 | 状态 | 测试文搜图 R@1 | 测试图搜文 R@1 | 结论 |
|---|---|---:|---:|---:|---|
| E0 | Chinese-CLIP ViT-B/16 零样本双塔 | 完成 | 62.38 | 74.00 | 正确参考为 62.7/74.6；本地为近似复现 |
| E1 | 文本侧 LoRA | 完成 | 69.54 | 86.00 | 双向均显著优于 E0 |
| E2 | Top-50 门控 MLP + BCE | 完成，负结果 | 69.28 | 85.90 | 直接替换双塔分数不稳定 |
| E3 | Top-50 listwise softmax | 完成 | 72.16 | 87.30 | seed-42 主结果；多种子均值见下 |
| E4 | E3 热启动 + 排名偏置硬负样例 | 完成 | 72.30 | 88.20 | seed-42 主结果；三种子均值见下 |
| E5 | E4 + E1 双塔先验残差融合 | 完成 | 72.78 | 88.00 | λ=0.20；三种子 R@1/macro 点估计均高于 E4 |
| E6 | 结构化属性文本残差 | 完成，负结果 | — | — | valid 选择 β=0；test 未评测，E5 保持主方法 |

E3 三种子测试均值：

| 指标 | E1 基线 | E3 均值 ± 标准差 | E3 95% t 区间 |
|---|---:|---:|---:|
| 文搜图 R@1 | 69.58 | 72.0533 ± 0.2759 | [71.3679, 72.7388] |
| 图搜文 R@1 | 86.00 | 87.4667 ± 0.2887 | [86.7496, 88.1838] |
| 双向宏平均召回 | 89.86 | 90.5222 ± 0.2358 | [89.9366, 91.1079] |

两个方向的 R@1 与 MRR 区间均排除零。图搜文 R@5/R@10 的提升跨种子不稳定，
不能在报告中宣称所有 R@K 指标均有稳健提升。

E4 三种子测试均值：

| 指标 | E1 基线 | E4 均值 ± 标准差 | E4 95% t 区间 | 对 E3 配对差值 | 差值 95% 区间 |
|---|---:|---:|---:|---:|---:|
| 文搜图 R@1 | 69.58 | 72.3400 ± 0.0529 | [72.2086, 72.4714] | +0.2867 | [-0.5226, 1.0960] |
| 图搜文 R@1 | 86.00 | 88.0000 ± 0.2000 | [87.5032, 88.4968] | +0.5333 | [-0.3391, 1.4057] |
| 双向宏平均召回 | 89.86 | 90.7778 ± 0.0574 | [90.6352, 90.9203] | +0.2556 | [-0.2910, 0.8021] |

三个种子的 R@1 和宏平均点估计均高于 E3，但对 E3 的配对 95% 区间仍跨零。
因此当前结论是 E4 对 E1 稳健，对 E3 呈一致性正向信号，尚不足以宣称统计
显著优于 E3。

E5 三种子测试均值：

| 指标 | E1 基线 | E5 均值 ± 标准差 | E5 95% t 区间 | 对 E4 配对差值 | 差值 95% 区间 |
|---|---:|---:|---:|---:|---:|
| 文搜图 R@1 | 69.58 | 72.7733 ± 0.0503 | [72.6483, 72.8984] | +0.4333 | [0.1883, 0.6784] |
| 图搜文 R@1 | 86.00 | 88.1667 ± 0.1528 | [87.7872, 88.5461] | +0.1667 | [-0.7057, 1.0391] |
| 双向宏平均召回 | 89.86 | 90.9122 ± 0.0084 | [90.8914, 90.9331] | +0.1344 | [-0.0102, 0.2791] |

E5 的融合权重只在 valid 上选择，三种子联合宏召回从 88.1456 提升到 88.3211。
文搜图 R@1/MRR 的测试增益区间排除零；图搜文 R@1 和总体宏召回差值仍需保守
解释。融合配置：`artifacts/fusion/e5_residual/config.json`。

E6 负结果：

- 从每条 caption 独立抽取颜色、场景、人物、动物、物体、动作、图案和数量。
- valid 属性覆盖率 94.9%，255/5000 条回退到原 caption。
- β=0 的 E5 valid 宏召回 88.3211。
- 最低非零 β=0.05 的宏召回 88.3144，下降 0.0067。
- β 增大后结果持续恶化；valid 选择 β=0。
- 因 E6 退化为 E5，测试集未评测，避免对未采用方法追加 test 结果。
- E6 配置保留在 `artifacts/fusion/e6_attributes/config.json`。


## 数据状态

Flickr30K-CN 位于 `datasets/Flickr30k-CN`：

| 项目 | 值 |
|---|---|
| 原始压缩包 | `downloads/Flickr30k-CN.zip` |
| 原始包大小 | 2,506,410,265 bytes |
| 原始包 SHA-256 | `9980372e81437eaed30dd7145c886fe3a50e537345d4ca44cebf8ab9febb1ee0` |
| 解压文件数 | 18 |
| 解压后大小 | 3,425,260,930 bytes |
| train | 29,783 images / 148,915 pairs |
| valid | 1,000 images / 5,000 pairs |
| test | 1,000 images / 5,000 pairs |

数据来源与校验细节见 [`docs/asset-manifest.json`](docs/asset-manifest.json) 和
[`datasets/Flickr30k-CN/README.md`](datasets/Flickr30k-CN/README.md)。

## 环境状态

| 组件 | 版本/状态 |
|---|---|
| 项目 Python | `.venv/Scripts/python.exe` |
| Python | 3.9.25 |
| PyTorch | 1.12.1+cu113 |
| torchvision | 0.13.1+cu113 |
| Transformers | 4.30.2 |
| timm | 1.0.27 |
| lmdb | 1.3.0 |
| PEFT | 0.4.0 |
| jieba | 0.42.1 |
| Gradio | 4.44.1 |
| CUDA | 可用 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

注意：原复制环境的 Python 3.9.13 无法加载 SSL；项目改为同 minor ABI 的
Python 3.9.25 加载器。原始 `pyvenv.cfg` 保存为 `.venv/pyvenv.cfg.before-dl`。

PEFT 0.4.0 的元数据要求 torch>=1.13，但 E1-E5 已在 torch 1.12.1 上完成
训练、保存、加载与评测。该元数据差异仍存在，报告复现时应保留同一环境。

## E0 交接

- 目的：零样本双塔基线与正确参考核对。
- 数据：1,000 images / 5,000 texts。
- 测试指标：T2I `62.38/86.60/92.66`，I2T `74.00/93.30/97.00`。
- MRR：T2I `73.1313`，I2T `82.1620`。
- 耗时：31.658 秒；峰值已分配显存 1,034.1 MiB。
- 官方原脚本复跑得到完全相同的 R@K。
- 先前误用的 `71.2/81.6` 是 ViT-H/14；正确的 ViT-B/16 是
  `62.7/86.9/92.8` 和 `74.6/93.5/97.1`。
- 详细报告：[`docs/E0_BASELINE.md`](docs/E0_BASELINE.md)
- 指标：[`docs/results/E0_test_metrics.json`](docs/results/E0_test_metrics.json)
- 参考修正：[`docs/results/E0_reference_comparison.json`](docs/results/E0_reference_comparison.json)

## E1 交接

- 图像塔冻结，train/valid 图像特征离线缓存。
- 文本 BERT 的 `query/value` 加 LoRA：rank 8、alpha 16、dropout 0.05。
- 训练 148,915 pairs，2,327 steps，1 epoch。
- 可训练参数 294,912；训练耗时 336.735 秒。
- 训练峰值显存：2,250.8 MiB allocated / 2,280.0 MiB reserved。
- 最终检查点由 valid 选择。
- 测试指标：T2I `69.54/91.48/95.44`，I2T `86.00/97.60/99.10`。
- 测试 R@1 增益：T2I `+7.16pp`，I2T `+12.00pp`。
- 适配器：[`artifacts/adapters/e1_text_lora/final.pt`](artifacts/adapters/e1_text_lora/final.pt)
- 详细报告：[`docs/E1_TEXT_LORA.md`](docs/E1_TEXT_LORA.md)
- 汇总：[`docs/results/E1_summary.json`](docs/results/E1_summary.json)

## E2 交接

- 方法：Top-50 候选，2,048 维成对特征，门控 MLP，pointwise BCE。
- 同图全部文本从负样本中排除；每个正例采样 10 个普通负例。
- 重排器参数 2,098,689；训练 23,300 steps；耗时 336.479 秒。
- 训练峰值显存 88.4 MiB。
- valid Top-50 Recall：T2I 98.10%，I2T 99.80%。
- test Top-50 Recall：T2I 99.08%，I2T 99.90%。
- 测试结果：T2I `69.28/90.30/94.46`，I2T `85.90/97.70/98.80`。
- 结论：普通 BCE 分数直接替换双塔排序，未在测试集形成稳定提升。
- 重排器：[`artifacts/rerankers/e2_bce/final.pt`](artifacts/rerankers/e2_bce/final.pt)
- 详细报告：[`docs/E2_BCE_RERANKER.md`](docs/E2_BCE_RERANKER.md)
- 汇总：[`docs/results/E2_summary.json`](docs/results/E2_summary.json)

## E3 交接

- 方法：完整 Top-50 列表的 listwise softmax；同图多正例共存。
- 训练同时包含显式双向候选组，而不是只交换成对特征。
- 温度选择：`tau=0.07` 与 `0.10`；短训练选择 `0.10`。
- 选中模型：`tau=0.10`，20 epochs，2,800 steps，batch 1,024 groups。
- 重排器参数 2,098,689；训练耗时 494.427 秒。
- 训练峰值显存：1,059.5 MiB allocated / 1,148.0 MiB reserved。
- seed-42 测试结果：T2I `72.16/91.56/95.62`，I2T `87.30/97.80/99.10`。
- seed-42 相对 E1：T2I R@1 `+2.62pp`，I2T R@1 `+1.30pp`。
- 主重排器：[`artifacts/rerankers/e3_listwise/final.pt`](artifacts/rerankers/e3_listwise/final.pt)
- seed-43：[`artifacts/rerankers/e3_listwise/seed_43.pt`](artifacts/rerankers/e3_listwise/seed_43.pt)
- seed-44：[`artifacts/rerankers/e3_listwise/seed_44.pt`](artifacts/rerankers/e3_listwise/seed_44.pt)
- 详细报告：[`docs/E3_LISTWISE.md`](docs/E3_LISTWISE.md)
- 多种子报告：[`docs/E3_REPLICATION.md`](docs/E3_REPLICATION.md)
- 汇总：[`docs/results/E3_summary.json`](docs/results/E3_summary.json)
- 多种子汇总：[`docs/results/E3_multiseed_summary.json`](docs/results/E3_multiseed_summary.json)

## E4 交接

- 方法：从固定 E3 seed-42 检查点热启动，保留全部正例。
- 负例选择：当前模型 detached logits 中最难的 16 个负例，加 8 个均匀随机
  对照负例；其余负例仅在训练该步屏蔽。
- 训练目标：采样子集上的 listwise softmax，温度 0.10。
- 训练：10 epochs、1,400 steps、batch 1,024 groups、学习率 0.0002。
- seed-42 选中 step 600；valid 宏召回 88.1800，相对 E3 +0.3867。
- seed-42 测试：T2I `72.30/91.68/95.78`，I2T `88.20/98.20/98.90`。
- seed-42 相对 E3：T2I R@1 +0.14、I2T R@1 +0.90；I2T R@10 -0.20。
- 三种子测试 R@1 均值：T2I 72.3400，I2T 88.0000。
- 硬件：训练峰值 1,059.5 MiB allocated；评测峰值 152.0 MiB。
- 主重排器：[`artifacts/rerankers/e4_hard_negatives/final.pt`](artifacts/rerankers/e4_hard_negatives/final.pt)
- seed-43：[`artifacts/rerankers/e4_hard_negatives/seed_43.pt`](artifacts/rerankers/e4_hard_negatives/seed_43.pt)
- seed-44：[`artifacts/rerankers/e4_hard_negatives/seed_44.pt`](artifacts/rerankers/e4_hard_negatives/seed_44.pt)
- 详细报告：[`docs/E4_HARD_NEGATIVES.md`](docs/E4_HARD_NEGATIVES.md)
- 多种子报告：[`docs/E4_REPLICATION.md`](docs/E4_REPLICATION.md)
- 单种子汇总：[`docs/results/E4_summary.json`](docs/results/E4_summary.json)
- 多种子汇总：[`docs/results/E4_multiseed_summary.json`](docs/results/E4_multiseed_summary.json)

## E5 交接

- 方法：每个 Top-50 列表分别对 E4 logits 和 E1 余弦相似度做逐查询 z-score。
- 融合公式：`z(E4) + λ * z(E1)`，双向共享 λ。
- λ 网格：0、0.05、0.10、0.20、0.30、0.50、0.75、1.00。
- 只用 valid 联合选择，选中 λ=0.20；valid 宏召回 88.1456 -> 88.3211。
- seed-42 测试：T2I `72.78/91.86/95.84`，I2T `88.00/98.10/98.90`。
- 三种子测试 R@1：T2I 72.7733，I2T 88.1667；macro 90.9122。
- 资源：无训练；评测峰值 152.0 MiB allocated / 166.0 MiB reserved。
- 融合配置：[`artifacts/fusion/e5_residual/config.json`](artifacts/fusion/e5_residual/config.json)
- 细网格选择：[`docs/results/E5_refinement_selection.json`](docs/results/E5_refinement_selection.json)
- 稳定性分析：[`docs/results/E5_refinement_analysis.json`](docs/results/E5_refinement_analysis.json)
- 实现级交接：[`docs/E5_HANDOFF.md`](docs/E5_HANDOFF.md)
- 详细报告：[`docs/E5_RESIDUAL_FUSION.md`](docs/E5_RESIDUAL_FUSION.md)
- 多种子报告：[`docs/E5_REPLICATION.md`](docs/E5_REPLICATION.md)
- 选择曲线：[`docs/results/E5_selection.json`](docs/results/E5_selection.json)
- 汇总：[`docs/results/E5_multiseed_summary.json`](docs/results/E5_multiseed_summary.json)

## E6 交接

- 状态：完成但拒绝采用；当前主方法仍为 E5。
- 属性类别：颜色、场景、人物、动物、物体、动作、图案、数量。
- 抽取规则：handcrafted-v1，最长匹配并屏蔽已占用字符区间。
- 编码器：固定 E1 text LoRA；每条 caption 独立生成结构化文本。
- valid 覆盖率：94.9%；fallback 255 条。
- 融合公式：`z(E5) + β * z(属性文本-图像相似度)`。
- β 网格：0、0.05、0.10、0.20、0.30、0.50、0.75、1.00。
- 选中 β=0；最低非零 β=0.05 的 valid 宏召回差值为 -0.0067。
- β=0.05 时 T2I 方向分数 -0.0689，I2T +0.0556，合并为负。
- test 未准备、未评测；这是由 valid 选择 β=0 决定的停止规则。
- 方法报告：[`docs/E6_ATTRIBUTE_FUSION.md`](docs/E6_ATTRIBUTE_FUSION.md)
- 实现级交接：[`docs/E6_HANDOFF.md`](docs/E6_HANDOFF.md)
- 选择曲线：[`docs/results/E6_selection.json`](docs/results/E6_selection.json)
- 汇总：[`docs/results/E6_summary.json`](docs/results/E6_summary.json)
- 拒绝配置：[`artifacts/fusion/e6_attributes/config.json`](artifacts/fusion/e6_attributes/config.json)

## 结项验证交接

- 主方法：E5 残差融合，λ=0.20。
- E6：valid 选择 β=0，负结果；test 未读取。
- 全测试集 rank 分析（seed 42）：
  - T2I 相对 E1：746 改善、3,789 不变、465 退化；Top-1 纠正 323、误伤 163。
  - I2T 相对 E1：79 改善、872 不变、49 退化；Top-1 纠正 48、误伤 28。
  - 该分析仅解释固定主模型，不参与调参。
- 自动测试：23 项通过，8.610 秒。
- 结项校验：必需文件、149 个 JSON、32 个 Markdown/66 个相对链接和方法语义均通过。
- 详细运行手册与每一步命令/结果/路径：
  [`docs/CLOSEOUT_RUNBOOK.md`](docs/CLOSEOUT_RUNBOOK.md)
- rank 变化报告：
  [`docs/E5_ERROR_ANALYSIS.md`](docs/E5_ERROR_ANALYSIS.md)
- rank 变化数据：
  [`docs/results/E5_error_analysis.json`](docs/results/E5_error_analysis.json)
- 结项校验结果：
  [`docs/results/CLOSEOUT_validation.json`](docs/results/CLOSEOUT_validation.json)

## GitHub 仓库展示结构

- 根 README 已按课程仓库习惯重写，包含项目简介、结果图、目录树、文件职责、
  环境、数据、快速开始、实验结论、错误分析、报告入口和限制。
- 新增 `requirements.txt` 作为根依赖入口，完整锁文件仍保留。
- 新增 `contribution.txt` 模板，记录 GitHub 负责人和职责；其他成员信息待项目组补充。
- 新增 `results/experiments_summary.csv` 和 `results/metrics_comparison.png`。
- 新增方案 PDF：`docs/CN-CLIP-Fusion_V2_Proposal.pdf`。
- GitHub 仓库：`https://github.com/replica15/CN-CLIP-Fusion`，Private 可见。
- 首次完整推送：`main` 跟踪 `origin/main`，远程与本地在 `0685513` 一致。
- Topics：multimodal-learning、image-text-retrieval、chinese-clip、flickr30k-cn、lora、pytorch、course-project。
- Git 凭据由 Git Credential Manager 保存，未写入仓库或文档。
- 项目级开源许可证未声明；公开仓库前需项目组确认许可策略。


## 关键资产哈希

| 资产 | SHA-256 |
|---|---|
| Flickr30K-CN.zip | `9980372e81437eaed30dd7145c886fe3a50e537345d4ca44cebf8ab9febb1ee0` |
| Chinese-CLIP code zip | `bbb9a2d84248b6a30b6119fcaabf71926bb233a967c332fa126b507aced549c8` |
| ViT-B/16 weight | `5997ef32c50de18f3ac06eb5d746c324a639053c3bed8f2986f97ebb22b2ecde` |
| E1 text LoRA | `68ff147f4222e8342a00c04e918bf4e61c277a0e973a8e8ba73d5f43b7cefb58` |
| E2 BCE reranker | `ad843ea21a9c812c57c1b326d0d50217f679220464df40e1e7a30cc0c0e4331c` |
| E3 listwise seed 42 | `886d4dba9c4447fec646f34513d185dee4dd6f1d3b6f19ecaee4d4d976432855` |
| E3 listwise seed 43 | `2a2c56ab603e0bafcead4ae622a6e602ae998a94df1d2350f17d066bd5815c` |
| E3 listwise seed 44 | `883d29672ae21e276bbbbf6d87114aae5cf3ac5ce780cdf4dc99475818e13467` |
| E4 hard-negative seed 42 | `35f26ec2f4fcec68f35efaca9c4429e332e37161aeff7b91886c08810dbd0caa` |
| E4 hard-negative seed 43 | `75dcccf93c98391dcf9a33271ee01ad7414c2bbedf90b45d321f8e3777618429` |
| E4 hard-negative seed 44 | `d18ee922d02f8ffddd582fac155dcff20f1fab06e35073a56659bccacbb9cabc` |

## 复现顺序

```powershell
cd "D:\codex file\2026-12-01\new-chat-3\outputs\CN-CLIP-Fusion"
.\.venv\Scripts\python.exe scripts\check_assets.py
.\.venv\Scripts\python.exe scripts\run_smoke_tests.py

# E0
.\.venv\Scripts\python.exe scripts\run_e0.py --split test --batch-size 32 --device cuda

# E1
.\.venv\Scripts\python.exe scripts\prepare_e1.py --splits train,valid --batch-size 64
.\.venv\Scripts\python.exe scripts\train_e1.py --batch-size 64 --max-epochs 1 --seed 42
.\.venv\Scripts\python.exe scripts\evaluate_e1.py --checkpoint artifacts\adapters\e1_text_lora\final.pt --splits valid,test

# E2
.\.venv\Scripts\python.exe scripts\prepare_e2.py --text-splits train,valid --candidate-splits train,valid
.\.venv\Scripts\python.exe scripts\train_e2.py --batch-images 128 --max-epochs 100 --seed 42
.\.venv\Scripts\python.exe scripts\select_e2_checkpoint.py --checkpoint-dir experiments\E2\bce_long100\checkpoints
.\.venv\Scripts\python.exe scripts\evaluate_e2.py --checkpoint artifacts\rerankers\e2_bce\final.pt --splits test

# E3
.\.venv\Scripts\python.exe scripts\prepare_e3.py --splits train,valid
.\.venv\Scripts\python.exe scripts\train_e3.py --output-dir experiments\E3\tau_010_long --temperature 0.10 --batch-groups 1024 --max-epochs 20 --seed 42
.\.venv\Scripts\python.exe scripts\select_e3_checkpoint.py --run-dirs experiments\E3\tau_007 experiments\E3\tau_010 experiments\E3\tau_010_long
.\.venv\Scripts\python.exe scripts\evaluate_e3.py --checkpoint artifacts\rerankers\e3_listwise\final.pt --splits valid,test

# E3 seeds 43/44
.\.venv\Scripts\python.exe scripts\train_e3.py --output-dir experiments\E3\seed_43 --temperature 0.10 --batch-groups 1024 --max-epochs 20 --seed 43
.\.venv\Scripts\python.exe scripts\train_e3.py --output-dir experiments\E3\seed_44 --temperature 0.10 --batch-groups 1024 --max-epochs 20 --seed 44
.\.venv\Scripts\python.exe scripts\summarize_e3_seeds.py

# E4 seeds 42/43/44
.\.venv\Scripts\python.exe scripts\train_e4.py --output-dir experiments\E4\seed_42 --seed 42 --max-epochs 10
.\.venv\Scripts\python.exe scripts\train_e4.py --output-dir experiments\E4\seed_43 --seed 43 --max-epochs 10
.\.venv\Scripts\python.exe scripts\train_e4.py --output-dir experiments\E4\seed_44 --seed 44 --max-epochs 10
.\.venv\Scripts\python.exe scripts\select_e4_checkpoint.py --run-dirs experiments\E4\seed_42 --output docs\results\seeds\E4_seed42_selection.json
.\.venv\Scripts\python.exe scripts\select_e4_checkpoint.py --run-dirs experiments\E4\seed_43 --output docs\results\seeds\E4_seed43_selection.json
.\.venv\Scripts\python.exe scripts\select_e4_checkpoint.py --run-dirs experiments\E4\seed_44 --output docs\results\seeds\E4_seed44_selection.json
.\.venv\Scripts\python.exe scripts\evaluate_e4.py --checkpoint experiments\E4\seed_42\checkpoints\step_000600.pt --splits valid,test --output-dir docs\results\seeds --prefix E4_seed42
.\.venv\Scripts\python.exe scripts\evaluate_e4.py --checkpoint experiments\E4\seed_43\checkpoints\step_001300.pt --splits valid,test --output-dir docs\results\seeds --prefix E4_seed43
.\.venv\Scripts\python.exe scripts\evaluate_e4.py --checkpoint experiments\E4\seed_44\checkpoints\step_000200.pt --splits valid,test --output-dir docs\results\seeds --prefix E4_seed44
.\.venv\Scripts\python.exe scripts\summarize_e4_seeds.py

# E5
.\.venv\Scripts\python.exe scripts\select_e5_residual.py
.\.venv\Scripts\python.exe scripts\evaluate_e5.py --seed 42 --weight 0.20 --splits valid,test --output-dir docs\results --prefix E5
.\.venv\Scripts\python.exe scripts\evaluate_e5.py --seed 42 --weight 0.20 --splits valid,test --output-dir docs\results\seeds --prefix E5_seed42
.\.venv\Scripts\python.exe scripts\evaluate_e5.py --seed 43 --weight 0.20 --splits valid,test --output-dir docs\results\seeds --prefix E5_seed43
.\.venv\Scripts\python.exe scripts\evaluate_e5.py --seed 44 --weight 0.20 --splits valid,test --output-dir docs\results\seeds --prefix E5_seed44
.\.venv\Scripts\python.exe scripts\summarize_e5_seeds.py

# E6: validation-only negative-result reproduction
.\.venv\Scripts\python.exe scripts\prepare_e6.py --splits valid
.\.venv\Scripts\python.exe scripts\select_e6_attribute.py
.\.venv\Scripts\python.exe scripts\summarize_e6.py
```

测试集只在每个实验最终检查点固定后使用。不要根据 test 结果回调超参数。

## 验证状态

- 23 个自动测试全部通过。
- E0 官方脚本与项目实现指标完全一致。
- E1 训练、保存、加载、valid/test 评测完成。
- E2 候选、重排、valid 选择、test 评测完成。
- E3 双向候选、listwise 训练、valid 选择、test 评测完成。
- E3 seeds 42/43/44 使用固定配置完成复现。
- E4 硬负样例选择、多正例损失和三种子训练/评测完成。
- E4 seed 42/43/44 各自只用 valid 选点，随后评测固定检查点。
- E5 残差函数、粗/细网格选择、三种子评测和配置工件完成。
- E5 三次留一种子验证均选择 λ=0.20；方向特异权重未采用。
- E6 属性抽取、覆盖率、valid 选型和负结果汇总完成；test 未读取。
- E5 固定主模型的 test rank 变化、结项文件清单、链接和语义校验完成。
- 当前测试日志：`logs/smoke-tests.txt`。

验证细节见 [`docs/VERIFICATION.md`](docs/VERIFICATION.md)。

## 已知限制

1. E3 只有 3 个种子；95% t 区间较宽，主要是用于稳健性检查。
2. E3 的图搜文 R@5/R@10 并未在所有种子上高于 E1；不要过度宣称全部指标提升。
3. 训练候选召回低于评测候选召回：train T2I 77.4307%，train I2T 91.6832%；
   没有正例的候选组在训练时被跳过。
4. `tau=0.07` 与 `0.10` 的 3-epoch 结果非常接近；最终只延长训练了 `0.10`。
5. E2 是负结果，不应从仓库删除；它是 E3 和 E5 的必要对照。
6. 原始课程目录仍不可写；只能从当前权威目录向原始目录执行有权限的同步。
7. E4 三种子的 R@1 点估计均高于 E3，但同种子配对 95% 区间跨零；不能写成
   已经证明 E4 显著优于 E3。
8. E4 选中检查点在 step 200 至 1,300 之间变化，说明验证轨迹仍有明显种子差异。
9. E4 的图搜文 R@10 三种子均值略低于 E3，不能宣称所有 R@K 指标全面提升。
10. E5 图搜文 R@1 相对 E4 的提升区间跨零，宏召回差值区间也略跨零；只有文搜图
    R@1/MRR 与文搜图 R@5 的改善具有更明确统计支持。
11. E5 图搜文 R@10 三种子均值 98.9333，仍低于 E1 的 99.10。
12. 当前可写克隆通过目录联接复用归档 `.venv`、processed 数据和 E0-E4 缓存；
    删除旧归档会使这些联接失效。
13. E6 属性词典为手工版本，覆盖率虽高但缺少图像侧属性验证；不能证明视觉属性
    不存在，也不能把结构化短语等同于可靠属性标签。
14. E6 没有 test 指标是刻意停止，不应解释为“测试通过但未报告”。

## 交接规程

每个新阶段或故障修复都必须执行：

1. 在 `docs/PROJECT_TIMELINE.md` 追加带时间的记录。
2. 新建或更新对应阶段报告 `docs/E<N>_*.md`。
3. 将指标保存到 `docs/results/E<N>_*.json`。
4. 在 `docs/EXPERIMENT_INDEX.md` 增加代码入口、结果和限制。
5. 更新本文件中的当前阶段、主模型、指标和已知限制。
6. 运行 `scripts/run_smoke_tests.py`。
7. 确认 `git diff --check` 和 `git status` 后提交。

任何文档若无代码入口、指标文件、资源占用、选点规则和 Git 提交，视为未完成交接。

## Git 记录

| Commit | Summary |
|---|---|
| `0afc9ef` | Initial CN-CLIP-Fusion baseline archive |
| `9fa3b95` | Record verified baseline handoff |
| `fbcd7af` | Add reproducible E0 retrieval baseline |
| `c2e984a` | Record E0 handoff commit |
| `2de6cdb` | Correct E0 reference model comparison |
| `b8c572f` | Implement and evaluate E1 text LoRA |
| `af3f621` | Record E1 handoff commit |
| `64124b1` | Implement and evaluate E2 BCE reranker |
| `67c0229` | Record E2 handoff commit |
| `6e1857a` | Implement and evaluate E3 listwise reranker |
| `7ec7d50` | Record E3 handoff commit |
| `4a9a141` | Add E3 multi-seed replication and detailed handoff |
| `7a16b68` | Finalize multiseed handoff timeline |
| `c41f359` | Implement E4 rank-biased hard-negative reranker |
| `d42d7bd` | Record E4 results and handoff |
| `859262b` | Implement E5 residual score fusion |
| `82202e0` | Record E5 results and migration handoff |
| `32b87aa` | Finalize E5 handoff references |
| `7d62a54` | Add E5 stability analysis |
| `a5d0a07` | Document E5 refinement and stability handoff |
| `45a4082` | Finalize E5 refinement handoff |
| `b25243e` | Implement E6 structured attribute fusion |
| `29cb9d0` | Record E6 attribute negative result and handoff |
| `c48a857` | Finalize E6 handoff references |
| `9741c09` | Clarify final project commit summary |
| `b888342` | Add closeout validation and rank analysis |
| `8a40f3e` | Document project closeout and validation evidence |
| `185219b` | Finalize closeout handoff references |
| `0685513` | Structure repository for GitHub delivery |
| `c48a857` | Finalize E6 handoff references |

E4 代码、CLI、测试和多种子汇总脚本已进入 `c41f359`；E4 结果、检查点和
交接文档已进入 `d42d7bd`。

E5 基础实现、结果与迁移交接进入 `859262b`、`82202e0`、`32b87aa`；
细网格稳定性脚本和实现级交接进入 `7d62a54`、`a5d0a07`、`45a4082`。

E6 属性实现进入 `b25243e`；valid-only 负结果、测试停止规则和详细交接进入
`29cb9d0`、`c48a857`、`9741c09`。结项 rank 分析、运行手册和机器可读校验
进入 `b888342`、`8a40f3e`。当前主方法仍为 E5。
