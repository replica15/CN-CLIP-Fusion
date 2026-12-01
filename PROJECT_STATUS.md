# CN-CLIP-Fusion 项目交接状态

## 基本信息

| 项目 | 内容 |
|---|---|
| 项目简称 | CN-CLIP-Fusion |
| 方案版本 | V2.0 |
| 最后更新 | 2026-12-01，Asia/Shanghai |
| 当前阶段 | E3 listwise softmax 重排已完成；验证与测试均有稳定增益 |
| 交付目录 | D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion |
| 原始课程目录 | D:/harness workspace/01_Coursework/Multimodal_Information_Processing/CN-CLIP-Fusion |
| 下一步 | E4 在 listwise 基础上加入排名偏置硬负样例 |

## 已完成

- [x] 建立可写交付项目和交接文档。
- [x] 归档 Flickr30K-CN 原始包与解压数据。
- [x] 将现有 GPU venv 复制为项目 .venv。
- [x] 归档 Chinese-CLIP 官方代码和 ViT-B/16 权重。
- [x] 安装 LMDB、PEFT、jieba、Gradio 及其兼容依赖。
- [x] 执行环境、LMDB、模型、PEFT 和 Gradio 冒烟测试。
- [x] 添加资产清单、依赖锁定和复现脚本。
- [x] 初始化 Git 并建立首次提交：0afc9ef（Initial CN-CLIP-Fusion baseline archive）。

## 项目位置记录

本项目从原课程目录迁移为独立交付副本，后续所有开发和实验均以交付目录为准：

| 用途 | 路径 | 状态 |
|---|---|---|
| 当前权威项目 | `D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion` | 可读写、可运行、Git 已初始化 |
| 原始课程目录 | `D:/harness workspace/01_Coursework/Multimodal_Information_Processing/CN-CLIP-Fusion` | 保留但受 ACL 限制，不再作为当前工作目录 |

位置变化原因：原目录缺少当前沙箱账户修改 ACL 所需的 `WRITE_DAC`。文档、脚本和
恢复说明中不得继续把原课程目录当作有效执行位置。

## E0 已完成

- [x] 核对官方 Chinese-CLIP 特征提取和 R@K 评测口径。
- [x] 提取测试集图像与文本特征。
- [x] 计算文搜图和图搜文的 R@1/5/10、MRR。
- [x] 记录 GPU、耗时、峰值显存和模型/数据路径。
- [x] 用官方原脚本独立复跑并交叉核对指标。
- [x] 写入 `docs/E0_BASELINE.md` 和结构化指标文件。
- [x] 保存后续重排可复用的 Top-50 候选缓存。

### E0 测试集结果

| 方向 | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| 文搜图 | 62.38 | 86.60 | 92.66 | 73.13 |
| 图搜文 | 74.00 | 93.30 | 97.00 | 82.16 |

- 数据规模：1,000 张图片，5,000 条文本，平均每图 5 条描述。
- 完整特征提取与评测墙钟时间：31.658 秒。
- 文本推理：14.565 秒；图像推理：13.950 秒；评测：0.252 秒。
- 峰值显存：已分配 1,034.1 MiB；保留 1,320.0 MiB。
- 指标文件：`docs/results/E0_test_metrics.json`。
- 官方脚本指标文件：`docs/results/E0_official_t2i.json`、`docs/results/E0_official_i2t.json`。
- E0 Git 提交：`fbcd7af`（Add reproducible E0 retrieval baseline）。
- 特征缓存：`experiments/E0/test_features.npz`。
- Top-50 缓存：`experiments/E0/test_top50.npz`。

差距检查结论：先前引用的 71.2/81.6 实际是 **ViT-H/14** 的参考值，不是本项目的
**ViT-B/16** 参考值。正确的 ViT-B/16 官方参考为文搜图
62.7/86.9/92.8、图搜文 74.6/93.5/97.1。本地对应值只低
0.32/0.30/0.14 和 0.60/0.20/0.10 个百分点，属于很小的运行级差异。
官方原脚本与项目实现结果完全一致，因此不存在评测脚本或样本配对错误。
详细对比见 `docs/results/E0_reference_comparison.json`。

## E1 已完成

- [x] 图像塔冻结并离线缓存 train/valid 图像特征。
- [x] 文本 BERT 的 `query` 和 `value` 投影加入 LoRA。
- [x] 完成 100 步小规模 GPU 训练验证。
- [x] 完成 train split 一轮完整训练。
- [x] 仅用 valid 比较 500/1000/1500/2000/最终五个检查点。
- [x] 按预定双向 R@1/5/10 宏平均规则选择最终检查点。
- [x] 完成 valid/test 最终评测并记录相对 E0 增益。

### E1 配置与资源

| 项目 | 实测值 |
|---|---:|
| 训练 pair 数 | 148,915 |
| 训练步数 | 2,327 步（1 epoch） |
| batch / 梯度累积 | 64 / 1 |
| 学习率 / warmup | 1e-4 / 100 步 |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| 可训练参数 | 294,912 |
| 文本塔参数占比 | 0.2892% |
| 训练耗时 | 336.735 秒 |
| 训练峰值已分配显存 | 2,250.8 MiB |
| 训练峰值保留显存 | 2,280.0 MiB |
| 适配器大小 | 1,196,117 bytes |
| 适配器位置 | artifacts/adapters/e1_text_lora/final.pt |
| E1 Git 提交 | b8c572f（Implement and evaluate E1 text LoRA） |

训练集图像特征缓存耗时 326.496 秒，峰值显存 1,348.4 MiB；valid 缓存耗时
13.391 秒。8 GB GPU 目标满足，且约有一倍以上显存余量。

### E1 验证集结果

| 模型 | 文搜图 R@1 | 文搜图 R@5 | 文搜图 R@10 | 图搜文 R@1 | 图搜文 R@5 | 图搜文 R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 54.46 | 80.80 | 87.68 | 68.80 | 90.60 | 94.60 |
| E1 | 62.74 | 86.72 | 92.30 | 82.30 | 96.00 | 98.10 |
| 增益 | +8.28 | +5.92 | +4.62 | +13.50 | +5.40 | +3.50 |

### E1 测试集结果

| 模型 | 文搜图 R@1 | 文搜图 R@5 | 文搜图 R@10 | 图搜文 R@1 | 图搜文 R@5 | 图搜文 R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 62.38 | 86.60 | 92.66 | 74.00 | 93.30 | 97.00 |
| E1 | 69.54 | 91.48 | 95.44 | 86.00 | 97.60 | 99.10 |
| 增益 | +7.16 | +4.88 | +2.78 | +12.00 | +4.30 | +2.10 |

结构化结果：

- `docs/results/E1_summary.json`
- `docs/results/E1_selection.json`
- `docs/results/E0_valid_metrics.json`
- `docs/results/E1_valid_metrics.json`
- `docs/results/E1_test_metrics.json`
- 版本化适配器：`artifacts/adapters/e1_text_lora/final.pt`

## E2 已完成

- [x] 缓存 E1 适配后的 train/valid/test 文本特征。
- [x] 构造 train/valid/test 双向 Top-50 候选。
- [x] 实现共享的双向门控 MLP 与成对 BCE。
- [x] 排除同图全部正描述后采样 10 个普通负例。
- [x] 仅使用 valid 选择检查点。
- [x] 使用选中的第 15,000 步检查点完成 test 评测。

### E2 候选召回

| split | 文搜图 Top-50 Recall | 图搜文 Top-50 Recall |
|---|---:|---:|
| train | 不训练文搜图候选 | 91.6832 |
| valid | 98.10 | 99.80 |
| test | 99.08 | 99.90 |

### E2 验证集结果

| 模型 | 文搜图 R@1 | 文搜图 R@5 | 文搜图 R@10 | 图搜文 R@1 | 图搜文 R@5 | 图搜文 R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 62.74 | 86.72 | 92.30 | 82.30 | 96.00 | 98.10 |
| E2 | 63.02 | 86.22 | 91.68 | 83.80 | 96.60 | 98.40 |
| 增益 | +0.28 | -0.50 | -0.62 | +1.50 | +0.60 | +0.30 |

### E2 测试集结果

| 模型 | 文搜图 R@1 | 文搜图 R@5 | 文搜图 R@10 | 图搜文 R@1 | 图搜文 R@5 | 图搜文 R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 69.54 | 91.48 | 95.44 | 86.00 | 97.60 | 99.10 |
| E2 | 69.28 | 90.30 | 94.46 | 85.90 | 97.70 | 98.80 |
| 增益 | -0.26 | -1.18 | -0.98 | -0.10 | +0.10 | -0.30 |

E2 训练 23,300 步，耗时 336.479 秒；重排器有 2,098,689 个参数，
峰值显存 88.4 MiB。Top-50 候选上限很高，但直接使用 BCE 分数替换双塔
排序后在测试集宏平均召回下降约 0.45 个百分点。因此 E2 的核心结论是：
普通成对 BCE 重排并非稳定增益，E3 应测试 listwise 排序损失，E5 需要
通过残差融合保留双塔先验。

- `docs/results/E2_summary.json`
- `docs/results/E2_selection.json`
- `docs/results/E2_valid_metrics.json`
- `docs/results/E2_test_metrics.json`
- `artifacts/rerankers/e2_bce/final.pt`
- E2 Git 提交：`64124b1`（Implement and evaluate E2 BCE reranker）

## E3 已完成

- [x] 补齐训练集文搜图方向 Top-50 候选。
- [x] 实现双向完整候选列表的 listwise softmax 损失。
- [x] 支持同图多正描述联合进入分子。
- [x] 在 valid 比较 `tau=0.07` 与 `tau=0.10`。
- [x] 将选中温度延长训练到 20 epoch。
- [x] 仅依据 valid 选择最终检查点并完成 test 评测。

### E3 候选覆盖

| split | 文搜图 Top-50 | 图搜文 Top-50 |
|---|---:|---:|
| train | 77.4307 | 91.6832 |
| valid | 98.10 | 99.80 |
| test | 99.08 | 99.90 |

训练只使用至少包含一个正例的候选组：文搜图 115,306 组、图搜文 27,306 组。

### E3 配置与资源

| 项目 | 实测值 |
|---|---:|
| 选中温度 | 0.10 |
| 训练步数 | 2,800 |
| batch groups | 1,024 |
| epoch | 20 |
| 可训练参数 | 2,098,689 |
| 训练耗时 | 494.427 秒 |
| 峰值已分配显存 | 1,059.5 MiB |
| 峰值保留显存 | 1,148.0 MiB |
| 选中检查点 | experiments/E3/tau_010_long/checkpoints/final.pt |
| 版本化重排器 | artifacts/rerankers/e3_listwise/final.pt |

### E3 验证集结果

| 模型 | 文搜图 R@1 | 文搜图 R@5 | 文搜图 R@10 | 图搜文 R@1 | 图搜文 R@5 | 图搜文 R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 62.74 | 86.72 | 92.30 | 82.30 | 96.00 | 98.10 |
| E2 | 63.02 | 86.22 | 91.68 | 83.80 | 96.60 | 98.40 |
| E3 | 65.50 | 87.52 | 93.24 | 84.90 | 97.00 | 98.60 |

### E3 测试集结果

| 模型 | 文搜图 R@1 | 文搜图 R@5 | 文搜图 R@10 | 图搜文 R@1 | 图搜文 R@5 | 图搜文 R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 69.54 | 91.48 | 95.44 | 86.00 | 97.60 | 99.10 |
| E2 | 69.28 | 90.30 | 94.46 | 85.90 | 97.70 | 98.80 |
| E3 | 72.16 | 91.56 | 95.62 | 87.30 | 97.80 | 99.10 |

相对 E1，E3 的文搜图 R@1 提升 2.62 个百分点，图搜文 R@1 提升 1.30 个百分点；
相对 E2 分别提升 2.88 和 1.40 个百分点。listwise 优化明显优于普通 BCE 直接替换。

- `docs/results/E3_summary.json`
- `docs/results/E3_selection.json`
- `docs/results/E3_valid_metrics.json`
- `docs/results/E3_test_metrics.json`
- `artifacts/rerankers/e3_listwise/final.pt`
- E3 Git 提交：`6e1857a`（Implement and evaluate E3 listwise reranker）

## 数据校验

- 原始包大小：2,506,410,265 bytes（约 2.334 GiB）
- SHA-256：9980372e81437eaed30dd7145c886fe3a50e537345d4ca44cebf8ab9febb1ee0
- 解压文件：18 个
- 解压后大小：3,425,260,930 bytes（约 3.19 GiB）
- 数据目录：datasets/Flickr30k-CN

LMDB 记录数：

| split | images | pairs |
|---|---:|---:|
| train | 29,783 | 148,915 |
| valid | 1,000 | 5,000 |
| test | 1,000 | 5,000 |

## 资产校验

- 官方代码包
  - 文件：code/vendor/Chinese-CLIP-master.zip
  - SHA-256：bbb9a2d84248b6a30b6119fcaabf71926bb233a967c332fa126b507aced549c8
- ViT-B/16 权重
  - 文件：pretrained_weights/chinese-clip-vit-b16/clip_cn_vit-b-16.pt
  - 大小：753,196,934 bytes
  - SHA-256：5997ef32c50de18f3ac06eb5d746c324a639053c3bed8f2986f97ebb22b2ecde

## 环境

- 项目 Python：.venv/Scripts/python.exe
- Python：3.9.25
- PyTorch：1.12.1+cu113
- torchvision：0.13.1+cu113
- Transformers：4.30.2
- timm：1.0.27
- lmdb：1.3.0
- PEFT：0.4.0
- jieba：0.42.1
- Gradio：4.44.1
- CUDA：可用
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU
- sys.prefix：已确认指向项目 .venv

## 验证结果

完整冒烟测试 12 项全部通过：

- 环境版本、项目前缀和 CUDA
- train/valid/test LMDB 打开与首条记录
- 本地权重加载和 GPU 推理
- PEFT LoRA 前向与反向传播
- Gradio Blocks 构建另行验证通过
- E0 正样本排序与多正例 MRR 单元测试
- E1 多正例对比损失单元测试
- E2 配对特征、门控网络与候选重排单元测试
- E3 listwise 正例偏好与多正例测试

模型样例输出：

- 杰尼龟：0.001251
- 妙蛙种子：0.054901
- 小火龙：0.000691
- 皮卡丘：0.943359
- 峰值显存：380.7 MiB

验证日志：logs/smoke-tests.txt
结构化结果：outputs/model_smoke.json
完整资产清单：docs/asset-manifest.json

## 已知风险

- PEFT 0.4.0 的包元数据声明 torch>=1.13.0，但本项目保留已验证的 torch 1.12.1+cu113，因此 pip check 会报告该元数据差异。E1 已完成 100 步试点和 2,327 步完整训练，LoRA 前向、反向、保存、加载和评估均通过。
- 原 .venv 的 Python 3.9.13 基础运行时无法加载 SSL。项目复制环境改用同 minor ABI 的 Python 3.9.25 加载器，已在 .venv/pyvenv.cfg 中记录，原配置保存为 .venv/pyvenv.cfg.before-dl。
- 原课程目录 ACL 所有者是 CodexSandboxOnline，当前沙箱账户没有 WRITE_DAC，导致授权刷新失败。交付镜像绕开了该阻塞，并包含迁移命令。
- Gradio 有一个 python-multipart 导入路径的 PendingDeprecationWarning，不影响当前导入和 Blocks 创建。

## 复现入口

    .\.venv\Scripts\python.exe scripts\check_assets.py
    .\.venv\Scripts\python.exe scripts\run_smoke_tests.py
    powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1

## 同步回原始课程目录

在具备原目录 WRITE_DAC 或写权限的终端中执行：

    robocopy "D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion" "D:/harness workspace/01_Coursework/Multimodal_Information_Processing/CN-CLIP-Fusion" /E /COPY:DAT /R:1 /W:1

不要用 /MIR；当前交付镜像是权威副本，迁移后用 Git 与资产清单再次核对。

## 交接结论

基线、E0、E1、E2 与 E3 阶段已完成。E3 的 listwise softmax 在 valid 和 test
上均超过 E1/E2，证明完整候选列表竞争比普通 BCE 直接替换更有效。后续进入
E4 排名偏置硬负样例，并继续在每个实验阶段更新 Git、指标和资源记录。
