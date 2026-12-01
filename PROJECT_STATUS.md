# CN-CLIP-Fusion 项目交接状态

## 基本信息

| 项目 | 内容 |
|---|---|
| 项目简称 | CN-CLIP-Fusion |
| 方案版本 | V2.0 |
| 最后更新 | 2026-12-01，Asia/Shanghai |
| 当前阶段 | 项目基线归档完成；环境、依赖、数据、权重和冒烟测试均已通过 |
| 交付目录 | D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion |
| 原始课程目录 | D:/harness workspace/01_Coursework/Multimodal_Information_Processing/CN-CLIP-Fusion |
| 下一步 | 实现并运行 E0 零样本双塔检索基线 |

## 已完成

- [x] 建立可写交付项目和交接文档。
- [x] 归档 Flickr30K-CN 原始包与解压数据。
- [x] 将现有 GPU venv 复制为项目 .venv。
- [x] 归档 Chinese-CLIP 官方代码和 ViT-B/16 权重。
- [x] 安装 LMDB、PEFT、jieba、Gradio 及其兼容依赖。
- [x] 执行环境、LMDB、模型、PEFT 和 Gradio 冒烟测试。
- [x] 添加资产清单、依赖锁定和复现脚本。
- [x] 初始化 Git 并建立首次提交：0afc9ef（Initial CN-CLIP-Fusion baseline archive）。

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

完整冒烟测试 5 项全部通过，耗时约 10.7 秒：

- 环境版本、项目前缀和 CUDA
- train/valid/test LMDB 打开与首条记录
- 本地权重加载和 GPU 推理
- PEFT LoRA 前向与反向传播
- Gradio Blocks 构建另行验证通过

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

- PEFT 0.4.0 的包元数据声明 torch>=1.13.0，但本项目保留已验证的 torch 1.12.1+cu113，因此 pip check 会报告该元数据差异。实际 LoRA 前向/反向冒烟测试已通过；长训练前仍需执行 E1 小规模 LoRA 训练并记录显存。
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

基线归档阶段已完成。当前不是“下载完成但未整理”的半成品，而是可直接激活、校验和运行模型冒烟测试的独立项目副本。后续开发应从 E0 零样本双塔检索基线开始，并继续按 PROJECT_STATUS.md 的方式在每个实验阶段更新 Git 与指标记录。
