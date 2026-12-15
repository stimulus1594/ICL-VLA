# GitHub 工作区快照

目标仓库：<https://github.com/stimulus1594/ICL-VLA>

本仓库保存整个工作区中的源码、配置、脚本、依赖清单、论文、报告、图表、实验结果和运行日志。工作区中的独立 Git 仓库以实际文件纳入快照，包含本地修改；不会把它们变成需要另外获取的 Git 子模块，也不会上传原仓库的历史记录。

以下内容保留在本地，不上传：

- 模型权重、训练 checkpoint、优化器状态和分布式续训文件。
- 训练数据、生成的 DPT 训练轨迹、特征缓存和二进制样本文件。
- Conda / Python 环境、包缓存、编译产物和本机密钥。
- RoboTwin 下载的仿真模型、物体网格和背景纹理；保留下载脚本与文档示例图。

模型配置、tokenizer、下载与校验清单仍保留；不属于训练权重的两个空文本 embedding 作为运行所需资源保留。

视频、超大 TSV 清单和 VLM 预测明细通过 Git LFS 保存。克隆后运行：

```bash
git lfs install
git lfs pull
```

恢复 RoboTwin 仿真资源：

```bash
cd RoboTwin/assets
python _download.py
unzip background_texture.zip
unzip embodiments.zip
unzip objects.zip
```

模型和训练数据的下载方式见各子项目 README 及下载脚本。环境依赖见 `env_lock/` 和各子项目配置。部分脚本保留了原机器的绝对路径，在其他机器上运行前需要按实际位置调整。
