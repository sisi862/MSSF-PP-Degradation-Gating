# 来源与修改说明

MSSF 原论文：Liu, Hongsi; Liu, Jun; Jiang, Guangfeng; Jin, Xin. *MSSF: A 4D Radar and Camera Fusion Framework With Multi-Stage Sampling for 3D Object Detection in Autonomous Driving*. IEEE Transactions on Intelligent Transportation Systems, 26(6), 8641–8656, 2025. DOI: [10.1109/TITS.2025.3554313](https://doi.org/10.1109/TITS.2025.3554313).

作者代码：[EricLiuhhh/MSSF](https://github.com/EricLiuhhh/MSSF)。本项目使用用户现有复现工程的 `mssf-tj4d` 分支，提交 `9e75f7c71f4292c5a4f8b083dfff8cee62682b1a`。源码包含 OpenMMLab / MMDetection3D 的代码，各文件原版权声明保留。

本次MSSF快照没有根目录LICENSE文件。另从本机已有MMDetection3D仓库取得其Apache-2.0许可证，附为 `LICENSE-OpenMMLab`，用于保留上游框架许可文本；这不代替MSSF作者新增部分的授权声明，也不表示作者已为全部新增代码指定同一许可证。分发时保留来源说明，不将此工程描述为从头自主实现。

本次修改：提取 MSSF-PP 专用模型和 TJ4D 数据适配；调整导入路径；将专用组件注册为 `Course...` 名称；参数名称、网络计算和评测算法保持原实现。数据转换器只提取 TJ4D 使用的函数及辅助函数。新增便携运行入口、缓存/输出路径管理、JSON 预测接口和基线审计工具。模型迁移不是算法创新。

`environment/baseline.patch` 记录导出时已有的未提交改动：pillar_scatter_fuse.py 一行尾部空白。`environment/extraction.json` 记录来源文件哈希和权重哈希，`runtime-lock.json` 固定修改版框架归档。`server-pip-freeze.txt` 是原环境审计记录，含旧机器安装路径；安装使用便携的 requirements.txt 和 constraints.txt，不直接安装该审计文件。

固定框架归档内部保留其完整注册导入链，含其他模型与数据集源码，用作依赖；不会将其描述成已经完成框架级最小裁剪。后续算法修改应在课程模型中完成，单独记录实验结果。
