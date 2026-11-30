# MSSF-PP 队友完整体验包

这个包已经包含 **课程源码、MSSF修改版框架、模型权重、图像预训练权重及000000完整配对样本**。入口统一为根目录的 `team.py`，它会自动定位包里的文件，解压位置可以更换，路径可以含空格。

运行目标：**WSL2/Ubuntu或Linux x86_64、Python3.9、兼容的NVIDIA GPU**。当前在RTX3090/Linux上完成验收；各自WSL2环境还需按下述步骤安装和检查。Python、PyTorch和CUDA相关软件不包含在此压缩包内，首次安装需要联网；已有离线wheel时支持离线安装。

## 包里可以直接找到什么

```text
MSSF-PP-Team/
├── team.py                           队友使用的统一入口
├── README.md / 先看这里.md            本说明
├── assets/
│   ├── manifest.json                 每个资产文件的大小与SHA256
│   ├── weights/epoch_40.pth           已复现的MSSF-PP模型权重
│   ├── weights/image_pretrained.pth   原复现使用的图像预训练权重
│   └── sample/
│       ├── sample_input/training/    图像、9列原始点云、标定、标注
│       ├── training/velodyne_reduced/000000.bin
│       └── kitti_infos_*.pkl          预处理后的样本索引和标注
├── configs/                          网络与实验配置
├── mssf_pp/models/                   主要修改的算法代码
├── mssf_pp/data/                     TJ4D处理与评测
├── scripts/                          可自定义路径的底层命令
├── environment/                      依赖版本、安装器与框架归档
└── docs/                             模型讲解、实验指南与验收记录
```

assets/sample中的样本原始点云是2521×9，裁剪后1524×9；模型流水线再选成XYZ、绝对径向速度、Power这5列。练习样本只有一帧，train和val为同一帧，仅用于检查链路。完整数据版另在datasets/TJ4D中提供真实训练/验证划分，普通体验包需另行准备完整数据集；不能用单帧练习成绩报告泛化精度。

## 第一步：安装并检查

将整个文件夹解压到WSL2的Linux目录，在终端进入该文件夹。已安装Conda的情况下执行：

```bash
conda create -n mssf-team python=3.9 pip -y
conda activate mssf-team
python -B team.py verify
python -B team.py install
python -B team.py check
```

`verify`校验所有内置权重和样本，Windows上的Python也能执行它。`install`将依赖装入当前激活的专用环境，安装日志自动保存在输出目录；`check`检查版本、GPU、框架来源及CUDA体素化算子。若环境报告不是 `ok: true`，先查看日志，不进入正式训练。环境准备细节见 [安装说明](installation.md)（若从根目录阅读本页，对应文件为 `docs/installation.md`）。

程序默认把产物写到解压文件夹旁边的 **MSSF-PP-Team-runs/**，每次运行自动创建独立目录，结束时会打印完整路径。也可使用 `--out-dir /绝对路径/尚不存在的新目录`。选择显卡可加 `--gpu 0`。

服务器操作必须确保环境、数据预处理、日志、权重、临时文件和缓存都在 `/data/yangxihao/`。服务器新建Conda环境时使用 `--prefix /data/yangxihao/...`，并预先指定 `/data/yangxihao/` 下的Conda包缓存和临时目录；调用team.py时加 `--server --out-dir /data/yangxihao/某个新目录`。安装器拒绝修改原 `/home/yangxihao/miniconda3/...` 环境。

## 第二步：运行内置样本

```bash
python -B team.py predict
```

无需填写数据路径或权重路径。输出目录中会生成：

- `prediction.png`：在相机图像上投影显示预测3D框，标签含类别和分数。
- `prediction.json`：模型后处理产生的三维框、类别、分数、坐标系和显示下标。
- `effective_config.py`、`invocation.json`、`command.log`、`render.log`：本次配置、命令和日志。

验收：打开prediction.png，确认输入是000000帧且可以看到预测框；打开JSON，找到对应类别和置信度。调整显示阈值的命令如下，它只影响显示过滤：

包内也附有 [本次实际生成的预期结果图](evidence/team_prediction.png)，便于第一次运行时核对。

```bash
python -B team.py predict --score-thr 0.60
```

## 第三步：验证训练、恢复和评测

```bash
python -B team.py prepare-smoke
python -B team.py train-smoke
python -B team.py evaluate-smoke
```

prepare-smoke在新目录重新生成单帧预处理数据。train-smoke从内置第40轮权重开始继续两步，使用batch=1，输出有限损失和 `iter_2.pth`。evaluate-smoke对内置单帧运行真实评测器，分数仅用于确认链路正常。

把train-smoke终端打印的权重绝对路径复制到下面命令：

```bash
python -B team.py resume-smoke --checkpoint /上次输出目录/iter_2.pth
```

它恢复到总迭代数3，输出 `iter_3.pth`。恢复同一训练与开启新实验是两种操作；结构改变后不应继续恢复旧优化器。

## 修改模型与正式训练

先阅读 [模型流程](model-guide.md) 和 [实验指南](experiments.md)。从根目录阅读本页时，文件位于docs目录。

| 修改意图 | 文件 |
|---|---|
| 两阶段共用的融合逻辑 | mssf_pp/models/fusion.py |
| 可变形采样、注意力 | mssf_pp/models/attention.py |
| 第一阶段融合 | mssf_pp/models/scatter.py |
| 第二阶段融合、BEV主干 | mssf_pp/models/backbone.py |
| 前景语义预测 | mssf_pp/models/semantic_head.py |
| 训练周期、超参数、组件选择 | configs/tj4d_mssf_pp.py |

新增组件需要注册独立名称、在models/__init__.py导入，再在配置或调用处选择它。改变参数形状后，旧模型权重可能无法严格加载。当前原实现的loss_seg_weight乘法被注释，仅改配置不会改变该辅助损失；具体说明见实验指南。

准备完整TJ4D和原划分后，正式训练会自动使用包内图像预训练权重，训练周期等沿用configs配置：

完整训练数据须使用原复现中已补充绝对径向速度的9列点云，且已经生成infos和裁剪点云；原始8列数据不在此入口中自动转换。完整预处理方法见原工程操作说明。

```bash
python -B team.py train --data-root /完整TJ4D的绝对路径
```

如果infos和裁剪点云单独存放，再加 `--info-root /预处理目录绝对路径`。从头训练使用原MSSF的图像分支预训练初始化与冻结策略，完整40轮训练未在本次体验包验收中重新执行。显存不够时可显式调整batch，但应作为实验设置记录。

修改模型结构后，可先用图像预训练初始化做两步检查，避免把不兼容的旧检测器权重强行加载进新结构：

```bash
python -B team.py train --data-root "$PWD/assets/sample/sample_input" \
  --info-root "$PWD/assets/sample" --max-iters 2 --batch-size 1
```

这是结构与梯度验收，使用单帧样本不代表有效的训练实验。通过后再换成完整数据并省略--max-iters。

评测自己训练的模型：

```bash
python -B team.py evaluate --data-root /完整TJ4D的绝对路径 \
  --checkpoint /训练输出目录/epoch_40.pth
```

模型修改后也可先用 `team.py predict --checkpoint /自己的权重.pth` 检查内置单帧。自选图像、雷达和标定时使用 `scripts/predict.py` 的详细参数，参考 [原工程操作说明](original-project-readme.md)。

## 验收范围

已有源码完成完整2040帧评测，总体hard 3D/BEV mAP为42.2060/49.8388。此完整包还会从新的解压位置验证资产哈希、环境、内置样本预测、短训练及恢复，记录在 `docs/team-bundle-validation.json`。实际队友电脑上的全新WSL2安装尚未执行；服务器外网不可达，未完成联网安装的独立环境验收。

本包没有交互网页。当前图片和JSON接口用于后续展示开发。代码与权重来源、许可文本见NOTICE.md和LICENSE-OpenMMLab；样本按TJ4DRadSet使用条款在组内使用。
