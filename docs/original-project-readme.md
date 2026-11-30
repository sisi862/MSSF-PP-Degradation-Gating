# MSSF-PP 大作业工程

这是基于已复现的 **MSSF-PP / TJ4DRadSet** 整理的课程工程。队友从 `scripts/` 操作；修改模型从 `mssf_pp/models/` 入手。当前提供预处理、训练、评测和单帧 JSON 预测，交互网页后续接入。

模型是 **4D 雷达＋相机融合的三维目标检测**。PP 使用 PointPillars 主干，但融合分支仍需 spconv / CUDA。支持目标为 **WSL2/Linux x86_64＋Python 3.9＋NVIDIA GPU**。本次服务器验收使用 RTX 3090；队友显卡是否兼容这套旧版 CUDA 依赖，以环境检查和单帧实测为准。

## 先认识目录

| 目录 | 队友在这里做什么 |
|---|---|
| `configs/tj4d_mssf_pp.py` | 看网络结构、增强、学习率和训练周期 |
| `mssf_pp/models/` | 看或改两次融合、注意力、语义监督及检测器 |
| `mssf_pp/data/` | 看 TJ4D 预处理、样本读取与评测适配 |
| `scripts/` | 运行环境检查、预处理、训练、评测、预测 |
| `environment/` | 安装锁定依赖、追溯原代码和已有修改 |
| `docs/` | 学习流程、修改方法、验收记录 |

底层修改版 MMDetection3D 封装在约 1 MB 的 `environment/mssf-runtime.zip`，运行时校验 SHA256 后解压到**输出目录的缓存**。它保留通用框架及其原有注册导入链，因此依赖包内部仍有其他模型；课程源码和命令仅暴露 MSSF-PP / TJ4D。不需要克隆、安装或引用原服务器仓库。`Course...` 注册名把课程模块与依赖里的原类区分开，权重参数名保持不变。

## 安装

在 WSL2 的 Linux 文件系统中解压工程，进入 `MSSF-PP-Course`。建议工作文件放在 Linux 用户目录，避免大量小文件跨 `/mnt/c` 读写。

已有 Conda 的情况下创建独立环境：

```bash
conda create -n mssf-course python=3.9 pip -y
conda activate mssf-course
export COURSE_RUNS="$HOME/mssf-course-runs"
mkdir -p "$COURSE_RUNS"
python -B environment/install.py --out-dir "$COURSE_RUNS/install"
python -B scripts/check_env.py --out-dir "$COURSE_RUNS/check"
```

输入：锁定依赖、联网安装源和可用 GPU。输出：`install/install.log`、`check/environment.json`。验收：环境报告 `ok: true`、`voxelization_cuda: passed`，且 `mmdet3d_path` 指向输出目录里的框架缓存。若安装失败，先看安装日志；若 CUDA 失败，先在 WSL2 执行 `nvidia-smi`，再检查 Python 版本、驱动和显卡架构，详见 [安装说明](installation.md)。

本地 Windows 上的 Python 仅能运行导出/校验等轻量工具。训练、评测和预测命令请在 WSL2 中执行。**尚未在实际队友 WSL2 电脑完成全新安装验收**，不要把服务器测试等同于每台电脑均已兼容。

## 第一项练习：单帧预测

先准备模型权重，以及同帧的图像、**9 列 float32、已做视野裁剪**的雷达点云和标定文件。权重、数据不打进代码包；已有独立训练权重位于服务器 `/data/yangxihao/MSSF_repro/train_b8/epoch_40.pth`，它的 SHA256 记在 `environment/extraction.json`。由组内按数据集使用条款分发需要的配对样本与权重。

下面的变量均设为自己的 **WSL2 绝对路径**；`DATA` 包含 `training/`。相同帧号不能混用不同时间的标定或图像。

本工作区已经另存模型权重及000000配对样本，具体位置和可直接复制的命令见 [练习资产说明](sample-assets.md)。

```bash
export DATA="$HOME/datasets/MSSF_TJ4D"
export WEIGHT="$HOME/weights/epoch_40.pth"
export FRAME=000000
python -B scripts/predict.py \
  --data-root "$DATA" --checkpoint "$WEIGHT" \
  --image "$DATA/training/image_2/$FRAME.png" \
  --points "$DATA/training/velodyne_reduced/$FRAME.bin" \
  --calib "$DATA/training/calib/$FRAME.txt" \
  --score-thr 0.30 --out-dir "$COURSE_RUNS/predict-$FRAME"
```

输出：`prediction.json`，包含框、类别、置信度、显示下标和完整坐标约定。目前是可供后续 demo 使用的数据接口。框是**雷达/LiDAR 坐标系**：X 前、Y 左、Z 上，位置为底面中心，长度单位米，yaw 单位弧度。`--score-thr` 只改变显示下标，保留模型后处理输出的全部框；模型本身的最低分与 NMS 阈值仍来自基线配置。

验收练习：打开 JSON，找到 `classes`、第一条 `boxes`、对应的 `scores` 和 `labels`。把显示阈值改成 `0.60`，说明为什么显示下标会变化，而正式评测口径没有变化。

## 从小样本走向实验

**小样本预处理**。输入目录必须已按原复现流程补充绝对径向速度，点云每点 9 列；本工程不把原始 8 列点云自动转换成 9 列。输入含 `ImageSets/` 及 `training/{image_2,velodyne,label_2,calib}`。

```bash
python -B scripts/prepare_data.py --data-root "$DATA" \
  --frames 000000 --out-dir "$COURSE_RUNS/prepared-one"
```

输出包括复制的 `sample_input/`、`training/velodyne_reduced/` 和三个 `kitti_infos_*.pkl`。单帧练习把同一帧放进 train/val，**仅用于验证链路，不是有效的实验划分**。验收时比较输入和输出点数，确认每点仍有 9 列。完整预处理省略 `--frames`，沿用原 ImageSets 的训练/验证划分；始终使用新输出目录，不覆盖原始数据。

**短训练**。下面从已有模型继续两步，只用于检查反向传播和存盘，不作为新的基线成绩：

```bash
python -B scripts/train.py \
  --data-root "$COURSE_RUNS/prepared-one/sample_input" \
  --info-root "$COURSE_RUNS/prepared-one" --checkpoint "$WEIGHT" \
  --max-iters 2 --batch-size 1 --workers 0 \
  --out-dir "$COURSE_RUNS/train-smoke"
```

验收：日志中有有限的分类、回归和语义损失，生成 `iter_2.pth`。恢复时加 `--resume`，将 `--checkpoint` 指向该文件，并把 `--max-iters` 改为 `3`，另用一个输出目录。`max-iters` 是总迭代上限，不是增加的迭代数。

**评测**。先验收 3 帧，再省略 `--samples 3` 跑完整验证集：

```bash
python -B scripts/evaluate.py --data-root "$DATA" --checkpoint "$WEIGHT" \
  --samples 3 --workers 0 --out-dir "$COURSE_RUNS/eval-three"
```

验收：`metrics.json` 和 `test_evaluator/` 下有预测结果。小样本 AP 只验证代码可执行，不用于和论文比较。若 infos 与原图分开存放，加 `--info-root`；它必须同时包含 infos 和 `training/velodyne_reduced/`。

**正式训练**。使用完整数据，省略 `--max-iters` 与 `--checkpoint`，通过 `--pretrained` 传入原 COCO 图像预训练权重；其余保持配置里的 batch=8、40 epoch、增强和调度。先确认显存是否足够，改变 batch 或调度应另列实验，不能默认为同一基线。

```bash
python -B scripts/train.py --data-root "$DATA" \
  --pretrained "$HOME/weights/htc_r50_fpn_coco-20e_20e_nuim_20201008_211415-d6c60a2c.pth" \
  --out-dir "$COURSE_RUNS/train-baseline"
```

每次运行的输出目录记录 `effective_config.py`、日志和所需产物。选定显卡可在命令前加 `CUDA_VISIBLE_DEVICES=0`。服务器所有输出、安装环境和缓存均须放 `/data/yangxihao/`，并加 `--server`；不要使用示例中的 `$HOME/mssf-course-runs`。

## 学习与验收资料

- [数据与模型流程](model-guide.md)
- [如何修改模型并设置对照](experiments.md)
- [验收结果与未验证范围](validation.md)
- [依赖安装和离线分发](installation.md)

代码源于 [MSSF 作者仓库](https://github.com/EricLiuhhh/MSSF)，本次基于现有 `mssf-tj4d` 分支提交 `9e75f7c71f4292c5a4f8b083dfff8cee62682b1a` 及记录的未提交修改提取。保留各文件版权声明，附 [OpenMMLab 许可证](../LICENSE-OpenMMLab) 和 [来源说明](../NOTICE.md)。
