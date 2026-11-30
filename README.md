# MSSF-PP退化与门控
基于 MSSF-PP 的 TJ4D 三维目标检测课程项目。展示名称为 **MSSF-PP+**：两阶段融合更新门控 + 图像退化训练。

## 项目内容
- `mssf_pp/`：模型、数据适配和推理。
- `configs/`：原配置及四组消融说明；实际开关在 `mssf_pp/variants.py`。
- `demo/`：中文相机 / 三维点云 / BEV 对比界面、独立 FastAPI 服务。
- `runs/experiments/`：六组实验的有效配置、代码版本和初始化权重哈希。
- `runs/robustness/`：2040 帧验证集，原图和六种固定退化的真实指标。
- `environment/`：固定框架依赖、作者修改记录和安装资料。
- `docs/`：安装、模型流程和答辩说明。

## 六组正式结果
均为第 40 轮权重，5706 训练帧 / 2040 验证帧，batch 8。3D mAP 使用原评测器 Overall_3D_hard。
| 方法 | 种子 | 原图 3D mAP | 六种退化平均 |
|---|---:|---:|---:|
| 原版 | 7 | 42.7493 | 31.7662 |
| 仅门控 | 7 | 42.3288 | 31.6685 |
| 仅退化训练 | 7 | 44.1250 | 41.0652 |
| 门控＋退化训练 | 7 | 45.5183 | 41.9416 |
| 原版 | 19 | 40.9248 | 30.4587 |
| 门控＋退化训练 | 19 | 43.6604 | 40.6952 |

主要收益来自退化训练；仅门控没有整体收益。门控在退化训练基础上的独立消融只完成种子 7，不宣称跨种子稳定。合成图像退化不等同于真实恶劣天气。

## 数据与大型附件
**完整原始数据和预处理数据不上传到 GitHub。** 请自行取得 TJ4DRadSet，并按 docs 中的数据准备说明生成 infos 和视野裁剪点云。
六组最终权重、内置配对样本及离线答辩包通过 Releases 附件提供；只有完成上传和校验后才发布。
starter-assets.zip 解压到仓库根目录，恢复 assets/，包含入口所需的最小配对样本、初始化及历史参考权重。
final-weights.zip 包含六组最终权重；assets-manifest.json 提供 SHA256。
离线展示包保留 60 帧选定样本用于回放，不包含完整训练或验证数据集。

## 离线答辩
下载并解压 `MSSF-PP-Defense.zip`，运行 `start.bat`，或 `python start.py`。
需要已有 Python 和现代浏览器，无需 GPU、WSL、SSH 或网络。
60 帧、2 个正式模型、7 种输入条件，共 840 组真实预测；绿色真实框，模型 A 青色，模型 B 橙色。
切换样本或退化条件后，点击“运行真实模型对比”。离线模式读取保存的预测。
完整定量指标来自全部 2040 帧；60 帧展示子集不用于精度结论。

## 在线与训练
模型环境为 Linux / WSL2 + NVIDIA CUDA + Python 3.9，具体固定版本见 `environment/runtime-lock.json`。
展示环境独立，依赖见 `environment/demo-requirements.lock.txt`。
```bash
python team.py check --gpu 4
python team.py train --variant combined --seed 7 --gpu 4 --data-root /绝对路径/processed
python team.py evaluate --variant combined --checkpoint /绝对路径/epoch_40.pth --gpu 4 --data-root /绝对路径/processed
python team.py serve
```
原服务器开发根目录：`/data/yangxihao/MSSF-PP-Team/`。正式实验仅使用物理 GPU4、5，进程内部 cuda:0。完整数据不进入源码目录。
这是已验证服务器环境的归档；换机器还需按文档安装并修改路径，不能把源码下载等同于环境已配置完成。

## 方法与来源
门控放在两阶段 `updated_query` 写回体素前，保留原采样、注意力和语义重加权。末层零初始化，初始系数为 1。
训练时 50% 原图，其余等概率变暗、模糊或局部遮挡，保持雷达、标定和标签一致。
MSSF: https://arxiv.org/abs/2411.15016
CramNet: https://arxiv.org/abs/2210.09267
保留 OpenMMLab 许可证与 NOTICE；课程改动不宣称独立原创检测框架。
