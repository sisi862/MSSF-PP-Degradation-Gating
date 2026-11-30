# 先沿着一帧数据读代码

从 `configs/tj4d_mssf_pp.py` 找 `model` 与 `test_dataloader.dataset.pipeline`。`type` 的 `Course` 前缀只用于找到本工程的类；框架默认作用域仍是 `mmdet3d`。

```text
9 列雷达点 → 取 [0,1,2,8,5] → XYZ、绝对径向速度、Power
图像 → ResNet50 → 图像 FPN 的 5 个尺度
             ↓
柱体预处理 → PillarFeatureNet [K,64]
             ↓
scatter.py   第一阶段：体素质心投影、图像采样、聚合回 BEV
             ↓ [B,128,496,432]
backbone.py  第二阶段：下采样后再次投影、采样和融合
             ↓ 三个尺度的 BEV
SECONDFPN → Anchor3DHead → 类别、3D 框、方向 → NMS
```

`K` 随当前 batch 的非空柱数变化。柱尺寸是 `[0.16,0.16,6]` 米；两次融合另按 `[0.16,0.16,0.15]` 和 `[0.32,0.32,0.15]` 米划分三维体素。不能把这三种划分混为一个 voxel_size。

| 文件 | 阅读重点 |
|---|---|
| `mssf_pp/models/detector.py` | 分派图像、点云和标定；预测与训练损失的总入口 |
| `mssf_pp/models/scatter.py` | 第一轮融合，柱体分支与图像融合分支拼接 |
| `mssf_pp/models/backbone.py` | 第二轮融合、BEV 特征提升、语义辅助监督 |
| `mssf_pp/models/fusion.py` | 按每帧非空体素调用跨模态注意力 |
| `mssf_pp/models/attention.py` | 可学习偏移、采样权重及多尺度可变形采样 |
| `mssf_pp/models/projection.py` | 坐标投影、撤销几何增强、图像特征采样 |
| `mssf_pp/models/semantic_head.py` | 前景标签、语义预测与辅助损失 |
| `mssf_pp/data/dataset.py` | infos → 帧路径、标定与真实框；相机框转雷达坐标 |
| `mssf_pp/data/metric.py` | 保持原 TJ4D 的预测转换与评测口径 |

运行时，单帧流水线产出 `inputs.points`、`inputs.img` 和 `data_samples`。DataLoader 组批后，`Det3DDataPreprocessor` 堆叠图像到 `inputs.imgs`，并生成柱体 `inputs.voxels`。模型从同一帧的元信息读取标定和增强记录，把雷达体素投到该帧图像上。

练习：在 `detector.py` 的 `extract_pts_feat` 断点中找到四项：图像形状、逐帧点数、柱子数、`lidar2img`。再分别进入 scatter 和 backbone 的融合调用，解释为什么同一批数据会采样图像两次。调试时用 `--workers 0`，避免数据加载进程使断点难以追踪。

输出 `prediction.json` 中框的原点是底面中心，yaw 绕 Z 轴。将来画在相机图像上必须先用标定转换；不能把雷达坐标直接当成相机坐标。框字段为 `[x,y,z,dx,dy,dz,yaw]`，类别顺序固定为 Pedestrian、Cyclist、Car、Truck。
