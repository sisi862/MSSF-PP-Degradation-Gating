# 实际验收记录

日期：2026-11-24。执行位置：`/data/yangxihao/MSSF_PP_Course_build/`。环境：Python3.9.17、锁定版本依赖、Linux、RTX3090。原代码仓库未改动，原有未提交的行尾空白和 `.vscode/` 状态保留。

| 验收项 | 结果与证据 |
|---|---|
| 依赖来源与CUDA | 通过；[environment.json](evidence/environment.json)记录mmdet3d来源是独立输出缓存，并实际执行CUDA体素化 |
| 已有权重 | `strict=True`加载通过；535个state_dict键与原类一致 |
| 同输入预测 | 验证索引0、680、1360，固定种子7；类别、框数、框参数、分数全部一致，最大绝对误差0；见[比较报告](evidence/migration_comparison.json) |
| 单帧文件接口 | 000000图像＋裁剪点云＋KITTI标定成功推理；见[prediction.json](evidence/prediction.json) |
| 单帧预处理 | 000000原点云2521×9，裁剪后1524×9；转换三个infos成功 |
| 小样本评测 | 前3帧完成TJ4D评测，数据集和评测器使用同一subset infos |
| 完整评测 | 2040帧完成；[全部指标](evidence/full_metrics.json) |
| 梯度与保存 | 两次迭代有限损失与梯度，保存iter_2.pth；[日志](evidence/train_smoke.log) |
| 恢复训练 | 从iteration2恢复至iteration3，保存iter_3.pth；[日志](evidence/train_resume.log) |
| 本地轻量测试 | Python3.9语法、模型计算AST一致性、依赖哈希、归档防越界/损坏、服务器产物路径限制共5项通过 |

完整验证集按现有总体hard口径比较，单位为百分数：

| 指标 | 原独立训练权重评测 | 本工程复测 |
|---|---:|---:|
| Overall 3D easy | 47.4172 | 47.4172 |
| Overall 3D moderate | 43.5933 | 43.5933 |
| Overall 3D hard | 42.2060 | 42.2060 |
| Overall BEV easy | 55.8977 | 55.8977 |
| Overall BEV moderate | 51.4887 | 51.4891 |
| Overall BEV hard | 49.8388 | 49.8388 |

总体hard指标一致。BEV moderate相差0.0004个百分点，需区分严格的逐帧确定性对比和完整运行的微小浮点/随机差异；这里不声称所有指标逐位相同。首次未固定随机种子的预测比较未通过严格容差，固定种子后上述三帧完全一致。尚未对所有稀疏算子做确定性溯源。模型代码另通过AST比较确认计算逻辑只发生导入和注册别名调整。

原参考结果来自工作区 `output/MSSF_group_meeting/metrics_pp.json` 的 `trained_eval` 字段；没有使用作者权重复测字段，也没有用论文数值替代迁移前基线。

## 尚未完成的环境验收

实际队友Windows/WSL2电脑上的全新安装未执行。服务器尝试联网解析和下载锁定依赖时返回 `Network is unreachable`；已停止本次下载重试，未修改原Python环境。安装器提供锁定版本、明确安装源、超时和离线wheel入口，但尚未完成干净环境的依赖解析/安装验收，因此不能保证所有安装源当前可达或所有新显卡兼容。

未重新完整训练40轮，未加入算法创新、交互网页或多随机种子统计。短训练和单帧样本仅用于验收代码链路。
