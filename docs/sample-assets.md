# 内置练习资产

完整包的权重位于assets/weights，数据位于assets/sample。从根目录运行 `python -B team.py verify` 和 `python -B team.py predict`，入口自动寻找文件。图像、原始雷达、标定和标注在assets/sample/sample_input/training，裁剪雷达在assets/sample/training/velodyne_reduced。仅有000000一帧，供链路检查使用。
