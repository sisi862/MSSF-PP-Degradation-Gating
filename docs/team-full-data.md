# MSSF-PP 完整数据版：TJ4DRadSet

本包在代码、模型权重、图像预训练权重和单帧体验样本之外，还加入了本次MSSF复现使用的 **完整TJ4DRadSet原始输入及已完成的预处理结果**。首次仍需安装WSL2/Linux的Python3.9及GPU依赖，安装操作见后面的入门说明。

```text
MSSF-PP-Team/
├── team.py
├── assets/weights/                     模型与图像预训练权重
├── assets/sample/                      单帧练习
└── datasets/TJ4D/
    ├── raw/
    │   ├── training/image_2/           7757张图像
    │   ├── training/velodyne/          7757帧原始8列雷达
    │   ├── training/calib/             标定
    │   ├── training/label_2/           标注
    │   ├── tj4d_radar_vrc/             逐点绝对径向速度
    │   ├── ImageSets/                  原划分文件
    │   └── README.md / LICENSE.txt / docs/
    ├── processed/
    │   ├── training/velodyne/          7746帧合并后的9列雷达
    │   ├── training/velodyne_reduced/  7746帧视野裁剪雷达
    │   └── kitti_infos_*.pkl           train、val、trainval索引
    ├── manifest.json                  每个文件的大小及SHA256
    └── audit.json                     完整性、划分和字段核对结果
```

图像、标定和标注没有因原始/处理后两个目录而重复存储。入口自动使用raw提供图像和标定，processed提供9列裁剪雷达与索引，包内没有指向原服务器的数据软链接。

实际训练划分为 **5706帧训练＋2040帧验证＝7746帧**。原始数据其余11帧也保留在raw中，但未进入现有train/val划分，所以processed有7746帧是预期结果。原始ImageSets/test.txt原样保留；本工程正式评测仍使用kitti_infos_val.pkl的2040帧，不将它另称为独立测试结果。

进入解压后的MSSF-PP-Team目录，环境安装完成后依次运行：

```bash
python -B team.py verify
python -B team.py verify-data
python -B team.py check
python -B team.py predict
python -B team.py evaluate --samples 3
```

verify校验内置权重与练习样本，verify-data会读完整数据并逐文件校验，耗时取决于磁盘速度。predict仍用000000练习样本，evaluate会自动切换到完整数据版的验证集；--samples 3先验收三帧。

完整验证集评测：

```bash
python -B team.py evaluate
```

在真实训练划分上先做两次迭代，检查新模块的损失和梯度：

```bash
python -B team.py train --max-iters 2 --batch-size 1
```

正式40轮训练：

```bash
python -B team.py train
```

无需再填写本包的数据路径；若显式传入--data-root，将改为使用你指定的数据。--info-root可指定与原图分开的预处理目录。选择GPU用--gpu，指定产物目录用--out-dir；服务器所有新增产物须在/data/yangxihao/。

原始雷达8列与额外速度按点一一对应，合并后的第9列为绝对径向速度。打包前已逐帧核对所有7746帧合并结果。模型默认再选择[0,1,2,8,5]列，坐标和输入形状见模型讲解。

包内保留数据集原README和许可文本，按原访问和研究使用条件使用。本包包含当前复现用到的TJ4DRadSet；没有另外下载或冒充提供VoD、未发布的LiDAR等数据。

