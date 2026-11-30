# 安装与离线分发

这套环境来自已经使用的复现版本：Python3.9，PyTorch1.10.1+cu113，torchvision0.11.2+cu113，MMCV2.0.1，MMEngine0.8.4，MMDetection3.1.0，spconv-cu113 2.3.6，cumm-cu113 0.4.11。不要直接安装最新版替代。

安装器仅接受 Linux 和 Python3.9，默认只用二进制 wheel，避免默默改为本地编译其他版本。来源：PyPI、[PyTorch 历史 wheel](https://pytorch.org/get-started/previous-versions/)、[OpenMMLab cu113/torch1.10 索引](https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html)、[PyG torch1.10 CUDA11.3 索引](https://data.pyg.org/whl/torch-1.10.0+cu113.html)。`constraints.txt` 固定原环境版本，实际安装集合由 `requirements.txt` 指定；审计记录中 Jupyter 等无关工具不会仅因出现在 constraints 中而被安装。

先在 WSL2 查看 `nvidia-smi`。若没有 GPU，先完成 Windows 驱动和 WSL2 GPU 可见性配置。不能用 `mmcv-lite` 代替 MMCV，否则会缺少体素化、NMS 或可变形注意力的编译算子。当前锁定版本对更新显卡架构可能不适用；先执行 check_env，再以单帧预测验证，升级环境属于后续单独的兼容性工作。

若联网安装失败，检查 `install.log` 中是网络、找不到指定 wheel，还是版本冲突。不要删掉锁定版本让 pip 随意选择。准备离线包时，在相同 Python3.9/Linux x86_64 环境执行：

```bash
python -B environment/install.py --download-only --out-dir "$COURSE_RUNS/download"
```

将生成的 `wheels/` 复制给队友后，在队友独立环境执行：

```bash
python -B environment/install.py --wheelhouse /绝对路径/wheels \
  --out-dir "$COURSE_RUNS/install-offline"
```

下载和安装都会写日志。wheel 包较大，不混入课程代码压缩包。网络渠道是否可访问和实际队友电脑上的干净安装需分别验收，详见 validation.md。

服务器安装时，环境本身也必须在 `/data/yangxihao/`，例如使用 `conda create --prefix /data/yangxihao/MSSF_PP_Course_env python=3.9 pip`，并把 `CONDA_PKGS_DIRS`、`TMPDIR`、`XDG_CACHE_HOME` 显式设到 `/data/yangxihao/` 的现有目录。安装器 `--server` 会拒绝向 `/home/yangxihao/miniconda3/...` 环境写包。

无需 `pip install -e` 原 MSSF 仓库。运行脚本自动加载本工程封装的框架。若报告已经导入其他位置的 mmdet3d，结束当前 Python 进程，清理旧 PYTHONPATH 设置后重新从 scripts 启动。代码可以放任意目录，但数据、权重和输出参数必须用绝对路径。
