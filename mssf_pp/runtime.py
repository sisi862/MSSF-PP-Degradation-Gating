"""Load the sealed MSSF dependency and configure portable experiment paths."""
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
import zipfile
from pathlib import Path

from .paths import absolute_path, configure_caches, is_within

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']


def initialize(output, server=False):
    output = configure_caches(output, server)
    lock = json.loads((ROOT/'environment/runtime-lock.json').read_text())
    archive = ROOT/'environment/mssf-runtime.zip'
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != lock['archive_sha256']:
        raise RuntimeError('固定框架依赖哈希不符，请重新取得工程')
    runtime = output/'cache/framework'/digest
    marker = runtime/'.complete'
    if not marker.exists():
        runtime.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not is_within(runtime/name, runtime):
                    raise RuntimeError('依赖归档包含越界路径')
            z.extractall(runtime)
        marker.write_text(digest)
    sys.path.insert(0, str(runtime))
    # No process or child may silently fall back to the original source tree.
    os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(runtime)])
    # PCCM 0.4 uses Path.home() instead of XDG_CACHE_HOME for inline builds.
    # Redirect its in-memory setting before importing spconv/CUMM clients.
    import pccm.constants
    pccm.constants.PCCM_INLINE_LIBRARY_PATH = output/'cache/pccm/inline'
    import pccm.builder.inliner
    pccm.builder.inliner.PCCM_INLINE_LIBRARY_PATH = output/'cache/pccm/inline'
    import mmdet3d
    if not is_within(mmdet3d.__file__, runtime):
        raise RuntimeError('已经导入其他位置的 mmdet3d，请启动新进程')
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    for name in ['mssf_pp.models', 'mssf_pp.data.dataset', 'mssf_pp.data.metric', 'mssf_pp.data.corruption']:
        importlib.import_module(name)
    return output, runtime


def load_config(data_root, info_root, output, training=False, pretrained=None, workers=None):
    from mmengine.config import Config
    cfg = Config.fromfile(str(ROOT/'configs/tj4d_mssf_pp.py'))
    data_root = absolute_path(data_root)
    info_root = absolute_path(info_root) if info_root else data_root
    output = absolute_path(output)
    cfg.work_dir = str(output)
    cfg.launcher = 'none'
    # Forking after strict checkpoint loading/CUDA initialization can inherit
    # locked native thread pools. Spawn creates a fresh data worker process.
    cfg.env_cfg.mp_cfg.mp_start_method = 'spawn'
    for name in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        cfg[name].timeout = 120 if (workers if workers is not None else cfg[name].num_workers) > 0 else 0
    cfg.resume = False
    cfg.load_from = None
    for part in ['img_backbone', 'img_neck']:
        if training:
            if not pretrained:
                raise ValueError('从头训练需 --pretrained 指定原图像分支预训练权重')
            cfg.model[part].init_cfg.checkpoint = str(absolute_path(pretrained))
        else:
            cfg.model[part].init_cfg = None
    def dataset_paths(node):
        if isinstance(node, dict):
            if node.get('type') == 'CourseTJ4DDataset':
                node['data_root'] = str(data_root)
                node['ann_file'] = str(info_root / Path(node['ann_file']).name)
                node['data_prefix'] = {
                    'img': str(data_root/'training/image_2'),
                    'pts': str(info_root/'training/velodyne_reduced')}
            for value in node.values(): dataset_paths(value)
        elif isinstance(node, list):
            for value in node: dataset_paths(value)
    for name in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        dataset_paths(cfg[name].dataset)
        if workers is not None:
            cfg[name].num_workers = workers
            cfg[name].persistent_workers = workers > 0
    for name in ['val_evaluator', 'test_evaluator']:
        evaluators = cfg[name] if isinstance(cfg[name], list) else [cfg[name]]
        for i, evaluator in enumerate(evaluators):
            evaluator.ann_file = str(info_root/Path(evaluator.ann_file).name)
            evaluator.pklfile_prefix = str(output/name/str(i)/'results')
            evaluator.submission_prefix = None
            evaluator.pr_curve_prefix = None
    cfg.default_hooks.visualization.draw = False
    cfg.default_hooks.visualization.output_detsample_dir = None
    # MMEngine appends the run basename when out_dir differs from work_dir.
    cfg.default_hooks.checkpoint.out_dir = str(output)
    cfg.visualizer.save_dir = str(output/'visualization')
    cfg.visualizer.vis_backends = [dict(type='LocalVisBackend')]
    return cfg


def strict_load(model, checkpoint):
    import torch
    checkpoint = absolute_path(checkpoint)
    data = torch.load(str(checkpoint), map_location='cpu')
    state = data.get('state_dict', data)
    if state and all(name.startswith('module.') for name in state):
        state = {name[7:]: value for name, value in state.items()}
    model.load_state_dict(state, strict=True)


def build_model(cfg, checkpoint, device='cuda:0'):
    from mmdet3d.registry import MODELS
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('需要 NVIDIA CUDA GPU；先运行 scripts/check_env.py')
    model = MODELS.build(cfg.model)
    strict_load(model, checkpoint)
    model.to(device).eval()
    return model


def check_environment(output, server=False):
    output, runtime = initialize(output, server)
    import torch
    import mmdet3d
    from mmdet3d.registry import MODELS
    from mmcv import ops
    import spconv.pytorch
    lock = json.loads((ROOT/'environment/runtime-lock.json').read_text())
    versions, problems = {}, []
    for name, expected in lock['versions'].items():
        try: actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: actual = None
        versions[name] = {'expected': expected, 'actual': actual}
        if actual != expected: problems.append('{} 版本不符'.format(name))
    if sys.version_info[:2] != (3, 9): problems.append('需要 Python 3.9')
    if not torch.cuda.is_available(): problems.append('CUDA 不可用')
    result = {'ok': not problems, 'python': sys.version, 'versions': versions,
              'cuda_available': torch.cuda.is_available(), 'runtime_path': str(runtime),
              'mmdet3d_path': mmdet3d.__file__, 'problems': problems,
              'registered_detector': str(MODELS.get('CourseVoxelNetFuse'))}
    if torch.cuda.is_available():
        result['gpu'] = torch.cuda.get_device_name(0)
        result['compute_capability'] = torch.cuda.get_device_capability(0)
        result['torch_arch_list'] = torch.cuda.get_arch_list()
        # Exercise the actual voxelization extension, not just its Python import.
        from mmcv.ops import Voxelization
        voxel = Voxelization([.16,.16,6], [0,-39.68,-4,69.12,39.68,2], 32, 100)
        pts = torch.tensor([[1.,0.,0.,0.,1.]], device='cuda')
        voxel(pts)
        result['voxelization_cuda'] = 'passed'
    (output/'environment.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result
