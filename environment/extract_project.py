"""Reproduce the extraction from a verified snapshot; run only during migration."""
import ast
import hashlib
import json
import pprint
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'baseline'
SOURCE = BASE / 'source'
MAPPING = {
    'models/detectors/voxelnet_fuse.py': 'models/detector.py',
    'models/backbones/second_fuse.py': 'models/backbone.py',
    'models/middle_encoders/pillar_scatter_fuse.py': 'models/scatter.py',
    'models/layers/fusion_layers/voxel_fusion.py': 'models/projection.py',
    'models/layers/fusion_layers/voxel_fusion_block.py': 'models/fusion.py',
    'models/layers/fusion_layers/simple_fusion_block.py': 'models/simple_fusion.py',
    'models/layers/fusion_layers/radar_img_cross_att.py': 'models/attention.py',
    'models/roi_heads/mask_heads/foreground_segmentation_head.py': 'models/semantic_head.py',
    'models/utils/voxel_aggregation_utils.py': 'models/voxel_aggregation_utils.py',
    'datasets/tj4d_dataset.py': 'data/dataset.py',
    'evaluation/metrics/tj4d_metric.py': 'data/metric.py',
}
NAMES = ['VoxelNetFuse', 'SECONDFuse', 'PointPillarsScatterFuse', 'VoxelFusion',
         'VoxelFusionBlock', 'SimpleVoxelFusionBlock', 'RadarImageCrossAttention',
         'MSDeformableAttention', 'ForegroundSegmentationHead', 'TJ4DDataset', 'TJ4DMetric']
REWRITES = {
    'from .single_stage import': 'from mmdet3d.models.detectors.single_stage import',
    'from ..backbones.second_fuse import': 'from .backbone import',
    'from mmdet3d.models.utils import voxel_aggregation_utils': 'from . import voxel_aggregation_utils',
    'from mmdet3d.models.layers.fusion_layers.voxel_fusion import proj_to_img': 'from .projection import proj_to_img',
    'from . import apply_3d_transformation': 'from mmdet3d.models.layers.fusion_layers.coord_transform import apply_3d_transformation',
    'from .voxel_fusion import': 'from .projection import',
    'from .det3d_dataset import': 'from mmdet3d.datasets.det3d_dataset import',
}


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')


def selected_functions(path, names, header):
    text = path.read_text(encoding='utf-8')
    lines = text.splitlines(keepends=True)
    nodes = [n for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if set(n.name for n in nodes) != set(names):
        raise RuntimeError('Missing function during extraction')
    return header + '\n\n'.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in nodes)


def main():
    manifest = json.loads((BASE / 'manifest.json').read_text(encoding='utf-8'))
    records = []
    for original, target in MAPPING.items():
        path = SOURCE / 'mmdet3d' / original
        text = path.read_text(encoding='utf-8')
        for before, after in REWRITES.items():
            text = text.replace(before, after)
        # Keep Python class names and all parameter attributes unchanged.
        for name in NAMES:
            text = re.sub(r'@(MODELS|DATASETS|METRICS)\.register_module\(\)(\s*\nclass ' + name + r'\b)',
                          r"@\1.register_module(name='Course" + name + r"')\2", text)
            for quote in ("'", '"'):
                text = text.replace(quote + name + quote, quote + 'Course' + name + quote)
        # Registry alias substitution above must not prefix an alias twice.
        text = text.replace('CourseCourse', 'Course')
        write(ROOT / 'mssf_pp' / target, '# Extracted from the recorded MSSF baseline; see environment/extraction.json.\n' + text)
        records.append({'source': 'mmdet3d/' + original, 'target': 'mssf_pp/' + target,
                        'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    write(ROOT / 'mssf_pp/models/__init__.py', '\n'.join('from . import ' + name for name in
          ['projection', 'attention', 'fusion', 'simple_fusion', 'semantic_head', 'backbone', 'scatter', 'detector']) + '\n')
    write(ROOT / 'mssf_pp/data/__init__.py', '"""TJ4D adapters. Registry imports are performed explicitly by the runtime."""\n')
    converter = SOURCE / 'tools/dataset_converters'
    # Only the TJ4D path; no imports of unrelated dataset converters.
    names = ['_read_imageset_file', '_NumPointsInGTCalculater', '_calculate_num_points_in_gt',
             'create_kitti_info_file', '_create_reduced_point_cloud', 'create_reduced_point_cloud']
    header = ('# Copyright (c) OpenMMLab. All rights reserved.\n'
              'from pathlib import Path\nimport numpy as np\nimport mmengine\n'
              'from mmdet3d.structures.ops import box_np_ops\n'
              'from .tj4d_data_utils import get_kitti_image_info\n\n')
    write(ROOT / 'mssf_pp/data/converter.py', selected_functions(converter/'tj4d_converter.py', names, header))
    helper_path = converter/'tj4d_data_utils.py'
    helper_text = helper_path.read_text(encoding='utf-8')
    helper_nodes = {n.name:n for n in ast.parse(helper_text).body
                    if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    needed, pending = set(), ['get_kitti_image_info']
    while pending:
        name = pending.pop()
        if name in needed: continue
        needed.add(name)
        pending.extend(n.id for n in ast.walk(helper_nodes[name])
                       if isinstance(n,ast.Name) and n.id in helper_nodes and n.id not in needed)
    first_definition = min(n.lineno for n in helper_nodes.values())
    helper_header = '\n'.join(helper_text.splitlines()[:first_definition-1])+'\n'
    write(ROOT/'mssf_pp/data/tj4d_data_utils.py', selected_functions(helper_path,needed,helper_header))
    names = ['get_empty_instance', 'get_empty_multicamera_instances', 'get_empty_lidar_points',
             'get_empty_radar_points', 'get_empty_img_info', 'get_single_image_sweep',
             'get_single_lidar_sweep', 'get_empty_standard_data_info',
             'clear_instance_unused_keys', 'clear_data_info_unused_keys', 'update_tj4d_infos',
             'generate_kitti_camera_instances']
    header = ('# Copyright (c) OpenMMLab. All rights reserved.\n'
              'import copy\nimport time\nfrom pathlib import Path\nfrom os import path as osp\n'
              'import numpy as np\nimport mmengine\nfrom mmdet3d.structures import points_cam2img\n'
              'from mmdet3d.datasets.convert_utils import get_kitti_style_2d_boxes\n\n')
    write(ROOT/'mssf_pp/data/update_infos.py', selected_functions(converter/'update_infos_to_v2.py', names, header))
    # Expanded real configuration, with machine-specific paths removed.
    config = {}
    text = (BASE/'config/resolved.py').read_text(encoding='utf-8')
    exec(compile(text, 'resolved.py', 'exec'), {}, config)
    config.pop('__builtins__', None)
    def portable(obj):
        if isinstance(obj, dict):
            return {k: ('' if k in ['data_root', 'work_dir'] else portable(v)) for k, v in obj.items()}
        if isinstance(obj, list): return [portable(v) for v in obj]
        if isinstance(obj, tuple): return tuple(portable(v) for v in obj)
        if isinstance(obj, str):
            if obj in NAMES: return 'Course' + obj
            if obj.startswith('/data/yangxihao/MSSF_TJ4D/'): return Path(obj).name
            if obj.startswith('/data/yangxihao/MSSF_repro/weights/'): return None
        return obj
    config = portable(config)
    config['custom_imports'] = dict(imports=['mssf_pp.models', 'mssf_pp.data.dataset', 'mssf_pp.data.metric'], allow_failed_imports=False)
    write(ROOT/'configs/tj4d_mssf_pp.py', '# Derived from the actual train_b8.py; paths are supplied by the CLI.\n' +
          '\n\n'.join(k + ' = ' + pprint.pformat(v, width=100, sort_dicts=False) for k, v in config.items()) + '\n')
    for name in ['LICENSE', 'NOTICE']:
        if (SOURCE/name).is_file(): shutil.copyfile(SOURCE/name, ROOT/name)
    (ROOT/'environment').mkdir(exist_ok=True)
    shutil.copyfile(BASE/'provenance/working-tree.patch', ROOT/'environment/baseline.patch')
    shutil.copyfile(BASE/'provenance/pip-freeze.txt', ROOT/'environment/server-pip-freeze.txt')
    write(ROOT/'environment/extraction.json', json.dumps({'source_commit': manifest['source_commit'],
          'checkpoint_sha256': manifest['checkpoint_sha256'], 'config_sha256': manifest['config_sha256'],
          'registry_prefix': 'Course', 'files': records}, ensure_ascii=False, indent=2))
    # Store the modified framework as a sealed dependency, not an editable
    # course-level source tree. No reference to /home/yangxihao/MSSF is needed.
    archive = ROOT/'environment/mssf-runtime.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted((SOURCE/'mmdet3d').rglob('*')):
            if p.is_file() and '.mim' not in p.parts:
                z.write(p, p.relative_to(SOURCE).as_posix())
    write(ROOT/'environment/runtime-lock.json', json.dumps({
        'source_commit': manifest['source_commit'], 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'versions': {'torch': '1.10.1+cu113', 'torchvision': '0.11.2+cu113', 'mmcv': '2.0.1',
                     'mmengine': '0.8.4', 'mmdet': '3.1.0', 'spconv-cu113': '2.3.6',
                     'cumm-cu113': '0.4.11', 'numpy': '1.24.3', 'numba': '0.57.1'},
        'python': '3.9', 'runtime_zip': 'mssf-runtime.zip'}, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='从实际基线审计快照重新提取课程源码')
    parser.add_argument('--baseline-root', required=True, help='包含source/config/provenance的审计快照目录')
    args = parser.parse_args()
    BASE = Path(args.baseline_root).expanduser().resolve()
    SOURCE = BASE/'source'
    main()
