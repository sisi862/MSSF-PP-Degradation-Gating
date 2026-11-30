"""Single-frame interface shared by the CLI and a future interactive demo."""
import copy
import json
from pathlib import Path

from .paths import absolute_path
from .runtime import CLASSES, build_model


def read_calibration(path):
    import numpy as np
    values = {}
    for line in absolute_path(path).read_text().splitlines():
        if ':' not in line: continue
        key, value = line.split(':', 1)
        try: values[key.strip()] = np.asarray([float(v) for v in value.split()], dtype=np.float32)
        except ValueError: continue
    rect = np.eye(4, dtype=np.float32)
    transform = np.eye(4, dtype=np.float32)
    projection = np.eye(4, dtype=np.float32)
    rect[:3,:3] = values['R0_rect'].reshape(3,3)
    transform[:3,:4] = values['Tr_velo_to_cam'].reshape(3,4)
    projection[:3,:4] = values['P2'].reshape(3,4)
    lidar2cam = rect @ transform
    return {'lidar2cam': lidar2cam, 'cam2img': projection,
            'lidar2img': projection @ lidar2cam}


def prepare_frame(cfg, image, points, calibration):
    import numpy as np
    from mmengine.dataset import Compose
    from mmdet3d.structures import get_box_type
    image, points = absolute_path(image), absolute_path(points)
    if not image.is_file() or not points.is_file(): raise ValueError('图像或点云文件不存在')
    if points.stat().st_size % (9*4): raise ValueError('模型需要每点 9 列的 float32 点云')
    array = np.fromfile(points, dtype=np.float32).reshape(-1,9)
    if not len(array) or not np.isfinite(array).all(): raise ValueError('点云为空或包含非有限数值')
    matrices = read_calibration(calibration)
    box_type, box_mode = get_box_type('LiDAR')
    info = {'lidar_points': {'lidar_path': str(points), 'num_pts_feats': 9},
            'lidar_path': str(points), 'img_path': str(image), 'num_pts_feats': 9,
            'box_type_3d': box_type, 'box_mode_3d': box_mode, 'sample_idx': 0,
            **matrices}
    pipeline = copy.deepcopy(cfg.test_dataloader.dataset.pipeline)
    return Compose(pipeline)(info)


def prediction_json(sample, frame_id, score_thr=0.3):
    pred = sample.pred_instances_3d
    boxes = pred.bboxes_3d
    # Keep native box origin and yaw conventions explicit for future renderers.
    return {'schema_version': 1, 'frame_id': str(frame_id),
            'coordinate_system': {'type': 'LiDAR', 'axes': 'x forward, y left, z up',
                                  'units': 'meters; yaw radians', 'origin': 'bottom_center',
                                  'box_fields': ['x','y','z','dx','dy','dz','yaw'],
                                  'yaw': 'zero along +x; positive toward +y'},
            'classes': CLASSES, 'display_score_threshold': score_thr,
            'boxes': boxes.tensor.detach().cpu().tolist(),
            'scores': pred.scores_3d.detach().cpu().tolist(),
            'labels': pred.labels_3d.detach().cpu().tolist(),
            'display_indices': (pred.scores_3d >= score_thr).nonzero().flatten().cpu().tolist()}


def predict(cfg, checkpoint, image, points, calibration, output, score_thr=0.3):
    import torch
    from mmengine.dataset import pseudo_collate
    model = build_model(cfg, checkpoint)
    batch = pseudo_collate([prepare_frame(cfg, image, points, calibration)])
    with torch.no_grad(): sample = model.test_step(batch)[0]
    result = prediction_json(sample, Path(image).stem, score_thr)
    result['inputs'] = {k: str(absolute_path(v)) for k,v in
                        [('image',image),('points',points),('calibration',calibration)]}
    path = Path(output)/'prediction.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result
