"""Write TJ4D infos/reduced points to a separate explicit output directory."""
import shutil
from pathlib import Path

from mssf_pp.paths import absolute_path, artifact_path, is_within


def prepare(data_root, output, server=False, frames=None):
    from .converter import create_kitti_info_file, create_reduced_point_cloud
    from .update_infos import update_tj4d_infos
    import numpy as np
    source, output = absolute_path(data_root), artifact_path(output, server)
    if is_within(output, source): raise ValueError('预处理输出必须与输入数据目录分离')
    # Metadata and image/calibration reads stay at source; only ImageSets and
    # selected single-frame assets are copied for small-sample preparation.
    if frames:
        stage = output/'sample_input'
        (stage/'ImageSets').mkdir(parents=True, exist_ok=True)
        for split in ['train','val','trainval']:
            (stage/'ImageSets'/('{}.txt'.format(split))).write_text('\n'.join(frames)+'\n')
        for frame in frames:
            if len(frame) != 6 or not frame.isdigit(): raise ValueError('帧号必须是六位数字')
            for folder, suffix in [('image_2','.png'),('velodyne','.bin'),('label_2','.txt'),('calib','.txt')]:
                src = source/'training'/folder/(frame+suffix)
                dst = stage/'training'/folder/(frame+suffix)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists(): raise ValueError('样本目标已存在: {}'.format(dst))
                shutil.copyfile(src, dst)
        source = stage
    for split in ['train','val']:
        if not (source/'ImageSets'/(split+'.txt')).is_file(): raise ValueError('缺少 ImageSets/'+split+'.txt')
    first = next((source/'training/velodyne').glob('*.bin'))
    if first.stat().st_size % 36: raise ValueError('需要已补绝对径向速度、每点9列的点云，不能直接用原始8列数据')
    output.mkdir(parents=True, exist_ok=True)
    for split in ['train','val','trainval']:
        if (output/('kitti_infos_'+split+'.pkl')).exists(): raise ValueError('输出已存在，请使用新目录')
    reduced = output/'training/velodyne_reduced'
    reduced.mkdir(parents=True, exist_ok=True)
    create_kitti_info_file(str(source), pkl_prefix='kitti', save_path=str(output))
    create_reduced_point_cloud(str(source), pkl_prefix='kitti',
                              train_info_path=str(output/'kitti_infos_train.pkl'),
                              val_info_path=str(output/'kitti_infos_val.pkl'), save_path=str(reduced))
    for split in ['train','val','trainval']:
        update_tj4d_infos(str(output/('kitti_infos_'+split+'.pkl')), str(output))
    return {'data_root': str(source), 'info_root': str(output), 'reduced_points': str(reduced)}
