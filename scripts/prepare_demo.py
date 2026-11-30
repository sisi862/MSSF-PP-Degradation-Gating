"""Build metadata only; full data remains a read-only external input."""
import json,sys,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from demo.common import DATA,STATE,write_json,CLASSES
from mssf_pp.runtime import initialize,load_config
initialize(STATE/'prepare',server=True)
from mmdet3d.registry import DATASETS
cfg=load_config(DATA,DATA,STATE/'prepare',workers=0)
dcfg=copy.deepcopy(cfg.test_dataloader.dataset);dcfg.pipeline=[]
dataset=DATASETS.build(dcfg)
frames={}
for i in range(len(dataset)):
    info=dataset.get_data_info(i)
    ann=dataset.get_ann_info(i)
    frame=Path(info['img_path']).stem
    points=Path(info['lidar_points']['lidar_path'])
    image=Path(info['img_path'])
    calib=DATA/'training/calib'/(frame+'.txt')
    for p in [image,points,calib]:
        if not p.is_file():raise FileNotFoundError(str(p))
    gt=ann['gt_bboxes_3d']
    labels=ann['gt_labels_3d']
    keep=(labels>=0)&(labels<len(CLASSES))
    gt=gt[keep];labels=labels[keep]
    cam=info['images']['CAM2']
    frames[frame]=dict(frame_id=frame,index=i,image_path=str(image),points_path=str(points),
        calibration_path=str(calib),image_size=[int(cam['width']),int(cam['height'])],
        lidar2img=info['lidar2img'].tolist(),lidar2cam=info['lidar2cam'].tolist(),
        gt=dict(boxes=gt.tensor.tolist(),labels=labels.tolist(),scores=[1.0]*len(labels),
                corners=gt.corners.tolist()),
        point_count=points.stat().st_size//36)
assert len(frames)==2040
write_json(STATE/'catalog.json',dict(schema_version=1,split='TJ4D validation',count=len(frames),
    classes=CLASSES,coordinate_system='LiDAR: x forward, y left, z up; bottom center; yaw radians',
    frames=frames))
print('Catalog ready:',len(frames),'validation frames; dataset was not copied.')
