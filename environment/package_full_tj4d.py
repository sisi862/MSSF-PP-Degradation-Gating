"""Audit original/processed TJ4D and append actual files to a teammate ZIP64."""
import argparse
import hashlib
import json
import os
import pickle
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode=True


def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',required=True)
    p.add_argument('--processed',required=True)
    p.add_argument('--code-bundle',required=True)
    p.add_argument('--out-dir',required=True)
    a=p.parse_args()
    raw=Path(a.raw).resolve();processed=Path(a.processed).resolve()
    out=Path(a.out_dir).resolve()
    out.relative_to(Path('/data/yangxihao'))
    if out==raw or raw in out.parents or out==processed or processed in out.parents:
        raise ValueError('打包输出不可位于输入数据目录内')
    if out.exists():raise ValueError('使用新的打包目录，拒绝覆盖已有产物')
    out.mkdir(parents=True)
    for key in ['TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','PYTHONPYCACHEPREFIX']:
        target=out/'cache'/key;target.mkdir(parents=True,exist_ok=True);os.environ[key]=str(target)
    sys.pycache_prefix=os.environ['PYTHONPYCACHEPREFIX']
    import numpy as np
    splits={name:(raw/'ImageSets'/(name+'.txt')).read_text().split() for name in ['train','val','trainval']}
    assert len(splits['train'])==5706 and len(splits['val'])==2040
    assert not set(splits['train'])&set(splits['val'])
    used=set(splits['train'])|set(splits['val'])
    assert used==set(splits['trainval']) and len(used)==7746
    raw_ids={p.stem for p in (raw/'training/velodyne').glob('*.bin')}
    assert len(raw_ids)==7757 and used<=raw_ids
    for folder,suffix in [('image_2','.png'),('calib','.txt'),('label_2','.txt')]:
        assert all((raw/'training'/folder/(frame+suffix)).is_file() for frame in raw_ids),folder
    speed_dir=raw/'tj4d_radar_vrc/velodyne_vrc'
    assert all((speed_dir/(frame+'.bin')).is_file() for frame in raw_ids)
    for folder in ['velodyne','velodyne_reduced']:
        assert {p.stem for p in (processed/'training'/folder).glob('*.bin')}==used,folder
    records={}
    for name in ['train','val','trainval']:
        path=processed/('kitti_infos_'+name+'.pkl')
        with path.open('rb') as f:data=pickle.load(f)
        infos=data['data_list'];assert len(infos)==len(splits[name])
        assert {Path(info['lidar_points']['lidar_path']).stem for info in infos}==set(splits[name])
        assert all(info['lidar_points']['num_pts_feats']==9 for info in infos)
        for info in infos:
            frame=Path(info['lidar_points']['lidar_path']).stem
            assert int(info['sample_idx'])==int(frame)
            assert not Path(info['lidar_points']['lidar_path']).is_absolute()
            assert Path(info['images']['CAM2']['img_path']).name==frame+'.png'
        records[name]={'count':len(infos),'sha256':sha_file(path)}
    nonfinite=[]
    print('Auditing raw8 + velocity -> merged9 for all 7746 split frames',flush=True)
    for index,frame in enumerate(sorted(used),1):
        original=np.fromfile(raw/'training/velodyne'/(frame+'.bin'),dtype='<f4').reshape(-1,8)
        velocity=np.fromfile(speed_dir/(frame+'.bin'),dtype='<f4').reshape(-1)
        merged=np.fromfile(processed/'training/velodyne'/(frame+'.bin'),dtype='<f4').reshape(-1,9)
        reduced=np.fromfile(processed/'training/velodyne_reduced'/(frame+'.bin'),dtype='<f4').reshape(-1,9)
        assert len(original)==len(velocity)==len(merged),frame
        assert np.array_equal(merged[:,:8],original,equal_nan=True),frame
        assert np.array_equal(merged[:,8],velocity,equal_nan=True),frame
        assert np.isfinite(velocity).all() and len(reduced)<=len(merged),frame
        if not np.isfinite(merged).all() or not np.isfinite(reduced).all():nonfinite.append(frame)
        if index%1000==0:print('Audit {}/7746'.format(index),flush=True)
    audit={'schema_version':1,'raw_frames':len(raw_ids),'split_counts':{k:len(v) for k,v in splits.items()},
           'raw_frames_outside_split':sorted(raw_ids-used),'infos':records,
           'merged9_matches_raw8_and_velocity_for_all_split_frames':True,
           'frames_with_nonfinite_values':nonfinite,
           'images_and_calibration_shared_from_raw':True,
           'layout':{'data_root':'datasets/TJ4D/raw','info_root':'datasets/TJ4D/processed'},
           'source_roots':{'raw':str(raw),'processed':str(processed)}}
    (out/'dataset-audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    files=[]
    raw_parts=['ImageSets','training','tj4d_radar_vrc','docs','README.md','LICENSE.txt']
    for part in raw_parts:
        path=raw/part
        paths=sorted(path.rglob('*')) if path.is_dir() else [path]
        for file in paths:
            if file.is_file():
                file.resolve().relative_to(raw)
                files.append((file,'datasets/TJ4D/raw/'+file.relative_to(raw).as_posix()))
    for folder in ['velodyne','velodyne_reduced']:
        for file in sorted((processed/'training'/folder).glob('*.bin')):
            files.append((file,'datasets/TJ4D/processed/training/'+folder+'/'+file.name))
    for name in ['train','val','trainval']:
        file=processed/('kitti_infos_'+name+'.pkl')
        files.append((file,'datasets/TJ4D/processed/'+file.name))
    total=sum(file.stat().st_size for file,_ in files)
    print('Packing {} dataset files, {} bytes'.format(len(files),total),flush=True)
    archive_path=out/'MSSF-PP-Team-Full-TJ4D.zip'
    partial=out/'MSSF-PP-Team-Full-TJ4D.partial.zip'
    prefix='MSSF-PP-Team/'
    manifest={**audit,'files':{}}
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        with zipfile.ZipFile(a.code_bundle) as inp:
            for info in inp.infolist():
                with inp.open(info) as src,z.open(info.filename,'w',force_zip64=info.file_size>=2**31) as dst:
                    for block in iter(lambda:src.read(4*1024*1024),b''):dst.write(block)
        for index,(file,name) in enumerate(files,1):
            before=file.stat()
            entry=zipfile.ZipInfo(prefix+name)
            entry.compress_type=zipfile.ZIP_STORED if file.suffix.lower() in ['.png','.jpg','.jpeg','.gif','.mp4'] else zipfile.ZIP_DEFLATED
            entry._compresslevel=1
            h=hashlib.sha256();size=0
            with file.open('rb') as src,z.open(entry,'w',force_zip64=before.st_size>=2**31) as dst:
                for block in iter(lambda:src.read(4*1024*1024),b''):
                    h.update(block);size+=len(block);dst.write(block)
            after=file.stat()
            if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns or size!=before.st_size:
                raise RuntimeError('打包期间文件发生变化: '+str(file))
            manifest['files'][name]={'size':size,'sha256':h.hexdigest()}
            if index%2000==0:print('Pack {}/{}'.format(index,len(files)),flush=True)
        z.writestr(prefix+'datasets/TJ4D/manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        z.writestr(prefix+'datasets/TJ4D/audit.json',json.dumps(audit,ensure_ascii=False,indent=2))
        z.writestr(prefix+'datasets/TJ4D/README.md',DATA_README)
    partial.rename(archive_path)
    print('Computing archive SHA256',flush=True)
    summary={'archive':archive_path.name,'size':archive_path.stat().st_size,'sha256':sha_file(archive_path),
             'dataset_files':len(files),'dataset_uncompressed_bytes':total,
             'raw_frames':len(raw_ids),'split_counts':audit['split_counts']}
    (out/'archive-manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


DATA_README='''# TJ4DRadSet 原始数据与MSSF预处理结果

raw保留7757帧图像、原始8列雷达、标定、标注、划分、逐点绝对径向速度及原始README/LICENSE/docs。
processed保留实际MSSF划分7746帧的9列雷达、视野裁剪雷达和三个kitti_infos索引。
其中训练5706帧、验证2040帧。原始数据中有11帧未进入现有train/val划分，清单见audit.json。

图像和标定只存raw一份，processed通过运行配置共享它们；包内不使用服务器软链接。
从包根目录运行team.py，会自动设置data-root=raw、info-root=processed。

```bash
python -B team.py verify-data
python -B team.py evaluate --samples 3
python -B team.py evaluate
python -B team.py train --max-iters 2 --batch-size 1
python -B team.py train
```

最后一条会启动正式完整训练。先完成环境检查和短训练验收，输出使用独立目录。
模型实际使用处理后9列中的[0,1,2,8,5]列。原始雷达字段和数据许可见raw/README.md。
保留原数据集的访问及使用条件，仅按原授权在组内研究使用，本压缩包不扩大数据集许可。
不包含其他框架生成的GT数据库、调试infos或训练日志；包含当前MSSF使用的完整原始输入及预处理结果。
'''


if __name__=='__main__':main()
