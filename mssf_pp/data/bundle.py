"""Dataset-bundle verification without importing Torch or the model runtime."""
import hashlib
import json
from pathlib import Path


def verify_dataset(project_root):
    root=Path(project_root).resolve()
    manifest_path=root/'datasets/TJ4D/manifest.json'
    if not manifest_path.is_file():
        raise ValueError('当前包不含完整TJ4D数据，请使用MSSF-PP-Team-Full-TJ4D.zip')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema_version')!=1: raise ValueError('不支持的数据清单版本')
    total=len(manifest['files'])
    for index,(name,record) in enumerate(manifest['files'].items(),1):
        path=(root/name).resolve()
        try:path.relative_to(root)
        except ValueError:raise ValueError('数据清单路径越界: '+name)
        if not path.is_file():raise ValueError('缺少数据文件: '+name)
        if path.stat().st_size!=record['size']:raise ValueError('数据大小不符: '+name)
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
        if h.hexdigest()!=record['sha256']:raise ValueError('数据哈希不符: '+name)
        if index%2000==0 or index==total:print('完整数据校验 {}/{}'.format(index,total),flush=True)
    return {'files':total,'train':manifest['split_counts']['train'],
            'val':manifest['split_counts']['val'],'raw_frames':manifest['raw_frames']}
