"""Build one self-contained code/weights/sample bundle (not an offline OS)."""
import argparse
import hashlib
import json
import posixpath
import re
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description='打包代码、两种权重及单帧配对数据')
    p.add_argument('--assets-dir',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--with-tj4d',action='store_true',help='为后续追加完整TJ4D生成配套首页')
    a=p.parse_args()
    assets=Path(a.assets_dir).expanduser().resolve()
    target=Path(a.output).expanduser().resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    source_record=json.loads((ROOT/'environment/extraction.json').read_text())
    sample_manifest=json.loads((assets/'manifest.json').read_text())
    model=assets/'weights/epoch_40.pth'
    pretrain=assets/'weights/image_pretrained.pth'
    sample=assets/'TJ4D-one-frame.zip'
    if digest(model)!=source_record['checkpoint_sha256']: raise ValueError('原MSSF模型权重哈希不符')
    if digest(sample)!=sample_manifest['sample_sha256']: raise ValueError('配对样本包哈希不符')
    for path in [model,pretrain,sample]:
        if not path.is_file(): raise ValueError('缺少文件: '+str(path))
    records={}
    prefix='MSSF-PP-Team/'
    excluded={'baseline','runs','data','weights','build','dist','.git','assets'}
    start=(ROOT/'docs/team-first-run.md').read_text(encoding='utf-8')
    if a.with_tj4d:
        start=(ROOT/'docs/team-full-data.md').read_text(encoding='utf-8')+'\n\n'+start
    # This document is also the root README, so use root-relative doc links.
    start=re.sub(r'\]\(([^)]+)\)',lambda m:m.group(0) if '://' in m.group(1) or m.group(1).startswith('#')
                 else '](docs/'+m.group(1)+')',start)
    original=(ROOT/'README.md').read_text(encoding='utf-8')
    original=re.sub(r'\]\(([^)]+)\)',lambda m: m.group(0) if '://' in m.group(1) or m.group(1).startswith('#')
                    else ']('+posixpath.relpath(m.group(1),'docs')+')',original)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as out:
        for path in sorted(ROOT.rglob('*')):
            relative=path.relative_to(ROOT)
            if not path.is_file() or relative.parts[0] in excluded or '__pycache__' in relative.parts: continue
            if relative.as_posix() in ['README.md','docs/sample-assets.md']: continue
            if path.suffix=='.zip' and relative.as_posix()!='environment/mssf-runtime.zip': continue
            out.write(path,prefix+relative.as_posix())
        out.writestr(prefix+'README.md',start)
        out.writestr(prefix+'先看这里.md',start)
        out.writestr(prefix+'docs/original-project-readme.md',original)
        out.writestr(prefix+'docs/sample-assets.md',
                     '# 内置练习资产\n\n完整包的权重位于assets/weights，数据位于assets/sample。'
                     '从根目录运行 `python -B team.py verify` 和 `python -B team.py predict`，入口自动寻找文件。'
                     '图像、原始雷达、标定和标注在assets/sample/sample_input/training，裁剪雷达在'
                     'assets/sample/training/velodyne_reduced。仅有000000一帧，供链路检查使用。\n')
        for path,name in [(model,'assets/weights/epoch_40.pth'),(pretrain,'assets/weights/image_pretrained.pth')]:
            out.write(path,prefix+name)
            records[name]={'sha256':digest(path),'size':path.stat().st_size}
        with zipfile.ZipFile(sample) as inp:
            for name in inp.namelist():
                path=PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts or '\\' in name: raise ValueError('样本路径越界')
                content=inp.read(name)
                arc='assets/sample/'+name
                out.writestr(prefix+arc,content)
                records[arc]={'sha256':hashlib.sha256(content).hexdigest(),'size':len(content)}
        out.writestr(prefix+'assets/manifest.json',json.dumps({
            'schema_version':1,'source_commit':source_record['source_commit'],
            'image_pretrained_source_filename':'htc_r50_fpn_coco-20e_20e_nuim_20201008_211415-d6c60a2c.pth',
            'sample_frame':'000000','sample_use':'pipeline_smoke_only',
            'files':records},ensure_ascii=False,indent=2))
    # Preserve a small external summary without requiring a large memory buffer.
    summary={'archive':target.name,'size':target.stat().st_size,'sha256':digest(target),
             'asset_files':len(records),'includes_python_environment':False,
             'includes_full_dataset':False}
    target.with_suffix('.manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
