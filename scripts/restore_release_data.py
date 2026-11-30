"""Verify release parts and restore datasets as ordinary files, no symlinks."""
import argparse,json,hashlib,tarfile,io,shutil
from pathlib import Path
class Joined(io.RawIOBase):
 def __init__(self,paths):self.paths=iter(paths);self.f=None
 def readable(self):return True
 def read(self,size=-1):
  if size<0:raise ValueError('Streaming read requires a size')
  blocks=[];remaining=size
  while remaining:
   if self.f is None:
    try:self.f=next(self.paths).open('rb')
    except StopIteration:break
   b=self.f.read(remaining)
   if b:blocks.append(b);remaining-=len(b)
   else:self.f.close();self.f=None
  return b''.join(blocks)
 def close(self):
  if self.f:self.f.close()
  super().close()
p=argparse.ArgumentParser();p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
manifest=json.loads((a.assets/'assets-manifest.json').read_text())
paths=[]
for item in manifest['dataset_parts']:
 f=a.assets/item['name'];h=hashlib.sha256()
 with f.open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
 if f.stat().st_size!=item['size'] or h.hexdigest()!=item['sha256']:raise RuntimeError('Corrupt part: '+f.name)
 paths.append(f)
out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
if (out/'TJ4D-data').exists():raise RuntimeError('Target already exists; use a new output directory')
with Joined(paths) as stream,tarfile.open(fileobj=stream,mode='r|gz') as archive:
 for member in archive:
  target=(out/member.name).resolve();target.relative_to(out)
  if not(member.isfile() or member.isdir()):raise RuntimeError('Unsupported archive entry')
  archive.extract(member,path=out)
root=out/'TJ4D-data'
for dest,src in manifest['restore_map'].items():
 target=(root/dest).resolve();source=(root/src).resolve();target.relative_to(root);source.relative_to(root)
 if source.is_dir():shutil.copytree(source,target)
 else:target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
print('Ready:',root/'raw',root/'processed')
