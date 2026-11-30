"""Produce a teammate package without snapshots, caches or development files."""
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root/'MSSF-PP-Course.zip'
excluded = {'baseline','__pycache__','.git','runs','data','weights','build','dist'}
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if not path.is_file() or relative.parts[0] in excluded or '__pycache__' in relative.parts: continue
        if path.suffix == '.zip' and relative.as_posix() != 'environment/mssf-runtime.zip': continue
        archive.write(path, 'MSSF-PP-Course/'+relative.as_posix())
print(target)
