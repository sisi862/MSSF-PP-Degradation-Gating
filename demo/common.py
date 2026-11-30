"""Paths and immutable cache keys. This module deliberately needs only stdlib."""
import hashlib,json,os,re
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=Path('/data/yangxihao/MSSF_TJ4D')
STATE=ROOT/'runs/demo'
ML_PYTHON='/home/yangxihao/miniconda3/envs/MSSF/bin/python'
CONDITIONS=['clean','dark_06','dark_03','blur_5','blur_13','occlusion_10','occlusion_25']
CLASSES=['Pedestrian','Cyclist','Car','Truck']
def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
@lru_cache(16)
def cached_hash(path,size,mtime):return digest(path)
def weight_hash(path):
    p=Path(path);s=p.stat();return cached_hash(str(p),s.st_size,s.st_mtime_ns)
def code_hash():
    names=['mssf_pp/corruptions.py','mssf_pp/data/corruption.py','mssf_pp/inference.py',
           'mssf_pp/variants.py','configs/tj4d_mssf_pp.py','demo/worker.py']
    names+=sorted(str(p.relative_to(ROOT)) for p in (ROOT/'mssf_pp/models').glob('*.py'))
    h=hashlib.sha256()
    for name in names:h.update(name.encode());h.update((ROOT/name).read_bytes())
    return h.hexdigest()
def models():
    candidates=[('historical','已有 MSSF-PP（历史参考）','baseline',ROOT/'assets/weights/epoch_40.pth',None)]
    for variant,title in [('baseline','原版'),('gate','仅门控'),('augment','仅退化训练'),('combined','完整改进')]:
        for seed in ([7,19] if variant in ['baseline','combined'] else [7]):
            key=variant+'-seed'+str(seed)
            candidates.append((key,title+' · 种子 '+str(seed),variant,ROOT/'runs/experiments'/key/'epoch_40.pth',seed))
    return {key:dict(id=key,title=title,variant=variant,checkpoint=str(p),seed=seed,
                    available=p.is_file(),weight_sha256=weight_hash(p) if p.is_file() else None)
            for key,title,variant,p,seed in candidates}
@lru_cache(1)
def catalog():
    p=STATE/'catalog.json'
    if not p.exists():raise RuntimeError('请先运行 python team.py prepare-demo')
    return json.loads(p.read_text(encoding='utf-8'))
def sample(frame):
    if not re.fullmatch(r'[0-9]{6}',frame) or frame not in catalog()['frames']:
        raise ValueError('仅支持已登记的 TJ4D 验证帧')
    return catalog()['frames'][frame]
def request_key(frame,model,condition='clean',seed=7):
    sample(frame)
    if condition not in CONDITIONS:raise ValueError('未知退化条件')
    if not 0<=seed<2**32:raise ValueError('种子应在 0 到 2^32-1 之间')
    m=models().get(model)
    if not m or not m['available']:raise ValueError('该模型尚无第 40 轮权重，请等待正式训练完成')
    request=dict(frame_id=frame,model_id=model,weight_sha256=m['weight_sha256'],
                 condition=condition,seed=seed,code_sha256=code_hash())
    return hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest(),request
def child_env():
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',CUDA_VISIBLE_DEVICES='4')
    for key,part in [('TMPDIR','tmp'),('TEMP','tmp'),('TMP','tmp'),('XDG_CACHE_HOME','xdg'),
                     ('PIP_CACHE_DIR','pip'),('CUDA_CACHE_PATH','cuda')]:
        p=ROOT/'cache/demo'/part;p.mkdir(parents=True,exist_ok=True);env[key]=str(p)
    return env
