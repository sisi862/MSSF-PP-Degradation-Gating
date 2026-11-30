"""Loopback-only API; no training dependencies imported into the web environment."""
import atexit,asyncio,fcntl,json,queue,re,select,struct,subprocess,threading,time,uuid
from pathlib import Path
from typing import Literal
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel,Field
from demo.common import ROOT,STATE,ML_PYTHON,CONDITIONS,CLASSES,catalog,sample,models,request_key,child_env
STATE.mkdir(parents=True,exist_ok=True)
app=FastAPI(title='MSSF-PP 课程展示',docs_url='/api/docs')
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','[::1]','testserver'])
jobs={};jobs_lock=threading.Lock();tasks=queue.Queue(maxsize=32)
worker=None;gpu_lock=None;worker_log=None
class InferRequest(BaseModel):
    frame_id:str=Field(pattern=r'^[0-9]{6}$')
    model_id:str
    condition:Literal['clean','dark_06','dark_03','blur_5','blur_13','occlusion_10','occlusion_25']='clean'
    seed:int=Field(default=7,ge=0,lt=2**32)
def stop_worker():
    global worker,gpu_lock,worker_log
    if worker is not None:
        worker.terminate()
        try:worker.wait(timeout=10)
        except subprocess.TimeoutExpired:worker.kill();worker.wait()
        worker=None
    if gpu_lock is not None:gpu_lock.close();gpu_lock=None
    if worker_log is not None:worker_log.close();worker_log=None
atexit.register(stop_worker)
def start_worker():
    global worker,gpu_lock,worker_log
    if worker is not None and worker.poll() is None:return
    stop_worker()
    gpu_lock=(ROOT/'runs/gpu-4.lock').open('a')
    try:fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        stop_worker();raise RuntimeError('4 号 GPU 正在执行正式实验。缓存可查看；请在训练结束后使用在线推理。')
    raw=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode()
    memory,util=[int(x.strip()) for x in raw.split(',')]
    if memory>=256 or util>=5:
        stop_worker();raise RuntimeError('4 号 GPU 当前被占用，未启动推理，也未使用其他 GPU。')
    worker_log=(STATE/'worker.log').open('a')
    worker=subprocess.Popen([ML_PYTHON,'-B',str(ROOT/'demo/worker.py')],cwd=ROOT,env=child_env(),
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=worker_log,text=True,bufsize=1)
def task_loop():
    while True:
        try:key,req=tasks.get(timeout=60)
        except queue.Empty:stop_worker();continue
        try:
            with jobs_lock:jobs[key].update(status='running',message='正在加载模型或推理')
            start_worker()
            worker.stdin.write(json.dumps(req)+'\n');worker.stdin.flush()
            if not select.select([worker.stdout],[],[],180)[0]:
                stop_worker();raise RuntimeError('推理超过 180 秒，工作进程已释放；可重试并查看服务日志')
            line=worker.stdout.readline()
            if not line:raise RuntimeError('推理进程退出，请查看 runs/demo/worker.log')
            reply=json.loads(line)
            if not reply['ok']:raise RuntimeError(reply['error'])
            with jobs_lock:jobs[key].update(status='complete',source='online',message='在线推理完成')
        except Exception as exc:
            with jobs_lock:jobs[key].update(status='failed',message=str(exc))
        finally:tasks.task_done()
threading.Thread(target=task_loop,daemon=True).start()
def get_sample(frame):
    try:return sample(frame)
    except ValueError as e:raise HTTPException(404,str(e))
@app.get('/api/health')
def health():
    statuses={}
    for g in [4,5]:
        p=ROOT/'runs'/('queue-gpu-'+str(g)+'.json')
        statuses[str(g)]=json.loads(p.read_text()) if p.exists() else None
    return dict(mode='online',gpu=4,queues=statuses,queued=tasks.qsize(),coordinate_system=catalog()['coordinate_system'])
@app.get('/api/models')
def model_list():
    return [dict((k,v) for k,v in item.items() if k!='checkpoint') for item in models().values()]
@app.get('/api/samples')
def samples():
    return [dict(frame_id=f,index=s['index'],point_count=s['point_count'],gt_count=len(s['gt']['boxes']))
            for f,s in catalog()['frames'].items()]
@app.get('/api/samples/{frame}')
def frame_detail(frame:str):
    s=get_sample(frame)
    return {k:v for k,v in s.items() if not k.endswith('_path')}
@app.get('/api/samples/{frame}/points')
def points(frame:str):
    s=get_sample(frame)
    raw=Path(s['points_path']).read_bytes()
    out=b''.join(struct.pack('<fff',*point[:3]) for point in struct.iter_unpack('<9f',raw))
    return Response(out,media_type='application/octet-stream')
_image_lock=threading.Lock()
@app.get('/api/samples/{frame}/image')
def image(frame:str,condition:str='clean',seed:int=7):
    s=get_sample(frame)
    if condition not in CONDITIONS or not 0<=seed<2**32:raise HTTPException(400,'无效退化参数')
    if condition=='clean':return FileResponse(s['image_path'])
    output=STATE/'images'/(frame+'-'+condition+'-'+str(seed)+'.png')
    with _image_lock:
        if not output.exists():
            p=subprocess.run([ML_PYTHON,'-B',str(ROOT/'demo/image_asset.py'),frame,condition,str(seed)],
                cwd=ROOT,env=child_env(),capture_output=True,text=True,timeout=30)
            if p.returncode:raise HTTPException(500,'图像退化生成失败，请查看服务日志')
    return FileResponse(output)
@app.post('/api/tasks',status_code=202)
def submit(req:InferRequest):
    try:key,identity=request_key(req.frame_id,req.model_id,req.condition,req.seed)
    except ValueError as e:raise HTTPException(400,str(e))
    path=STATE/'results'/(key+'.json')
    with jobs_lock:
        if path.is_file():
            jobs[key]=dict(id=key,status='complete',source='cache',message='读取真实预测缓存')
        elif key not in jobs or jobs[key]['status']=='failed':
            if tasks.full():raise HTTPException(429,'任务队列已满，请稍后再试')
            if len(jobs)>256:
                for old in list(jobs):
                    if jobs[old]['status'] in ['complete','failed']:del jobs[old]
                    if len(jobs)<=192:break
            jobs[key]=dict(id=key,status='queued',source='online',message='已进入串行队列')
            tasks.put_nowait((key,req.model_dump()))
        return dict(jobs[key])
@app.get('/api/tasks/{key}')
def status(key:str):
    with jobs_lock:
        if key not in jobs:raise HTTPException(404,'任务不存在或服务已重启，请重新提交')
        return dict(jobs[key])
@app.get('/api/results/{key}')
def result(key:str):
    if not re.fullmatch('[a-f0-9]{64}',key):raise HTTPException(404,'无效结果编号')
    p=STATE/'results'/(key+'.json')
    if not p.is_file():raise HTTPException(404,'结果尚未生成')
    return json.loads(p.read_text())
@app.get('/api/metrics')
def metrics():
    results=[]
    for p in sorted((ROOT/'runs/robustness').glob('*/summary.json')):results.append(json.loads(p.read_text()))
    curves={}
    for folder in sorted((ROOT/'runs/experiments').glob('*')):
        values=[]
        for p in sorted(folder.glob('*/vis_data/scalars.json')):
            for line in p.read_text().splitlines():
                try:
                    row=json.loads(line)
                    values.append({k:v for k,v in row.items() if k in ['epoch','iter','step','loss'] or 'Overall_3D_hard' in k})
                except ValueError:continue
        curves[folder.name]=values
    return dict(complete=len(results)==6,expected_experiments=6,results=results,curves=curves,
        historical=json.loads((ROOT/'runs/baseline-evaluate/metrics.json').read_text()),
        caveat='合成图像退化实验，不代表真实恶劣天气性能；历史权重不参与新六组正式对照。')
app.mount('/',StaticFiles(directory=ROOT/'demo/web',html=True),name='web')
