"""Build a self-contained replay using real cached/inferred predictions."""
import sys,os,json,time,shutil,struct,subprocess,fcntl,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from demo.common import STATE,models,catalog,request_key,child_env,write_json,ML_PYTHON
OUT=ROOT/'exports/MSSF-PP-Defense'
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    frames=catalog()['frames'];ids=list(frames)
    uniform=[ids[round(i*(len(ids)-1)/47)] for i in range(48)]
    extra=[]
    # Twelve class/geometry examples, selected without looking at outcome.
    for label in range(4):
        candidates=[f for f in ids if f not in uniform and f not in extra and label in frames[f]['gt']['labels']]
        candidates.sort(key=lambda f:len(frames[f]['gt']['boxes']),reverse=True)
        for j in range(3):
            if candidates:extra.append(candidates[round(j*(len(candidates)-1)/2)])
    extra=list(dict.fromkeys(extra))
    for f in ids:
        if len(extra)>=12:break
        if f not in uniform and f not in extra:extra.append(f)
    chosen=uniform+extra[:12];assert len(set(chosen))==60
    conditions=['clean','dark_06','dark_03','blur_5','blur_13','occlusion_10','occlusion_25']
    lock=(ROOT/'runs/gpu-4.lock').open('a')
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:print('Waiting for demo GPU lock',flush=True);time.sleep(10)
    while True:
        mem,util=map(int,subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode().split(','))
        if mem<256 and util<5:break
        print('GPU4 occupied; waiting without changing GPU',flush=True);time.sleep(15)
    with (STATE/'export-worker.log').open('a') as log:
        worker=subprocess.Popen([ML_PYTHON,'-B',str(ROOT/'demo/worker.py')],cwd=ROOT,env=child_env(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        try:
            done=0
            for model in ['baseline-seed7','combined-seed7']:
                for condition in conditions:
                    for frame in chosen:
                        key,request=request_key(frame,model,condition,7)
                        target=STATE/'results'/(key+'.json')
                        if not target.exists():
                            worker.stdin.write(json.dumps(dict(frame_id=frame,model_id=model,condition=condition,seed=7))+'\n');worker.stdin.flush()
                            import select
                            if not select.select([worker.stdout],[],[],180)[0]:raise RuntimeError('Worker timeout')
                            response=json.loads(worker.stdout.readline())
                            if not response['ok']:raise RuntimeError(response['error'])
                        done+=1
                        if done%30==0:write_json(STATE/'export-status.json',dict(status='predicting',completed=done,total=840));print('Predictions',done,'/840',flush=True)
        finally:worker.terminate();worker.wait(timeout=15);lock.close()
    shutil.copytree(ROOT/'demo/web',OUT,dirs_exist_ok=True)
    (OUT/'data').mkdir(exist_ok=True)
    config=dict(mode='offline',samples=[],models=[{k:v for k,v in models()[m].items() if k!='checkpoint'} for m in ['baseline-seed7','combined-seed7']],frames={},predictions={},metrics='data/metrics.json')
    # Import shared degradation in the existing ML environment only.
    from demo.image_asset import render
    for i,frame in enumerate(chosen):
        s=frames[frame]
        meta={k:v for k,v in s.items() if not k.endswith('_path')}
        metadata='data/'+frame+'.json';write_json(OUT/metadata,meta)
        points='data/'+frame+'.bin'
        raw=Path(s['points_path']).read_bytes()
        (OUT/points).write_bytes(b''.join(struct.pack('<fff',*p[:3]) for p in struct.iter_unpack('<9f',raw)))
        images={}
        for condition in conditions:
            path='data/'+frame+'-'+condition+'.png'
            shutil.copy2(render(frame,condition,7),OUT/path);images[condition]=path
            for model in ['baseline-seed7','combined-seed7']:
                key,_=request_key(frame,model,condition,7)
                result=json.loads((STATE/'results'/(key+'.json')).read_text());result['source']='offline'
                predpath='data/'+key+'.json';write_json(OUT/predpath,result)
                config['predictions'][model+'|'+frame+'|'+condition+'|7']=predpath
        config['frames'][frame]=dict(metadata=metadata,points=points,images=images)
        config['samples'].append(dict(frame_id=frame,index=s['index'],point_count=s['point_count'],gt_count=len(s['gt']['boxes'])))
    metrics=json.loads(urllib.request.urlopen('http://127.0.0.1:8765/api/metrics').read())
    write_json(OUT/'data/metrics.json',metrics)
    write_json(OUT/'config.json',config)
    write_json(OUT/'selection.json',dict(uniform48=uniform,analysis12=extra[:12],basis='48 evenly spaced validation indices; 12 selected by class coverage and object density before reading prediction outcome. Inspect both successes and failures; this subset is not used for quantitative claims.'))
    (OUT/'start.py').write_text("from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler\nfrom pathlib import Path\nimport os,webbrowser\nos.chdir(Path(__file__).resolve().parent)\nwebbrowser.open('http://127.0.0.1:8766')\nprint('Open http://127.0.0.1:8766 ; Ctrl+C to stop')\nThreadingHTTPServer(('127.0.0.1',8766),SimpleHTTPRequestHandler).serve_forever()\n")
    (OUT/'start.bat').write_text('@echo off\r\ncd /d "%~dp0"\r\npython start.py\r\npause\r\n')
    (OUT/'README.txt').write_text('MSSF-PP offline replay\nRequires existing Python 3.9+ and a modern WebGL browser. Run start.bat on Windows or python start.py. No GPU, SSH, WSL or Internet required. Do not open index.html directly.\n60 validation frames; 2 models; 7 conditions; 840 real predictions. Complete metrics use all 2040 validation frames.\n',encoding='utf-8')
    archive=ROOT/'exports/MSSF-PP-Defense.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in OUT.rglob('*'):
            if p.is_symlink():raise RuntimeError('Unexpected symlink')
            if p.is_file():z.write(p,str(Path(OUT.name)/p.relative_to(OUT)))
    write_json(STATE/'export-status.json',dict(status='complete',frames=60,predictions=840,archive=str(archive),size=archive.stat().st_size))
    print('READY',archive,archive.stat().st_size,flush=True)
if __name__=='__main__':run()
