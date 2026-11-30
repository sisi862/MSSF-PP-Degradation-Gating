"""Persistent per-GPU FIFO; no scheduled service and no interference with other jobs."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/yangxihao/miniconda3/envs/MSSF/bin/python'
p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,choices=[4,5],required=True);a=p.parse_args()
lock=(ROOT/'runs'/('gpu-'+str(a.gpu)+'.lock')).open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
schedules={4:[('baseline',7),('augment',7),('baseline',19)],5:[('gate',7),('combined',7),('combined',19)]}
status_path=ROOT/'runs'/('queue-gpu-'+str(a.gpu)+'.json')
def state(**kwargs):
    kwargs.update(gpu=a.gpu,updated_unix=time.time(),pid=os.getpid())
    tmp=status_path.with_suffix('.tmp');tmp.write_text(json.dumps(kwargs,indent=2));tmp.replace(status_path)
def idle():
    text=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode()
    memory,util=[int(v.strip()) for v in text.split(',')]
    return memory<256 and util<5
def run(command,logfile):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONDONTWRITEBYTECODE='1')
    with logfile.open('a') as log:
        subprocess.run([PYTHON,'-B']+command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
try:
    check=json.loads((ROOT/'runs/reliability-check/acceptance.json').read_text())
    stages=json.loads((ROOT/'runs/acceptance-status.json').read_text())
    baseline=json.loads((ROOT/'runs/baseline-validation.json').read_text())
    assert check['passed'] and len(stages)==3 and all(x['exit_code']==0 for x in stages)
    assert len(baseline)==3 and all(x['returncode']==0 for x in baseline)
    for variant,seed in schedules[a.gpu]:
        name=variant+'-seed'+str(seed)
        output=ROOT/'runs/experiments'/name
        output.parent.mkdir(exist_ok=True)
        final=output/'epoch_40.pth'
        while not idle():
            state(status='waiting_for_gpu',experiment=name);time.sleep(30)
        if not final.is_file():
            command=['team.py','train','--gpu',str(a.gpu),'--server','--variant',variant,'--seed',str(seed),'--workers','4','--out-dir',str(output)]
            latest=output/'last_checkpoint'
            if output.exists():
                if not latest.is_file():raise RuntimeError('Incomplete run without recovery checkpoint: '+name)
                checkpoint=Path(latest.read_text().strip())
                if not checkpoint.is_file():raise RuntimeError('Missing resume checkpoint')
                command+=['--resume','--checkpoint',str(checkpoint)]
            state(status='training',experiment=name,output=str(output),expected_epochs=40)
            run(command,ROOT/'runs'/('train-'+name+'.log'))
        state(status='evaluating',experiment=name)
        run(['scripts/evaluate_robustness.py','--gpu',str(a.gpu),'--variant',variant,'--seed',str(seed),
             '--checkpoint',str(final),'--out-dir',str(ROOT/'runs/robustness'/name)],
            ROOT/'runs'/('eval-'+name+'.log'))
        state(status='experiment_complete',experiment=name)
    state(status='complete',experiments=schedules[a.gpu])
except Exception as exc:
    state(status='failed',error=str(exc))
    raise
