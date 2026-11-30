import os,subprocess,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/yangxihao/miniconda3/envs/MSSF/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='5',PYTHONDONTWRITEBYTECODE='1')
commands=[
 ['tests/check_reliability.py'],
 ['team.py','train','--variant','combined','--gpu','5','--server','--max-iters','2','--batch-size','1','--workers','0','--out-dir',str(ROOT/'runs/combined-smoke')],
 ['team.py','train','--variant','combined','--gpu','5','--server','--max-iters','3','--batch-size','1','--workers','0','--resume','--checkpoint',str(ROOT/'runs/combined-smoke/iter_2.pth'),'--out-dir',str(ROOT/'runs/combined-resume')]
]
results=[]
for index,command in enumerate(commands):
    with (ROOT/'runs'/('acceptance-'+str(index)+'.log')).open('w') as log:
        r=subprocess.run([PYTHON,'-B']+command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    results.append({'command':command,'exit_code':r.returncode})
    (ROOT/'runs/acceptance-status.json').write_text(json.dumps(results,indent=2))
    if r.returncode:sys.exit(r.returncode)
