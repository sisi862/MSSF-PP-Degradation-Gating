"""Seven conditions, unchanged TJ4D evaluator and full validation split."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
from mssf_pp.corruptions import CONDITIONS
p=argparse.ArgumentParser()
p.add_argument('--variant',choices=['baseline','gate','augment','combined'],required=True)
p.add_argument('--checkpoint',required=True)
p.add_argument('--out-dir',required=True)
p.add_argument('--seed',type=int,default=7)
p.add_argument('--gpu',type=int,choices=[4,5],required=True)
p.add_argument('--samples',type=int)
a=p.parse_args()
out=Path(a.out_dir).resolve();out.relative_to(ROOT)
out.mkdir(parents=True,exist_ok=True)
results={}
for condition in CONDITIONS:
    target=out/condition
    if not (target/'metrics.json').is_file():
        command=[sys.executable,'-B',str(ROOT/'scripts/course.py'),'evaluate',
            '--server','--data-root','/data/yangxihao/MSSF_TJ4D','--workers','4',
            '--checkpoint',a.checkpoint,'--variant',a.variant,'--seed','7',
            '--condition',condition,'--out-dir',str(target)]
        if a.samples:command+=['--samples',str(a.samples)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONDONTWRITEBYTECODE='1')
        with (out/(condition+'.log')).open('a') as log:
            subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    results[condition]=json.loads((target/'metrics.json').read_text())
    (out/'metrics-all.json').write_text(json.dumps(results,indent=2))
key='Kitti metric/pred_instances_3d/KITTI/Overall_3D_hard'
clean=results['clean'][key]
mean=sum(v[key] for k,v in results.items() if k!='clean')/6
summary={'variant':a.variant,'training_seed':a.seed,'corruption_seed':7,
         'checkpoint':str(Path(a.checkpoint).resolve()),'samples':a.samples or 2040,
         'clean_3d_hard':clean,'mean_corrupted_3d_hard':mean,'absolute_drop':clean-mean,
         'relative_drop_percent':100*(clean-mean)/clean if clean else None,'conditions':results}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='conditions'},indent=2))
