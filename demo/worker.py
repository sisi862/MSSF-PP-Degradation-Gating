"""Resident ML worker. One JSON request/response per line; diagnostics on stderr."""
import sys,json,time,copy,gc,traceback,contextlib,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from demo.common import STATE,DATA,models,sample,request_key,write_json
protocol=sys.stdout
sys.stdout=sys.stderr
from mssf_pp.runtime import initialize,load_config,build_model
initialize(STATE/'worker',True)
from mssf_pp.variants import configure_variant
from mssf_pp.inference import prepare_frame,prediction_json
from mmengine.dataset import pseudo_collate
from mmengine.runner import set_random_seed
import torch
model=None;loaded=None;cfg=None
for line in sys.stdin:
    try:
        req=json.loads(line);frame=req['frame_id'];condition=req.get('condition','clean');seed=req.get('seed',7)
        key,identity=request_key(frame,req['model_id'],condition,seed)
        spec=models()[req['model_id']]
        start=time.perf_counter()
        if loaded!=spec['weight_sha256']:
            if model is not None:del model;model=None;gc.collect();torch.cuda.empty_cache()
            cfg=load_config(DATA,DATA,STATE/'worker',workers=0)
            configure_variant(cfg,spec['variant'],7,'clean',False)
            set_random_seed(7)
            model=build_model(cfg,spec['checkpoint'])
            loaded=spec['weight_sha256']
            # Warm up on the requested frame; excluded from reported forward latency.
            info=sample(frame)
            batch=pseudo_collate([prepare_frame(cfg,info['image_path'],info['points_path'],info['calibration_path'])])
            with torch.no_grad():
                for _ in range(5):model.test_step(batch)
            torch.cuda.synchronize()
        cfg_frame=copy.deepcopy(cfg)
        configure_variant(cfg_frame,spec['variant'],seed,condition,False)
        info=sample(frame)
        set_random_seed(7)
        batch=pseudo_collate([prepare_frame(cfg_frame,info['image_path'],info['points_path'],info['calibration_path'])])
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        tic=time.perf_counter()
        with torch.no_grad():result=prediction_json(model.test_step(batch)[0],frame,0.3)
        torch.cuda.synchronize();ms=(time.perf_counter()-tic)*1000
        result.update(identity,cache_key=key,source='online',model_title=spec['title'],
            timings=dict(forward_ms=ms,request_ms=(time.perf_counter()-start)*1000,
                timing_scope='warmed model.test_step including preprocessing; excludes image I/O'),
            parameter_count=sum(p.numel() for p in model.parameters()),
            gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20)
        write_json(STATE/'results'/(key+'.json'),result)
        reply=dict(ok=True,key=key,result=result)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr);reply=dict(ok=False,error=str(exc))
    protocol.write(json.dumps(reply,ensure_ascii=False)+'\n');protocol.flush()
