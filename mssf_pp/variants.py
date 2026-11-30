"""Four predeclared experimental conditions; baseline settings remain unchanged."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
VARIANTS = {
    'baseline': dict(gate=False, augment=False),
    'gate': dict(gate=True, augment=False),
    'augment': dict(gate=False, augment=True),
    'combined': dict(gate=True, augment=True)
}
METRIC = 'Kitti metric/pred_instances_3d/KITTI/Overall_3D_hard'

def configure_variant(cfg, variant='baseline', seed=7, condition='clean', training=False):
    settings = VARIANTS[variant]
    if settings['gate']:
        for name in ['middle_encoder', 'backbone']:
            optional = dict(cfg.model[name].get('optional_cfg', {}))
            optional['reliability_gate'] = True
            cfg.model[name]['optional_cfg'] = optional
    cfg.randomness = dict(seed=seed, deterministic=False)
    def edit(node, train):
        if isinstance(node, dict):
            if node.get('type') == 'CourseTJ4DDataset':
                pipeline = node['pipeline']
                insertion = dict(type='CourseImageDegradation',
                    training=bool(train and settings['augment']), condition=condition if not train else 'clean', seed=seed)
                if (train and settings['augment']) or (not train and condition!='clean'):
                    index = next(i for i, t in enumerate(pipeline) if t['type']=='LoadImageFromFile')
                    pipeline.insert(index+1,insertion)
            for value in node.values():
                edit(value,train)
        elif isinstance(node,list):
            for value in node: edit(value,train)
    edit(cfg.train_dataloader.dataset,True)
    edit(cfg.val_dataloader.dataset,False)
    edit(cfg.test_dataloader.dataset,False)
    if training:
        cfg.default_hooks.checkpoint.update(interval=1,max_keep_ckpts=3,save_last=True,save_best=METRIC,rule='greater')
    cfg.course_experiment = dict(variant=variant,seed=seed,condition=condition,**settings)
    return cfg

def record_provenance(cfg, output, checkpoint=None, pretrained=None):
    from mssf_pp.runtime import ROOT
    def digest(path):
        h=hashlib.sha256()
        with Path(path).open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
        return h.hexdigest()
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0')
    commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],env=env).decode().strip()
    diff=subprocess.check_output(['git','-C',str(ROOT),'diff','HEAD'],env=env)
    config_bytes=cfg.pretty_text.encode()
    record={'commit':commit,'working_diff_sha256':hashlib.sha256(diff).hexdigest(),
            'config_sha256':hashlib.sha256(config_bytes).hexdigest(),
            'experiment':dict(cfg.get('course_experiment',{})),
            'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'input_weights':{str(p):digest(p) for p in [checkpoint,pretrained] if p}}
    Path(output,'source.patch').write_bytes(diff)
    Path(output,'provenance.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
