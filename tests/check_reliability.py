"""GPU acceptance: baseline equivalence, identity initialization and gate gradients."""
import copy, gc, json, sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mssf_pp.runtime import initialize,load_config,build_model
out,_=initialize(ROOT/'runs/reliability-check',True)
import numpy as np
import torch
from mmengine.runner import set_random_seed
from mmengine.dataset import pseudo_collate
from mmdet3d.registry import MODELS,DATASETS
from mssf_pp.variants import configure_variant
from mssf_pp.models.reliability import FusionUpdateGate
from mssf_pp.corruptions import fixed_degrade,degrade
from mssf_pp.data.corruption import CourseImageDegradation
report={}
cfg=load_config('/data/yangxihao/MSSF_TJ4D',None,out,workers=0)
dataset=DATASETS.build(cfg.test_dataloader.dataset)
batches=[pseudo_collate([dataset[i]]) for i in [0,680,1360]]
weight=ROOT/'assets/weights/epoch_40.pth'
state=torch.load(weight,map_location='cpu')['state_dict']
original=copy.deepcopy(cfg)
def unprefix(node):
    if isinstance(node,dict):
        for k,v in node.items():
            if k=='type' and isinstance(v,str) and v.startswith('Course'):node[k]=v[6:]
            else:unprefix(v)
    elif isinstance(node,list):
        for item in node:unprefix(item)
unprefix(original.model)
preds=[]
for mode in ['sealed-original','baseline','identity-gate']:
    set_random_seed(7,deterministic=False)
    c=copy.deepcopy(original if mode=='sealed-original' else cfg)
    if mode=='identity-gate':
        configure_variant(c,'gate',7)
        model=MODELS.build(c.model)
        model.init_weights()
        missing,unexpected=model.load_state_dict(state,strict=False)
        assert missing and all('.reliability_gate.' in k for k in missing)
        assert not unexpected
        for m in model.modules():
            if isinstance(m,FusionUpdateGate):
                assert torch.count_nonzero(m.mlp[-1].weight)==0
                assert torch.count_nonzero(m.mlp[-1].bias)==0
        report['expected_new_keys']=missing
        model=model.cuda().eval()
    else:model=build_model(c,weight)
    group=[]
    with torch.no_grad():
        for batch in batches:
            set_random_seed(7,deterministic=False)
            p=model.test_step(copy.deepcopy(batch))[0].pred_instances_3d
            group.append((p.bboxes_3d.tensor.cpu(),p.scores_3d.cpu(),p.labels_3d.cpu()))
    preds.append(group)
    del model
    gc.collect();torch.cuda.empty_cache()
comparisons=[]
for group in preds[1:]:
    for a,b in zip(preds[0],group):
        assert torch.equal(a[2],b[2])
        assert torch.allclose(a[0],b[0],atol=1e-5,rtol=1e-5)
        assert torch.allclose(a[1],b[1],atol=1e-6,rtol=1e-5)
        comparisons.append({'boxes_error':float((a[0]-b[0]).abs().max()),'scores_error':float((a[1]-b[1]).abs().max())})
report['prediction_comparisons']=comparisons
gate=FusionUpdateGate().cuda()
radar=torch.randn(4,64,device='cuda');update=torch.randn_like(radar,requires_grad=True)
centroids=torch.tensor([[0,1,2,3],[2,2,3,4],[2,0,1,1],[0,3,4,5]],device='cuda',dtype=torch.float32)
locs=torch.rand(4,160,2,device='cuda');locs[1]=2.;locs[2]=float('nan')
weights=torch.softmax(torch.randn(4,8,20,device='cuda'),-1).reshape(4,160,1)
def forward():
    return gate(radar,update,centroids,locs,weights,[0,-39.68,-4,69.12,39.68,2])
assert torch.equal(forward(),update)
optimizer=torch.optim.Adam(gate.parameters(),lr=.01)
forward().square().mean().backward()
assert gate.mlp[-1].weight.grad.abs().sum()>0
optimizer.step();optimizer.zero_grad()
forward().square().mean().backward()
assert gate.mlp[0].weight.grad.abs().sum()>0
assert torch.isfinite(forward()).all()
assert gate(radar[:0],update[:0],centroids[:0],locs[:0],weights[:0],[0,-1,-1,1,1,1]).shape==(0,64)
report['gate_gradient_empty_batch_and_invalid_sampling']=True
image=np.arange(64*96*3,dtype=np.uint8).reshape(64,96,3)
for cond in ['clean','dark_03','blur_13','occlusion_25']:
    before=image.copy()
    a=fixed_degrade(image,cond,'000000',7)
    b=fixed_degrade(image,cond,'000000',7)
    assert np.array_equal(a,b) and np.array_equal(before,image)
    assert a.shape==image.shape and a.dtype==image.dtype
np.random.seed(7);rng_before=np.random.get_state()
transform=CourseImageDegradation(training=True)
for i in range(10):transform(dict(img=image.copy(),img_path='000000.png'))
rng_after=np.random.get_state()
assert np.array_equal(rng_before[1],rng_after[1]) and rng_before[2:]==rng_after[2:]
for variant in ['baseline','gate','augment','combined']:
    c=configure_variant(copy.deepcopy(cfg),variant,7,training=True)
    def find(node):
        if 'pipeline' in node:return node['pipeline']
        return find(node['dataset'])
    p=find(c.train_dataloader.dataset)
    assert sum(t['type']=='CourseImageDegradation' for t in p)==int(variant in ['augment','combined'])
report['deterministic_corruptions_and_augmentation_rng_isolation']=True
report['passed']=True
(out/'acceptance.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
