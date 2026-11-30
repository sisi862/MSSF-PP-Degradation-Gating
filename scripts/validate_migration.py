"""Compare course modules with the unchanged classes in the sealed baseline."""
import argparse
import copy
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description='同权重、同输入的新旧模型输出对比')
    p.add_argument('--data-root', required=True)
    p.add_argument('--info-root')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--server', action='store_true')
    p.add_argument('--indices', nargs='+', type=int, default=[0,680,1360])
    a = p.parse_args()
    from mssf_pp.runtime import initialize, load_config, build_model
    output, _ = initialize(a.out_dir,a.server)
    import torch
    from mmengine.runner import set_random_seed
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from mmengine.dataset import pseudo_collate
    from mmdet3d.registry import DATASETS
    cfg = load_config(a.data_root,a.info_root,output,workers=0)
    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    batches = [pseudo_collate([dataset[i]]) for i in a.indices]
    original = copy.deepcopy(cfg)
    def unprefix(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key == 'type' and isinstance(item,str) and item.startswith('Course'): value[key] = item[6:]
                else: unprefix(item)
        elif isinstance(value,list):
            for item in value: unprefix(item)
    unprefix(original.model)
    predictions, keys = [], []
    for config in [original,cfg]:
        set_random_seed(7, deterministic=False)
        model = build_model(config,a.checkpoint)
        keys.append(set(model.state_dict()))
        group = []
        with torch.no_grad():
            for batch in batches:
                set_random_seed(7, deterministic=False)
                sample = model.test_step(copy.deepcopy(batch))[0].pred_instances_3d
                group.append((sample.bboxes_3d.tensor.cpu(),sample.scores_3d.cpu(),sample.labels_3d.cpu()))
        predictions.append(group)
        del model
        torch.cuda.empty_cache()
    assert keys[0] == keys[1], 'state_dict keys changed'
    frames = []
    for index, left, right in zip(a.indices,*predictions):
        print('comparison',index,'shapes',left[0].shape,right[0].shape,
              'box_error',float((left[0]-right[0]).abs().max()) if left[0].shape==right[0].shape and len(left[0]) else None,
              'score_error',float((left[1]-right[1]).abs().max()) if left[1].shape==right[1].shape and len(left[1]) else None,flush=True)
        assert torch.equal(left[2],right[2]), 'class/order mismatch'
        assert left[0].shape == right[0].shape, 'box count mismatch'
        assert torch.allclose(left[0],right[0],atol=1e-5,rtol=1e-5), 'box mismatch'
        assert torch.allclose(left[1],right[1],atol=1e-6,rtol=1e-5), 'score mismatch'
        frames.append({'validation_index': index, 'detections': len(left[1]),
                       'max_box_abs_error': float((left[0]-right[0]).abs().max()) if len(left[0]) else 0.,
                       'max_score_abs_error': float((left[1]-right[1]).abs().max()) if len(left[1]) else 0.})
    report = {'passed': True, 'state_dict_keys':len(keys[0]), 'frames':frames,
              'reference': 'unchanged original classes in hash-locked runtime snapshot'}
    (output/'migration_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
