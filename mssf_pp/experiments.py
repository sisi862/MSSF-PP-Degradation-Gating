"""Training/evaluation share the exact original MMEngine configuration."""
import copy
import json
from pathlib import Path

from .runtime import strict_load


def run_experiment(cfg, checkpoint=None, train=False, max_iters=None, batch_size=None, resume=False):
    from mmengine.runner import Runner
    if train:
        if batch_size is not None: cfg.train_dataloader.batch_size = batch_size
        if max_iters:
            # A smoke run verifies forward/backward/save/resume only. It is not
            # the epoch-based baseline schedule and cannot yield baseline AP.
            cfg.train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters, val_interval=max_iters+1)
            cfg.param_scheduler = []
            cfg.log_processor.by_epoch = False
            cfg.val_cfg = cfg.val_dataloader = cfg.val_evaluator = None
            cfg.default_hooks.checkpoint.by_epoch = False
            cfg.default_hooks.checkpoint.interval = max_iters
            cfg.default_hooks.logger.interval = 1
        cfg.load_from = str(Path(checkpoint).resolve()) if checkpoint else None
        cfg.resume = resume
        cfg.dump(str(Path(cfg.work_dir)/'effective_config.py'))
        runner = Runner.from_cfg(cfg)
        if checkpoint: strict_load(runner.model, checkpoint)
        runner.train()
        return {'work_dir': cfg.work_dir, 'smoke': bool(max_iters)}
    if not checkpoint: raise ValueError('评测需要 --checkpoint')
    cfg.load_from = str(Path(checkpoint).resolve())
    cfg.dump(str(Path(cfg.work_dir)/'effective_config.py'))
    runner = Runner.from_cfg(cfg)
    # Runner will apply checkpoint metadata normally; enforce key compatibility
    # first because the upstream loader is intentionally permissive.
    strict_load(runner.model, checkpoint)
    results = runner.test()
    Path(cfg.work_dir, 'metrics.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    return results


def subset(cfg, count, output):
    import mmengine
    if count <= 0: raise ValueError('--samples 需要正整数')
    dataset = cfg.test_dataloader.dataset
    data = mmengine.load(dataset.ann_file)
    data['data_list'] = data['data_list'][:count]
    if not data['data_list']: raise ValueError('验证集为空')
    path = Path(output)/'subset_infos_val.pkl'
    mmengine.dump(data, str(path))
    dataset.ann_file = str(path)
    # Dataset and metric must use precisely the same subset and sample ids.
    for evaluator in cfg.test_evaluator: evaluator.ann_file = str(path)
    return len(data['data_list'])
