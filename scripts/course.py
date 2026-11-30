"""Unified entry point; all library imports occur after cache routing."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    import faulthandler
    faulthandler.enable()
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description='MSSF-PP / TJ4D 大作业')
    parser.add_argument('command', choices=['check','prepare','train','evaluate','predict'])
    parser.add_argument('--out-dir', required=True, help='产物根目录，必须为绝对路径')
    parser.add_argument('--server', action='store_true', help='强制写入 /data/yangxihao/')
    parser.add_argument('--data-root', help='包含 training 的TJ4D数据根目录')
    parser.add_argument('--info-root', help='包含infos和training/velodyne_reduced的预处理目录')
    parser.add_argument('--checkpoint', help='MSSF-PP权重')
    parser.add_argument('--pretrained', help='从头训练所需的图像预训练权重')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--max-iters', type=int, help='仅用于短训练验收')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--samples', type=int, help='评测前N个样本，省略即完整验证集')
    parser.add_argument('--frames', nargs='+', help='小样本预处理帧号，例如000000')
    parser.add_argument('--image')
    parser.add_argument('--points', help='9列float32、已做视野裁剪的雷达点云')
    parser.add_argument('--calib', help='KITTI格式标定文件')
    parser.add_argument('--score-thr', type=float, default=.3, help='仅控制显示，不改变评测或模型NMS阈值')
    parser.add_argument('--variant', choices=['baseline','gate','augment','combined'], default='baseline')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--condition', choices=['clean','dark_06','dark_03','blur_5','blur_13','occlusion_10','occlusion_25'], default='clean')
    args = parser.parse_args(argv)
    from mssf_pp.runtime import initialize, check_environment, load_config
    try:
        if not 0 <= args.score_thr <= 1: raise ValueError('显示阈值需位于[0,1]')
        if args.max_iters is not None and args.max_iters <= 0: raise ValueError('--max-iters 需要正整数')
        if args.workers is not None and args.workers < 0: raise ValueError('--workers不能为负')
        if args.batch_size is not None and args.batch_size <= 0: raise ValueError('--batch-size需要正整数')
        if args.resume and not args.checkpoint: raise ValueError('--resume需要明确指定--checkpoint')
        if args.command == 'check':
            result = check_environment(args.out_dir, args.server)
        else:
            output, _ = initialize(args.out_dir, args.server)
            os.chdir(output)
            if args.command == 'prepare':
                if not args.data_root: raise ValueError('需要 --data-root')
                from mssf_pp.data.prepare import prepare
                result = prepare(args.data_root, output, args.server, args.frames)
            else:
                if not args.data_root: raise ValueError('需要 --data-root')
                training = args.command == 'train'
                cfg = load_config(args.data_root, args.info_root, output,
                                  training=training and not args.checkpoint,
                                  pretrained=args.pretrained, workers=args.workers)
                from mssf_pp.variants import configure_variant, record_provenance
                configure_variant(cfg,args.variant,args.seed,args.condition,training)
                record_provenance(cfg,output,args.checkpoint,args.pretrained)
                cfg.dump(str(output/'effective_config.py'))
                if args.command == 'predict':
                    if not all([args.checkpoint,args.image,args.points,args.calib]):
                        raise ValueError('预测需要 --checkpoint --image --points --calib')
                    from mssf_pp.inference import predict
                    result = predict(cfg,args.checkpoint,args.image,args.points,args.calib,output,args.score_thr)
                    result = {'prediction': str(output/'prediction.json'), 'detections': len(result['boxes'])}
                else:
                    from mssf_pp.experiments import run_experiment, subset
                    if args.samples:
                        if training: raise ValueError('--samples仅用于评测；训练小样本需先prepare --frames')
                        subset(cfg,args.samples,output)
                    result = run_experiment(cfg,args.checkpoint,training,args.max_iters,args.batch_size,args.resume)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0 if result.get('ok',True) else 2
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print('错误: '+str(exc),file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
