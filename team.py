"""One entry point for the complete teammate bundle (stdlib until execution)."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


def verify_assets():
    path = ROOT/'assets/manifest.json'
    if not path.is_file():
        raise ValueError('缺少内置资产，请使用含assets目录的完整队友包。')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    for name, record in manifest['files'].items():
        path = (ROOT/name).resolve()
        try: path.relative_to(ROOT.resolve())
        except ValueError: raise ValueError('资产清单路径越界: '+name)
        if not path.is_file(): raise ValueError('缺少文件: '+name)
        if path.stat().st_size != record['size'] or file_hash(path) != record['sha256']:
            raise ValueError('资产文件损坏: '+name)
    return manifest


def command_for(args, output):
    sample = ROOT/'assets/sample'
    weight = ROOT/'assets/weights/epoch_40.pth'
    pretrained = ROOT/'assets/weights/image_pretrained.pth'
    common = ['--out-dir', str(output)] + (['--server'] if args.server else [])
    if args.command == 'install':
        return [sys.executable,'-B',str(ROOT/'environment/install.py')] + common + (
            ['--wheelhouse',str(Path(args.wheelhouse).expanduser().resolve())] if args.wheelhouse else [])
    action = {'check':'check','predict':'predict','prepare-smoke':'prepare',
              'train-smoke':'train','resume-smoke':'train','evaluate-smoke':'evaluate',
              'train':'train','evaluate':'evaluate'}[args.command]
    command = [sys.executable,'-B',str(ROOT/'scripts/course.py'),action]+common
    if action == 'check': return command
    command += ['--variant',args.variant,'--seed',str(args.seed),'--condition',args.condition]
    if args.command in ['train','evaluate']:
        data_root=args.data_root
        info_root=args.info_root
        if not data_root and (ROOT/'datasets/TJ4D/manifest.json').is_file():
            data_root=str(ROOT/'datasets/TJ4D/raw')
            if not info_root:info_root=str(ROOT/'datasets/TJ4D/processed')
        if not data_root and Path('/data/yangxihao/MSSF_TJ4D/kitti_infos_val.pkl').is_file():
            data_root='/data/yangxihao/MSSF_TJ4D'
        if not data_root: raise ValueError('正式训练/评测需要完整数据包，或用--data-root指定数据集')
        command += ['--data-root',str(Path(data_root).expanduser().resolve())]
        if info_root: command += ['--info-root',str(Path(info_root).expanduser().resolve())]
    else:
        command += ['--data-root',str(sample/'sample_input')]
        if action != 'prepare': command += ['--info-root',str(sample)]
    if action == 'predict':
        checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else weight
        command += ['--checkpoint',str(checkpoint),
                    '--image',str(sample/'sample_input/training/image_2/000000.png'),
                    '--points',str(sample/'training/velodyne_reduced/000000.bin'),
                    '--calib',str(sample/'sample_input/training/calib/000000.txt'),
                    '--score-thr',str(args.score_thr)]
    elif action == 'prepare': command += ['--frames','000000']
    elif args.command in ['train-smoke','resume-smoke']:
        if args.command == 'resume-smoke' and not args.checkpoint:
            raise ValueError('恢复练习需要 --checkpoint 指向上一次输出的iter_2.pth')
        checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else weight
        command += ['--checkpoint',str(checkpoint),'--max-iters',str(3 if args.command=='resume-smoke' else 2),
                    '--batch-size','1','--workers','0']
        if args.command == 'resume-smoke': command += ['--resume']
    elif action == 'evaluate':
        checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else weight
        command += ['--checkpoint',str(checkpoint),'--workers',str(args.workers)]
        if args.samples is not None:command+=['--samples',str(args.samples)]
    elif action == 'train':
        command += ['--workers',str(args.workers)]
        if args.checkpoint: command += ['--checkpoint',str(Path(args.checkpoint).expanduser().resolve())]
        else:
            path = Path(args.pretrained).expanduser().resolve() if args.pretrained else pretrained
            command += ['--pretrained',str(path)]
        if args.resume: command += ['--resume']
        if args.batch_size is not None: command += ['--batch-size',str(args.batch_size)]
        if args.max_iters is not None: command += ['--max-iters',str(args.max_iters)]
    return command


def run_logged(command, output, env, name):
    log_path = output/(name+'.log')
    with log_path.open('a',encoding='utf-8') as log:
        result = subprocess.run(command,cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        print('\n'.join(log_path.read_text(encoding='utf-8',errors='replace').splitlines()[-20:]),file=sys.stderr)
        raise RuntimeError('执行失败，完整日志: '+str(log_path))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ['serve','prepare-demo','export-demo','evaluate-robustness']:
        action, rest = argv[0], argv[1:]
        if action == 'serve':
            q=argparse.ArgumentParser(description='Local-only MSSF defense demo')
            q.add_argument('--port',type=int,default=8765)
            options=q.parse_args(rest)
            if not 1024<=options.port<=65535:raise ValueError('Invalid port')
            command=[str(ROOT/'.venv-demo/bin/python'),'-B','-m','uvicorn','demo.server:app','--host','127.0.0.1','--port',str(options.port)]
        else:
            script={'prepare-demo':'prepare_demo.py','export-demo':'export_demo.py','evaluate-robustness':'evaluate_robustness.py'}[action]
            command=['/home/yangxihao/miniconda3/envs/MSSF/bin/python','-B',str(ROOT/'scripts'/script)]+rest
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(ROOT/'cache/tmp'),CUDA_VISIBLE_DEVICES='4')
        return subprocess.call(command,cwd=ROOT,env=env)
    p = argparse.ArgumentParser(description='完整队友包：自动使用内置权重和配对数据')
    p.add_argument('command',choices=['verify','verify-data','install','check','predict','prepare-smoke',
                                     'train-smoke','resume-smoke','evaluate-smoke','train','evaluate'])
    p.add_argument('--out-dir',help='可选，产物绝对路径；默认在包旁边创建独立运行目录')
    p.add_argument('--server',action='store_true')
    p.add_argument('--gpu',type=int,help='选择物理GPU编号，例如0')
    p.add_argument('--score-thr',type=float,default=.3)
    p.add_argument('--wheelhouse',help='安装时使用的已有离线wheel目录')
    p.add_argument('--data-root')
    p.add_argument('--info-root')
    p.add_argument('--checkpoint')
    p.add_argument('--pretrained')
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--batch-size',type=int)
    p.add_argument('--max-iters',type=int,help='train命令的短训练总迭代上限；正式训练省略')
    p.add_argument('--samples',type=int,help='评测前N帧；正式完整评测省略')
    p.add_argument('--dry-run',action='store_true',help='只显示将要运行的命令，不创建产物或启动模型')
    p.add_argument('--variant', choices=['baseline','gate','augment','combined'], default='baseline')
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--condition', choices=['clean','dark_06','dark_03','blur_5','blur_13','occlusion_10','occlusion_25'],default='clean')
    p.add_argument('--resume',action='store_true')
    a = p.parse_args(argv)
    try:
        if not 0 <= a.score_thr <= 1: raise ValueError('显示阈值必须位于[0,1]')
        if a.gpu is not None and a.gpu not in [4,5]: raise ValueError('本工程仅允许物理GPU 4或5')
        if a.command not in ['verify','verify-data','install'] and a.gpu is None: a.gpu=4
        if a.workers < 0: raise ValueError('workers不能为负')
        if a.max_iters is not None and (a.max_iters <= 0 or a.command != 'train'):
            raise ValueError('--max-iters需为正整数，且只用于train命令')
        if a.samples is not None and (a.samples<=0 or a.command not in ['evaluate','evaluate-smoke']):
            raise ValueError('--samples需为正整数，且只用于评测命令')
        if a.command=='verify-data':
            from mssf_pp.data.bundle import verify_dataset
            print(json.dumps(verify_dataset(ROOT),ensure_ascii=False,indent=2))
            return 0
        manifest = verify_assets()
        if a.command == 'verify':
            print('资产校验通过：{}个文件，包含模型权重、图像预训练权重和000000配对样本。'.format(len(manifest['files'])))
            return 0
        from mssf_pp.paths import artifact_path, configure_caches
        if a.out_dir:
            output = artifact_path(a.out_dir,a.server)
        else:
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            output = artifact_path(str(ROOT/'runs'/(a.command+'-'+stamp)),a.server)
        command = command_for(a,output)
        if a.dry_run:
            print(json.dumps(command,ensure_ascii=False,indent=2))
            return 0
        if platform.system() != 'Linux' or sys.version_info[:2] != (3,9):
            raise ValueError('模型操作请在WSL2/Linux的Python3.9环境运行；先看README.md。资产verify可在Windows运行。')
        if output.exists() and not a.resume: raise ValueError('输出目录已存在，请使用新目录，避免混入上次结果: '+str(output))
        output.mkdir(parents=True,exist_ok=a.resume)
        configure_caches(output,a.server)
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['MPLBACKEND'] = 'Agg'
        if a.gpu is not None: env['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
        (output/'invocation.json').write_text(json.dumps(command,ensure_ascii=False,indent=2),encoding='utf-8')
        print('开始 {}。输出目录: {}'.format(a.command,output),flush=True)
        run_logged(command,output,env,'command')
        if a.command == 'predict':
            render = [sys.executable,'-B',str(ROOT/'scripts/render_prediction.py'),
                      '--prediction',str(output/'prediction.json'),'--out-dir',str(output)]
            if a.server: render += ['--server']
            run_logged(render,output,env,'render')
            print('查看结果: '+str(output/'prediction.png'))
            print('预测数据: '+str(output/'prediction.json'))
        elif a.command in ['train-smoke','resume-smoke']:
            print('新权重: '+str(output/('iter_3.pth' if a.command=='resume-smoke' else 'iter_2.pth')))
        elif a.command == 'check': print('环境报告: '+str(output/'environment.json'))
        elif a.command in ['evaluate-smoke','evaluate']:
            print('评测结果: '+str(output/'metrics.json'))
            if a.command == 'evaluate-smoke': print('此单帧分数仅验证流程，不能用于比较模型精度。')
        print('完成。日志: '+str(output/'command.log'))
        return 0
    except (OSError,ValueError,RuntimeError,KeyError) as exc:
        print('错误: '+str(exc),file=sys.stderr)
        return 2


if __name__ == '__main__': raise SystemExit(main())
