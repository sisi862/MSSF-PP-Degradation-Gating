"""Install into the currently activated dedicated Python 3.9 Linux env."""
import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mssf_pp.paths import configure_caches, absolute_path, artifact_path, is_within


def main():
    p = argparse.ArgumentParser(description='WSL2/Linux Python3.9 CUDA11.3环境安装')
    p.add_argument('--out-dir',required=True,help='安装日志和缓存的绝对目录')
    p.add_argument('--server',action='store_true')
    p.add_argument('--wheelhouse',help='已有离线wheel目录；指定后不联网')
    p.add_argument('--download-only',action='store_true',help='只下载轮子至out-dir/wheels')
    a = p.parse_args()
    out = configure_caches(a.out_dir,a.server)
    if platform.system() != 'Linux' or sys.version_info[:2] != (3,9):
        raise SystemExit('请在 WSL2/Linux 的独立 Python 3.9 环境中运行')
    if not a.download_only and (a.server or Path.home() == Path('/home/yangxihao')):
        artifact_path(sys.prefix,server=True)
    root = Path(__file__).resolve().parent
    command = [sys.executable,'-m','pip']
    command += ['download','--dest',str(out/'wheels')] if a.download_only else ['install']
    command += ['--retries','0','--timeout','15','--only-binary=:all:',
                '-r',str(root/'requirements.txt'),'-c',str(root/'constraints.txt')]
    if a.wheelhouse:
        command += ['--no-index','--find-links',str(absolute_path(a.wheelhouse))]
    else:
        command += ['--index-url','https://pypi.org/simple',
                    '--find-links','https://download.pytorch.org/whl/torch_stable.html',
                    '--find-links','https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html',
                    '--find-links','https://data.pyg.org/whl/torch-1.10.0+cu113.html']
    with (out/'install.log').open('w',encoding='utf-8') as log:
        result = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode: raise SystemExit('安装失败，查看 '+str(out/'install.log'))
    print('完成。日志: '+str(out/'install.log'))


if __name__ == '__main__': main()
