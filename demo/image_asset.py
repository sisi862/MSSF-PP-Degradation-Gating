"""Lossless visual copy using the very same image degradation function."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from demo.common import sample,STATE,CONDITIONS
from mssf_pp.corruptions import fixed_degrade
import cv2
def render(frame,condition,seed=7):
    if condition not in CONDITIONS:raise ValueError('Unknown condition')
    info=sample(frame)
    output=STATE/'images'/(frame+'-'+condition+'-'+str(seed)+'.png')
    output.parent.mkdir(parents=True,exist_ok=True)
    if not output.exists():
        image=cv2.imread(info['image_path'],cv2.IMREAD_UNCHANGED)
        degraded=fixed_degrade(image,condition,frame,seed)
        tmp=output.with_name(output.stem+'.tmp.png')
        if not cv2.imwrite(str(tmp),degraded):raise IOError('PNG write failed')
        tmp.replace(output)
    return output
if __name__=='__main__':print(render(sys.argv[1],sys.argv[2],int(sys.argv[3])))
