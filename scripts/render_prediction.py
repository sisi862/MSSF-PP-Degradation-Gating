"""Project native LiDAR bottom-center boxes into the paired camera image."""
import argparse
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prediction',required=True)
    p.add_argument('--out-dir',required=True)
    p.add_argument('--server',action='store_true')
    a = p.parse_args()
    from mssf_pp.paths import configure_caches
    output = configure_caches(a.out_dir,a.server)
    import cv2
    import numpy as np
    from mssf_pp.inference import read_calibration
    data = json.loads(Path(a.prediction).read_text(encoding='utf-8'))
    image = cv2.imread(data['inputs']['image'])
    if image is None: raise ValueError('图像读取失败')
    matrix = read_calibration(data['inputs']['calibration'])['lidar2img']
    h,w = image.shape[:2]
    pattern = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],
                        [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],dtype=np.float32)
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for index in data['display_indices']:
        x,y,z,dx,dy,dz,yaw = data['boxes'][index][:7]
        corners = pattern*np.array([dx/2,dy/2,dz],dtype=np.float32)
        c,s = np.cos(yaw),np.sin(yaw)
        rotation = np.array([[c,-s,0],[s,c,0],[0,0,1]],dtype=np.float32)
        corners = corners@rotation.T+np.array([x,y,z],dtype=np.float32)
        homogeneous = np.concatenate([corners,np.ones((8,1),dtype=np.float32)],axis=1)
        projected = homogeneous@matrix.T
        valid = projected[:,2] > .1
        pixels = projected[:,:2]/np.maximum(projected[:,2:3],.1)
        pixels = np.clip(pixels,-1000000,1000000).astype(int)
        for start,end in edges:
            if not(valid[start] and valid[end]): continue
            ok,p1,p2 = cv2.clipLine((0,0,w,h),tuple(map(int,pixels[start])),tuple(map(int,pixels[end])))
            if ok: cv2.line(image,p1,p2,(255,255,0),2,cv2.LINE_AA)
        visible = pixels[valid]
        if len(visible):
            anchor = np.clip(visible.min(axis=0),[0,25],[max(w-220,0),h-1])
            label = data['classes'][data['labels'][index]]+' {:.2f}'.format(data['scores'][index])
            cv2.putText(image,label,tuple(map(int,anchor)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,0),1,cv2.LINE_AA)
    cv2.rectangle(image,(0,0),(w,35),(20,20,20),-1)
    title = 'MSSF-PP | frame {} | display score >= {:.2f}'.format(data['frame_id'],data['display_score_threshold'])
    cv2.putText(image,title,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
    if not cv2.imwrite(str(output/'prediction.png'),image): raise OSError('结果图保存失败')
    print(output/'prediction.png')


if __name__ == '__main__': main()
