"""Shared train/evaluation/demo image transformations; no disk writes."""
import hashlib
import cv2
import numpy as np

CONDITIONS = {
    'clean': ('clean', 0.),
    'dark_06': ('dark', .6), 'dark_03': ('dark', .3),
    'blur_5': ('blur', 5), 'blur_13': ('blur', 13),
    'occlusion_10': ('occlusion', .10), 'occlusion_25': ('occlusion', .25)
}

def frame_seed(frame_id, seed=7):
    return int.from_bytes(hashlib.sha256((str(seed)+':'+str(frame_id)).encode()).digest()[:4], 'little')

def degrade(image, kind='clean', severity=0, rng=None):
    if kind == 'clean':
        return image.copy()
    rng = rng if rng is not None else np.random.RandomState(0)
    dtype = image.dtype
    out = image.astype(np.float32, copy=True)
    if kind == 'dark':
        if not 0 <= severity <= 1: raise ValueError('brightness must be in [0,1]')
        out *= float(severity)
    elif kind == 'blur':
        kernel = int(severity)
        if kernel < 1 or kernel % 2 != 1: raise ValueError('blur kernel must be positive and odd')
        out = cv2.GaussianBlur(out, (kernel, kernel), 0)
    elif kind == 'occlusion':
        if not 0 < severity < 1: raise ValueError('occlusion area must be in (0,1)')
        h, w = out.shape[:2]
        rh = min(h, max(1, int(round(h * np.sqrt(severity)))))
        rw = min(w, max(1, int(round(w * np.sqrt(severity)))))
        y, x = rng.randint(h-rh+1), rng.randint(w-rw+1)
        out[y:y+rh, x:x+rw] = 0
    else:
        raise ValueError('unknown corruption: '+kind)
    return np.clip(out, 0, 255).astype(dtype)

def fixed_degrade(image, condition, frame_id, seed=7):
    kind, severity = CONDITIONS[condition]
    return degrade(image, kind, severity, np.random.RandomState(frame_seed(frame_id, seed)))
