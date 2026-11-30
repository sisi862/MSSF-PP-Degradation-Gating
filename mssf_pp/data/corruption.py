from pathlib import Path
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS
from mssf_pp.corruptions import CONDITIONS, degrade, fixed_degrade

@TRANSFORMS.register_module()
class CourseImageDegradation(BaseTransform):
    def __init__(self, training=False, condition='clean', seed=7):
        if condition not in CONDITIONS: raise ValueError(condition)
        self.training, self.condition, self.seed = training, condition, seed
        self.rng = None

    def transform(self, results):
        if self.training:
            if self.rng is None:
                # Copy worker-seeded RNG state; don't perturb geometric augmentation RNG.
                self.rng = np.random.RandomState()
                self.rng.set_state(np.random.get_state())
            if self.rng.rand() < .5:
                return results
            kind = ['dark', 'blur', 'occlusion'][self.rng.randint(3)]
            severity = (self.rng.uniform(.3,.7) if kind=='dark' else
                        self.rng.choice([5,9,13]) if kind=='blur' else self.rng.uniform(.1,.25))
            results['img'] = degrade(results['img'], kind, severity, self.rng)
        elif self.condition != 'clean':
            frame = Path(results.get('img_path', str(results.get('sample_idx', 0)))).stem
            results['img'] = fixed_degrade(results['img'], self.condition, frame, self.seed)
        return results
