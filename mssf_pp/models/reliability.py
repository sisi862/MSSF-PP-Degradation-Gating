"""Per-voxel fusion UPDATE scaling; never a calibrated probability."""
import math
import torch
from torch import nn
from mmengine.model import BaseModule

class FusionUpdateGate(BaseModule):
    def __init__(self, channels=64, hidden=64, num_heads=8):
        super().__init__(init_cfg=None)
        self.num_heads = num_heads
        self.radar_norm = nn.LayerNorm(channels)
        self.update_norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(2*channels+3, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.collect_diagnostics = False
        self.last_diagnostics = None
        self.reset_identity()

    def reset_identity(self):
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def init_weights(self):
        # Called after the parent's Kaiming initialization by MMEngine.
        super().init_weights()
        self.reset_identity()

    def forward(self, radar, update, centroids, sample_locs, sample_weights, point_range):
        if not len(update):
            return update
        n = update.shape[0]
        weights = sample_weights.squeeze(-1).reshape(n, self.num_heads, -1).float()
        probability = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        entropy = -(probability * probability.clamp_min(1e-8).log()).sum(-1)
        entropy = entropy.mean(-1, keepdim=True) / math.log(max(weights.shape[-1], 2))
        valid = torch.isfinite(sample_locs).all(-1) & (sample_locs >= 0).all(-1) & (sample_locs <= 1).all(-1)
        valid_ratio = valid.float().mean(-1, keepdim=True)
        xyz = centroids[:, 1:4]
        max_distance = math.sqrt(sum(max(abs(point_range[i]), abs(point_range[i+3]))**2 for i in range(3)))
        distance = torch.linalg.norm(xyz.float(), dim=-1, keepdim=True) / max(max_distance, 1.)
        scalars = torch.cat([distance.clamp(0, 2), entropy, valid_ratio], -1).to(update.dtype)
        inputs = torch.cat([self.radar_norm(radar), self.update_norm(update), scalars], -1)
        gate = 2. * torch.sigmoid(self.mlp(inputs))
        if self.collect_diagnostics:
            self.last_diagnostics = {
                'centroids': centroids.detach().cpu().tolist(),
                'strength': gate.detach().flatten().cpu().tolist(),
                'meaning': 'fusion update strength in (0,2), not calibrated reliability'}
        return gate * update
