"""End-to-end Part 1 GRPong Policy: VisionEncoder -> CausalBackbone -> Action Head."""

import torch
import torch.nn as nn

from grpong.game import NUM_ACTIONS
from grpong.modules.backbone import CausalBackbone, KVCache
from grpong.modules.vision import VisionEncoder


class GRPongPolicy(nn.Module):
    """Sensory-only visuomotor policy mapping raw (B, T, 3, 64, 64) frames -> (B, T, 3) logits."""

    def __init__(self, vision: VisionEncoder, backbone: CausalBackbone) -> None:
        super().__init__()
        assert vision.d_model == backbone.d_model, (
            f"vision.d_model ({vision.d_model}) != backbone.d_model ({backbone.d_model})"
        )
        self.vision = vision
        self.backbone = backbone
        self.action_head = nn.Linear(backbone.d_model, NUM_ACTIONS)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        z = self.vision(frames)
        h = self.backbone(z)
        return self.action_head(h)

    def init_cache(self, batch_size: int, device: torch.device) -> KVCache:
        return self.backbone.init_cache(batch_size, device)

    def step(self, frame_t: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Single-frame streaming step: (B, 3, 64, 64) -> (B, 3) action logits."""
        z_t = self.vision.encode_frames(frame_t)
        h_t = self.backbone.step(z_t, cache)
        return self.action_head(h_t)
