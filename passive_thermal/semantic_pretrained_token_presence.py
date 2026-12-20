"""Use the UNIP-S encoder before SODA supervision to verify scene-level absence."""

from torch import nn

from .comparison_segmentation import ViT
from .semantic_presence_spatial_guard import guarded_inputs
from .semantic_region_presence import apply_regional_guard
from .semantic_region_token_presence import token_regions, token_scene_scores
from .semantic_scene_presence_detector import DOMAIN


def load_encoder(weights):
    encoder = ViT(384, 6, 16, 14, False, False)
    encoder.load_state_dict(weights, strict=True)
    return encoder.eval().requires_grad_(False)


def pretrained_inputs(detector, raw, encoder):
    image, logits, presence, _ = guarded_inputs(detector, raw)
    return image, logits, presence, token_regions(encoder(image))


class SemanticPretrainedTokenPresenceRadFlow(nn.Module):
    def __init__(self, base, calibration):
        super().__init__()
        self.base = base
        self.encoder = load_encoder(calibration["encoder"])
        self.head = nn.ParameterDict({key: nn.Parameter(value, requires_grad=False)
                                      for key, value in calibration["head"].items()})
        self.register_buffer("thresholds", calibration["thresholds"])
        self.register_buffer("active", calibration["active"])

    @property
    def candidate(self):
        return self.base.candidate

    def forward(self, raw, dataset=None):
        if dataset != DOMAIN:
            return self.base(raw, dataset)
        image, logits, presence, tokens = pretrained_inputs(self.base, raw, self.encoder)
        scores = token_scene_scores(tokens, self.head)
        return image, apply_regional_guard(logits, presence, self.base.thresholds, self.base.active, self.base.strength,
                                           scores, self.thresholds, self.active)
