"""Shared MiT-B5 representation for the existing RadFlow semantic readout."""

from torch import nn

from .comparison_restoration import ROOT
from .segformer import MixBlock, MiTStage, ThermalSegFormer


MIT_B5 = ROOT / "runs/Comparison-20261208/assets/mit-b5.bin"


class ThermalMiTB5(ThermalSegFormer):
    def __init__(self):
        nn.Module.__init__(self)
        self.classes = 1
        self.variant = "raw"
        widths = (64, 128, 320, 512)
        depths = (3, 6, 40, 3)
        used = 0
        self.stages = nn.ModuleList()
        for index, (incoming, width, heads, reduction, count) in enumerate(
                zip((1, *widths[:-1]), widths, (1, 2, 5, 8), (8, 4, 2, 1), depths, strict=True)):
            stage = MiTStage(index, incoming, width, heads, reduction)
            stage.blocks = nn.ModuleList(
                MixBlock(width, heads, reduction, .1 * (used + block) / (sum(depths) - 1))
                for block in range(count))
            used += count
            self.stages.append(stage)
        self.projections = nn.ModuleList(nn.Conv2d(width, 256, 1) for width in widths)
        self.fuse = nn.Sequential(nn.Conv2d(1024, 256, 1, bias=False), nn.BatchNorm2d(256),
                                  nn.ReLU(), nn.Dropout2d(0.1))
        self.head = nn.Identity()


def replace_semantic_encoder(candidate, class_counts, *, pretrained):
    encoder = ThermalMiTB5()
    if pretrained:
        encoder.load_imagenet_encoder(MIT_B5)
    candidate.backbone = encoder
    candidate.heads = nn.ModuleDict({name: nn.Conv2d(256, count, 1) for name, count in class_counts.items()})
