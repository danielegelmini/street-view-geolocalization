import torch.nn as nn
import timm
from torchvision.models import resnet50, ResNet50_Weights

from .cbam import CBAM


def build_backbone(name: str, pretrained: bool = True) -> tuple[nn.Module, int]:
    """Return a backbone producing a [B, C, H, W] feature map, and its C."""
    if name == "resnet50":
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        return nn.Sequential(*list(resnet.children())[:-2]), 2048
    if name == "inceptionv4":
        backbone = timm.create_model(
            "inception_v4", pretrained=pretrained, features_only=True, out_indices=(4,)
        )
        return backbone, 1536
    raise ValueError(f"Unsupported backbone: {name}")


class MultiHeadClassifier(nn.Module):
    """Frozen backbone, optional CBAM, and one linear head per partitioning level."""

    def __init__(
        self,
        backbone: nn.Module,
        feat_dim: int,
        head_dims: list[int],
        dropout: float = 0.0,
        coarse_level_idx: tuple[int, ...] = (0,),
        use_cbam: bool = False,
        cbam_reduction: int = 16,
    ):
        super().__init__()
        
        self.backbone = backbone
        self.use_cbam = use_cbam

        if use_cbam:
            self.cbam = CBAM(feat_dim, cbam_reduction)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        self.heads = nn.ModuleList(
            [nn.Linear(feat_dim, c) for c in head_dims]
        )
        self.coarse_level_idx = coarse_level_idx

        self.freeze_backbone()

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        # requires_grad=False does not stop BatchNorm from updating its running
        # statistics: a frozen backbone also has to stay in eval mode.
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        feats = self.backbone(x)

        # timm features_only returns a list
        if isinstance(feats, (list, tuple)):
            feats = feats[0]

        # feats: [B, C, H, W]
        if self.use_cbam:
            feats = self.cbam(feats)

        feats = self.pool(feats).flatten(1)

        if self.dropout is not None:
            feats = self.dropout(feats)

        logits = [head(feats) for head in self.heads]
        return logits

    def get_coarse_level_logits(self, x):
        logits = self.forward(x)
        # heads are created in the order of coarse_level_idx
        return logits

    def get_head_dims(self):
        return [head.out_features for head in self.heads]
