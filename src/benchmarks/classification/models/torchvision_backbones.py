"""Single-head 224x224 classification backbones wrapped from `torchvision.models`.

Designed for Domain-Incremental Learning benchmarks (such as CLEAR-100) where all
domains share a single classification head and directly emit `(B, num_classes)` logits.
"""

from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models

from src.utils.registry import MODEL_REGISTRY


def _choose_gn_groups(num_channels: int, max_groups: int) -> int:
    groups = min(int(max_groups), int(num_channels))
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return max(1, groups)


def _replace_bn_with_gn(module: nn.Module, max_groups: int = 32) -> None:
    """Recursively replace all `BatchNorm2d` layers with `GroupNorm`."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            num_groups = _choose_gn_groups(child.num_features, max_groups)
            gn = nn.GroupNorm(
                num_groups=num_groups,
                num_channels=child.num_features,
                eps=child.eps,
                affine=child.affine,
            )
            if child.affine:
                with torch.no_grad():
                    gn.weight.copy_(child.weight)
                    gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            _replace_bn_with_gn(child, max_groups=max_groups)


def _load_pretrained_file(model: nn.Module, pretrained_path: str) -> None:
    """Load local checkpoint weights into `model` ignoring mismatched head shapes."""
    ckpt = torch.load(pretrained_path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        elif "model" in ckpt:
            ckpt = ckpt["model"]

    model_state = model.state_dict()
    filtered = {}
    for k, v in ckpt.items():
        clean_k = k[7:] if k.startswith("module.") else k
        if clean_k in model_state and model_state[clean_k].shape == v.shape:
            filtered[clean_k] = v
    model.load_state_dict(filtered, strict=False)


def _make_head(in_features: int, num_classes: int, drop_fc: float) -> nn.Module:
    linear = nn.Linear(in_features, int(num_classes))
    if drop_fc > 0.0:
        return nn.Sequential(nn.Dropout(float(drop_fc)), linear)
    return linear


def _freeze_except_head(model: nn.Module, head_prefix: str) -> None:
    for name, param in model.named_parameters():
        if not name.startswith(head_prefix):
            param.requires_grad = False


@MODEL_REGISTRY.register("resnet18", "tv_resnet18")
def build_resnet18(
    num_classes: int = 100,
    pretrained: bool = False,
    pretrained_path: Optional[str] = None,
    replace_bn_with_gn: bool = False,
    gn_groups: int = 32,
    drop_fc: float = 0.0,
    freeze_backbone: bool = False,
    **kwargs,
) -> nn.Module:
    """Single-head ResNet-18 for 224x224 visual classification."""
    weights = tv_models.ResNet18_Weights.DEFAULT if (pretrained and not pretrained_path) else None
    model = tv_models.resnet18(weights=weights)
    model.fc = _make_head(model.fc.in_features, num_classes, drop_fc)
    if replace_bn_with_gn:
        _replace_bn_with_gn(model, max_groups=gn_groups)
    if pretrained_path:
        _load_pretrained_file(model, pretrained_path)
    if freeze_backbone:
        _freeze_except_head(model, "fc.")
    return model


@MODEL_REGISTRY.register("resnet50", "tv_resnet50")
def build_resnet50(
    num_classes: int = 100,
    pretrained: bool = False,
    pretrained_path: Optional[str] = None,
    replace_bn_with_gn: bool = False,
    gn_groups: int = 32,
    drop_fc: float = 0.0,
    freeze_backbone: bool = False,
    **kwargs,
) -> nn.Module:
    """Single-head ResNet-50 for 224x224 visual classification."""
    weights = tv_models.ResNet50_Weights.DEFAULT if (pretrained and not pretrained_path) else None
    model = tv_models.resnet50(weights=weights)
    model.fc = _make_head(model.fc.in_features, num_classes, drop_fc)
    if replace_bn_with_gn:
        _replace_bn_with_gn(model, max_groups=gn_groups)
    if pretrained_path:
        _load_pretrained_file(model, pretrained_path)
    if freeze_backbone:
        _freeze_except_head(model, "fc.")
    return model


@MODEL_REGISTRY.register("convnext_tiny", "tv_convnext_tiny")
def build_convnext_tiny(
    num_classes: int = 100,
    pretrained: bool = False,
    pretrained_path: Optional[str] = None,
    drop_fc: float = 0.0,
    freeze_backbone: bool = False,
    **kwargs,
) -> nn.Module:
    """Single-head ConvNeXt-Tiny for 224x224 visual classification."""
    weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if (pretrained and not pretrained_path) else None
    model = tv_models.convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = _make_head(in_features, num_classes, drop_fc)
    if pretrained_path:
        _load_pretrained_file(model, pretrained_path)
    if freeze_backbone:
        _freeze_except_head(model, "classifier.")
    return model
