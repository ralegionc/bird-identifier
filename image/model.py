"""Transfer-learning model for bird image classification."""
import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes: int, backbone: str = "resnet50",
                pretrained: bool = True) -> nn.Module:
    """Return a torchvision backbone with a fresh classification head.

    Supported backbones: resnet50, efficientnet_b0.
    """
    if backbone == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet50(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Linear(in_features, num_classes)
    elif backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        in_features = net.classifier[1].in_features
        net.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return net


def set_backbone_trainable(model: nn.Module, trainable: bool,
                           backbone: str = "resnet50") -> None:
    """Freeze or unfreeze everything except the classification head."""
    for p in model.parameters():
        p.requires_grad = trainable
    # Always keep the head trainable.
    if backbone == "resnet50":
        head = model.fc
    else:
        head = model.classifier
    for p in head.parameters():
        p.requires_grad = True


def get_target_layer(model: nn.Module, backbone: str = "resnet50") -> nn.Module:
    """Return the last conv layer used as the Grad-CAM target."""
    if backbone == "resnet50":
        return model.layer4[-1]
    return model.features[-1]


def load_checkpoint(path, device: str = "cpu"):
    """Load a saved checkpoint dict: {state_dict, classes, backbone}."""
    ckpt = torch.load(path, map_location=device)
    model = build_model(len(ckpt["classes"]), ckpt["backbone"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["classes"], ckpt["backbone"]
