"""CNN for bird-audio classification from log-mel spectrograms.

Reuses a torchvision ResNet18 adapted to single-channel spectrogram input --
a strong, well-understood baseline for audio tagging.
"""
import torch
import torch.nn as nn
from torchvision import models


def build_audio_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    # Adapt first conv from 3-channel to 1-channel input.
    old = net.conv1
    net.conv1 = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                          stride=old.stride, padding=old.padding, bias=False)
    if pretrained:
        # Seed the new conv with the mean of the pretrained RGB filters.
        with torch.no_grad():
            net.conv1.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def load_audio_checkpoint(path, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device)
    model = build_audio_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["classes"]
