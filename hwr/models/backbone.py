"""First layers of an ImageNet-pretrained ResNet-34, changed to take grayscale input."""
import torch
import torchvision
from torch import nn

STAGE_CHANNELS = (64, 128, 256, 512)


def resnet34_features(stages: int, pretrained: bool = True) -> nn.Sequential:
    if not 1 <= stages <= 4:
        raise ValueError(f"stages must be between 1 and 4, got {stages}")
    weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    resnet = torchvision.models.resnet34(weights=weights)
    # A gray image repeated on the three channels gives the same output as one channel
    # convolved with the sum of the RGB filters, so the pretrained filters carry over.
    gray_conv = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        gray_conv.weight.copy_(resnet.conv1.weight.sum(dim=1, keepdim=True))
    residual_stages = [resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4][:stages]
    return nn.Sequential(gray_conv, resnet.bn1, resnet.relu, resnet.maxpool, *residual_stages)


def keep_width(stage: nn.Sequential) -> None:
    block = stage[0]
    block.conv1.stride = (2, 1)
    if block.downsample is not None:
        block.downsample[0].stride = (2, 1)
