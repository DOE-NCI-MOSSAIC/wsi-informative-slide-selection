import torch
from torch import nn
from torchvision.models import resnet152, ResNet152_Weights
from torchvision.models import vit_b_16, ViT_B_16_Weights


class TunableResNet152(nn.Module):
    def __init__(self, num_out_features: int):
        super(TunableResNet152, self).__init__()
        """self.resnet = torch.hub.load(
            "pytorch/vision:v0.10.0", "resnet152", pretrained=True
        )"""
        self.resnet = resnet152(weights=ResNet152_Weights.DEFAULT)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_out_features)

    def forward(self, x):
        return self.resnet(x)
