from torch import nn
from torchvision.models import vit_b_16, ViT_B_16_Weights


class TunableViT(nn.Module):
    def __init__(self, num_out_features: int):
        super(TunableViT, self).__init__()
        self.vit = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
        self.vit.heads.head = nn.Linear(
            self.vit.heads.head.in_features, num_out_features
        )

    def forward(self, x):
        return self.vit(x)
