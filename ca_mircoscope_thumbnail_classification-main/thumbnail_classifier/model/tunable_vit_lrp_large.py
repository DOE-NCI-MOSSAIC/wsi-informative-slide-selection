from torch import nn
#from torchvision.models import vit_b_16, ViT_B_16_Weights

from baselines.ViT.ViT_LRP import vit_base_patch16_224 as vit_LRP_base
from baselines.ViT.ViT_LRP import vit_large_patch16_224 as vit_LRP_large


class TunableViTLRPLarge(nn.Module):
    def __init__(self, num_out_features: int):
        super(TunableViTLRPLarge, self).__init__()
        self.vit = vit_LRP_large(pretrained=1)
        self.vit.head = nn.Linear(
            self.vit.head.in_features, num_out_features
        )

    def forward(self, x):
        return self.vit(x)
