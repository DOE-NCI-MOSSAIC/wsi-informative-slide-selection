from thumbnail_classifier.model.tunable_resnet import TunableResNet152
from thumbnail_classifier.model.tunable_vit import TunableViT
from thumbnail_classifier.model.tunable_vit_lrp_base import TunableViTLRPBase
from thumbnail_classifier.model.tunable_vit_lrp_large import TunableViTLRPLarge

model_name_2_class = {
    "ResNet152": TunableResNet152,
    "ViT_B_16": TunableViT,
    "ViT_LRP_Base": TunableViTLRPBase, 
    "ViT_LRP_Large": TunableViTLRPLarge
}
