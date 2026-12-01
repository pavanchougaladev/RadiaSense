"""Experimental AIMR-MediTell-inspired attention-gated Mask R-CNN scaffold.

This is a trainable architecture scaffold, not a pretrained lesion/tumor model.
Torchvision version compatibility can vary; verify locally before training.
"""
import torch
from torch import nn

class ChannelSpatialGate(nn.Module):
    """Lightweight channel + spatial attention gate over a feature tensor."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid=max(channels//reduction,8)
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(channels,mid,1),
                                   nn.ReLU(inplace=True),nn.Conv2d(mid,channels,1),nn.Sigmoid())
        self.spatial=nn.Sequential(nn.Conv2d(channels,1,kernel_size=7,padding=3),nn.Sigmoid())
    def forward(self,x):
        return x*self.channel(x)*self.spatial(x)

class AttentionFPN(nn.Module):
    """Wrap a torchvision FPN backbone and apply attention gates to each feature level."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone=backbone
        self.out_channels=backbone.out_channels
        self.gates=nn.ModuleDict({str(i):ChannelSpatialGate(self.out_channels) for i in range(5)})
    def forward(self,x):
        feats=self.backbone(x)
        return {k:self.gates[str(i)](v) for i,(k,v) in enumerate(feats.items())}

def build_aimr_maskrcnn(num_classes=2, pretrained_backbone=True):
    """Build model; num_classes includes background. Train on annotated masks."""
    from torchvision.models.detection import MaskRCNN
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    backbone=resnet_fpn_backbone("resnet50",weights="DEFAULT" if pretrained_backbone else None)
    backbone=AttentionFPN(backbone)
    model=MaskRCNN(backbone,num_classes=num_classes)
    return model

def training_notes():
    return {"requirements":["instance masks","patient-level train/validation/test split",
      "augmentations suitable for modality","monitor detection and mask metrics"],
      "metrics":["IoU","Dice","precision","recall","AP"],
      "warning":"No weights for tumor detection are supplied. Random heads require training."}
