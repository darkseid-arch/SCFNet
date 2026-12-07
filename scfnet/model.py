"""SCFNet shared ResNet50 backbone, feature pyramid and dense box head."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .modules import CBL, LocalGlobalAware, MorphologicalSemanticAware, FeatureFusionPyramid, GlobalCoordinateAttention


@dataclass
class ModelConfig:
    num_classes: int = 7
    backbone: str = 'resnet50'
    feature_dim: int = 128
    gcat_dim: int = 2048
    token_grid: int = 16
    attention_heads: int = 4
    anchor_sizes: tuple = (12., 24., 48., 96.)
    anchor_ratios: tuple = (.5, 1., 2.)
    freeze_bn: bool = True
    imagenet_normalize: bool = True
    use_lga: bool = True
    use_msf: bool = True
    use_ffp: bool = True
    use_gcat: bool = True


class Backbone(nn.Module):
    def __init__(self, kind, channels):
        super().__init__()
        self.kind = kind
        if kind == 'resnet50':
            from torchvision.models import resnet50
            self.net = resnet50(weights=None)
            self.net.fc = nn.Identity()
            widths = (64, 256, 512, 1024, 2048)
        elif kind == 'compact':
            widths = (16, 24, 32, 48, 64)
            stages, previous = [], 3
            for width in widths:
                stages.append(nn.Sequential(CBL(previous, width, 3, 2), CBL(width, width, 3)))
                previous = width
            self.net = nn.ModuleList(stages)
        else:
            raise ValueError('backbone must be resnet50 or compact')
        self.project = nn.ModuleList([CBL(width, channels, 1) for width in widths])

    def forward(self, x):
        features = []
        if self.kind == 'compact':
            for stage in self.net:
                x = stage(x)
                features.append(x)
        else:
            r = self.net
            x = r.relu(r.bn1(r.conv1(x)))
            features.append(x)
            x = r.maxpool(x)
            for stage in (r.layer1, r.layer2, r.layer3, r.layer4):
                x = stage(x)
                features.append(x)
        return [project(x) for project, x in zip(self.project, features)]


class SCFNet(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config if isinstance(config, ModelConfig) else ModelConfig(**(config or {}))
        c = self.config
        if c.num_classes < 1 or c.feature_dim < 8 or c.attention_heads < 1 or c.feature_dim % c.attention_heads:
            raise ValueError('Invalid classes, feature dimension or attention heads')
        if len(c.anchor_sizes) != 4 or min(c.anchor_sizes) <= 0 or not c.anchor_ratios or min(c.anchor_ratios) <= 0:
            raise ValueError('Use four positive anchor sizes and positive ratios')
        if c.gcat_dim < 8 or c.token_grid < 1:
            raise ValueError('Invalid G-CAT dimension or token grid')
        d = c.feature_dim
        self.backbone = Backbone(c.backbone, d)
        self.lga = nn.ModuleList([LocalGlobalAware(d, c.attention_heads, c.token_grid) for _ in range(4)])
        self.stage_links = nn.ModuleList([CBL(d, d, 3, 2) for _ in range(3)])
        self.msf = nn.ModuleList([MorphologicalSemanticAware(d) for _ in range(2)])
        self.deep_head = nn.Sequential(CBL(d, d, 1), CBL(d, d, 3), CBL(d, d, 1), CBL(d, d, 3))
        self.ffp = FeatureFusionPyramid(d)
        self.global_project = CBL(d*4, c.gcat_dim, 1)
        self.gcat = GlobalCoordinateAttention(c.gcat_dim)
        self.global_return = CBL(c.gcat_dim, d, 1)
        a = len(c.anchor_ratios)
        self.box_tower = nn.Sequential(CBL(d, d), CBL(d, d))
        self.class_tower = nn.Sequential(CBL(d, d), CBL(d, d))
        self.box = nn.Conv2d(d, a*4, 1)
        self.objectness = nn.Conv2d(d, a, 1)
        self.classifier = nn.Conv2d(d, a*c.num_classes, 1)
        nn.init.constant_(self.objectness.bias, -math.log(99))
        nn.init.constant_(self.classifier.bias, -math.log(99))
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze_bn:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError('Expected BCHW images with three bands and sides >=32')
        x = (image-self.mean)/self.std if self.config.imagenet_normalize else image
        raw = self.backbone(x)
        aware = []
        for i in range(4):
            current = raw[i]
            if i:
                link = self.stage_links[i-1](aware[-1])
                current = current+F.interpolate(link, size=current.shape[-2:], mode='nearest')
            aware.append(self.lga[i](current) if self.config.use_lga else current)
        if self.config.use_msf:
            aware[2], aware[3] = self.msf[0](aware[2]), self.msf[1](aware[3])
        aware.append(self.deep_head(raw[4]))
        pyramid = self.ffp(aware) if self.config.use_ffp else aware[:4]
        if self.config.use_gcat:
            pooled = torch.cat([F.adaptive_avg_pool2d(p, (8, 8)) for p in pyramid], 1)
            context = self.global_return(self.gcat(self.global_project(pooled)))
            pyramid = [p+F.interpolate(context, size=p.shape[-2:], mode='bilinear', align_corners=False) for p in pyramid]
        maps = []
        for feature in pyramid:
            reg, cls = self.box_tower(feature), self.class_tower(feature)
            maps.append({'box': self.box(reg), 'objectness': self.objectness(reg), 'classes': self.classifier(cls)})
        return {'levels': maps, 'image_shape': image.shape[-2:]}
