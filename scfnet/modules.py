"""Local/global, morphological/semantic and coordinate feature modules."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class CBL(nn.Sequential):
    def __init__(self, source, target, kernel=3, stride=1):
        super().__init__(nn.Conv2d(source, target, kernel, stride, kernel//2, bias=False),
                         nn.BatchNorm2d(target), nn.LeakyReLU(.1, inplace=False))


class SpatialGate(nn.Module):
    def __init__(self, kernel=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel//2)

    def weights(self, x):
        return self.conv(torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)).sigmoid()

    def forward(self, x):
        return x * self.weights(x)


class AdaptiveSelection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.local_gate, self.global_gate = SpatialGate(), SpatialGate()
        self.channel = nn.Conv1d(1, 1, 5, padding=2, bias=False)
        self.decision = nn.Linear(channels, channels*2)

    def weights(self, local, global_feature):
        descriptor = (local+global_feature).mean((-2, -1))
        descriptor = self.channel(descriptor[:, None]).squeeze(1)
        return self.decision(descriptor).reshape(local.shape[0], 2, local.shape[1]).softmax(1)

    def forward(self, local, global_feature):
        weights = self.weights(local, global_feature)
        return self.local_gate(local)*weights[:, 0, :, None, None] + self.global_gate(global_feature)*weights[:, 1, :, None, None]


class LocalGlobalAware(nn.Module):
    """CNN/Transformer stages with bounded tokens and adaptive selection."""
    def __init__(self, channels, heads=4, token_grid=16):
        super().__init__()
        self.grid = token_grid
        self.stem = nn.Sequential(CBL(channels, channels, 1), CBL(channels, channels))
        self.local = CBL(channels, channels)
        self.position = nn.Parameter(torch.zeros(1, channels, token_grid, token_grid))
        nn.init.trunc_normal_(self.position, std=.02)
        self.transformer = nn.TransformerEncoderLayer(channels, heads, channels*2,
            dropout=0., activation='gelu', batch_first=True, norm_first=True)
        self.selection = AdaptiveSelection(channels)

    def forward(self, x):
        x = self.stem(x)
        h, w = x.shape[-2:]
        pooled = F.adaptive_avg_pool2d(x, (min(h, self.grid), min(w, self.grid)))
        position = F.interpolate(self.position, size=pooled.shape[-2:], mode='bilinear', align_corners=False)
        tokens = self.transformer((pooled+position).flatten(2).transpose(1, 2))
        global_feature = tokens.transpose(1, 2).reshape_as(pooled)
        global_feature = F.interpolate(global_feature, size=(h, w), mode='bilinear', align_corners=False)
        return self.selection(self.local(x), global_feature)


class MultiSpectralAttention(nn.Module):
    """Fixed orthonormal 2D DCT descriptors over channel groups."""
    def __init__(self, channels, size=7):
        super().__init__()
        frequencies = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1)]
        basis = torch.empty(channels, size, size)
        for channel in range(channels):
            u, v = frequencies[channel % len(frequencies)]
            for y in range(size):
                for x in range(size):
                    ay = math.sqrt(1/size) if u == 0 else math.sqrt(2/size)
                    ax = math.sqrt(1/size) if v == 0 else math.sqrt(2/size)
                    basis[channel, y, x] = ay*ax*math.cos(math.pi*u*(y+.5)/size)*math.cos(math.pi*v*(x+.5)/size)
        self.register_buffer('basis', basis)
        self.size = size
        hidden = max(8, channels//4)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels))

    def forward(self, x):
        pooled = F.adaptive_avg_pool2d(x, (self.size, self.size))
        descriptor = (pooled.float()*self.basis.float()).sum((-2, -1))
        return self.mlp(descriptor.to(x.dtype)).sigmoid()[:, :, None, None]


class MorphologicalSemanticAware(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.morph_max = nn.Conv2d(1, 1, 3, padding=1)
        self.morph_avg = nn.Conv2d(1, 1, 3, padding=1)
        self.morph_fuse = nn.Conv2d(2, 1, 3, padding=1)
        self.semantic_proj = nn.Conv2d(channels, channels, 1)
        self.spectral = MultiSpectralAttention(channels)

    def forward(self, x):
        morphological = self.morph_fuse(torch.cat((self.morph_max(x.amax(1, keepdim=True)),
                                                   self.morph_avg(x.mean(1, keepdim=True))), 1)).sigmoid()
        projected = self.semantic_proj(x)
        channel = (projected.mean((-2, -1), keepdim=True) + projected.amax((-2, -1), keepdim=True)).sigmoid()
        # Bounded average resolves Eq. 19's unspecified attention scaling.
        semantic = (channel + self.spectral(x)) * .5
        # Eqs. 20-22 interpreted as residual complementary attention masks.
        return (1-morphological)*x + (1-semantic)*x + x


class PositionEnhancement(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = CBL(channels, channels, 1)
        self.spatial = SpatialGate()

    def forward(self, lower, higher, original):
        up = F.interpolate(higher, size=lower.shape[-2:], mode='nearest')
        tr = self.spatial(self.project(up))
        return lower - lower*tr.sigmoid() + original


class FeatureFusionPyramid(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.lateral = nn.ModuleList([CBL(channels, channels, k) for k in (7, 7, 5, 3)])
        self.deep = nn.Sequential(CBL(channels, channels, 1), CBL(channels, channels, 3))
        self.enhance = nn.ModuleList([PositionEnhancement(channels) for _ in range(4)])
        self.bottom_up = nn.ModuleList([CBL(channels, channels, 3, 2) for _ in range(3)])

    def forward(self, features):
        lateral = [layer(x) for layer, x in zip(self.lateral, features[:4])]+[self.deep(features[4])]
        top = [None]*5
        top[4] = lateral[4]
        for i in range(3, -1, -1):
            top[i] = lateral[i] + F.interpolate(top[i+1], size=lateral[i].shape[-2:], mode='nearest')
        output = []
        for i in range(4):
            p = self.enhance[i](lateral[i], lateral[i+1], top[i])
            if i:
                previous = self.bottom_up[i-1](output[-1])
                p = p + F.interpolate(previous, size=p.shape[-2:], mode='nearest')
            output.append(p)
        return output


class GlobalCoordinateAttention(nn.Module):
    def __init__(self, channels, reduction=32):
        super().__init__()
        hidden = max(8, channels//reduction)
        self.coordinate = CBL(channels, hidden, 1)
        self.height = nn.Conv2d(hidden, channels, 1)
        self.width = nn.Conv2d(hidden, channels, 1)
        self.global_branch = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden), nn.Sigmoid(), nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        h, w = x.shape[-2:]
        axial = torch.cat((x.mean(-1, keepdim=True), x.mean(-2, keepdim=True).transpose(-2, -1)), -2)
        f = self.coordinate(axial)
        fh, fw = f.split((h, w), -2)
        coordinate = x*self.height(fh).sigmoid()*self.width(fw.transpose(-2, -1)).sigmoid()
        return coordinate+self.global_branch(x)
