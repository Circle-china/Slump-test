import math

import numpy as np
import torch
import torch.nn as nn
import einops
from timm.models.layers import trunc_normal_
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv, DWConv, GhostConv, LightConv, RepConv



class BiFormer_ROI(nn.Module):
    """BiFormer with Region-of-Interest (ROI) 双向注意力机制"""
    def __init__(self, in_channels, num_heads=8, reduction_ratio=4):
        super(BiFormer_ROI, self).__init__()
        self.num_heads = num_heads
        self.reduction_ratio = reduction_ratio
        self.scale = (in_channels // num_heads) ** -0.5

        # 通道压缩和扩展
        self.qkv = nn.Conv2d(in_channels, in_channels * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        # ROI 相关的空间注意力
        self.roi_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(x).chunk(3, dim=1)  # 拆分为 Q, K, V
        q, k, v = map(lambda t: t.reshape(B, self.num_heads, C // self.num_heads, H * W), qkv)

        # 双向注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        # ROI 增强
        roi = self.roi_pool(x).view(B, C, 1, 1)
        out = (attn @ v).reshape(B, C, H, W) * roi
        out = self.proj(out)
        return out + x  # 残差连接


class ROI_Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.se = BiFormer_ROI(c2, 8)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.se(self.cv2(self.cv1(x))) if self.add else self.se(self.cv2(self.cv1(x)))


class C2f_Biformer_roi(nn.Module):
    def __init__(self, c1, c2, shortcut = False, g = 1, n = 1, e = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(ROI_Bottleneck(self.c, self.c, shortcut, g, k=((3,3),(3,3)), e = 1.0) for _ in range(n))


    def forward(self, x):
        y = list(self.cv1(x).chunk(2,1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))



