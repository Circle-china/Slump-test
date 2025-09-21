
import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from ultralytics.nn.modules.conv import Conv, DWConv, GhostConv, LightConv, RepConv


class AWSPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

        self.w = nn.Parameter(torch.ones(6, dtype=torch.float32), requires_grad=True)
        self.epsilon = 0.0004

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3=self.m(y2)

        w = self.w
        weight = w / (torch.sum(w, dim=0)+self.epsilon)  # 将权重进行归一化

        out=[weight[0]*x,weight[1]*y1,weight[2]*y2,weight[3]*y3]


        return self.cv2(torch.cat(out, 1))

    # class Concat_BiFPN(nn.Module):
    #     def __init__(self, dimension=1):
    #         super(Concat_BiFPN, self).__init__()
    #         self.d = dimension
    #         self.w = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
    #         self.epsilon = 0.0001
    #
    #     def forward(self, x):
    #         w = self.w
    #         weight = w / (torch.sum(w, dim=0) + self.epsilon)  # 将权重进行归一化
    #         # Fast normalized fusion
    #         x = [weight[0] * x[0], weight[1] * x[1]]
    #         return torch.cat(x, self.d)