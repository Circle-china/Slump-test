import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv, DWConv, GhostConv, LightConv, RepConv
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleContextAwareChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(MultiScaleContextAwareChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 多尺度卷积
        self.conv1_1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1)
        self.conv3_1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=3, padding=1)
        self.conv5_1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=5, padding=2)

        self.fc = nn.Sequential(
            nn.Conv2d(in_channels // reduction * 3, in_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = self.avg_pool(x)
        max_out = self.max_pool(x)

        # 多尺度卷积
        conv1_avg = self.conv1_1(avg_out)
        conv3_avg = self.conv3_1(avg_out)
        conv5_avg = self.conv5_1(avg_out)

        conv1_max = self.conv1_1(max_out)
        conv3_max = self.conv3_1(max_out)
        conv5_max = self.conv5_1(max_out)

        avg_feat = torch.cat([conv1_avg, conv3_avg, conv5_avg], dim=1)
        max_feat = torch.cat([conv1_max, conv3_max, conv5_max], dim=1)

        out = avg_feat + max_feat
        out = self.fc(out)
        return x * out


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class MSCA_SFAM(nn.Module):
    def __init__(self, in_channels):
        super(MSCA_SFAM, self).__init__()
        self.channel_att = MultiScaleContextAwareChannelAttention(in_channels)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = self.channel_att(x)
        x = x * self.spatial_att(x)
        return x


class MSCA_SFAM_Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.se = MSCA_SFAM(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.se(self.cv2(self.cv1(x))) if self.add else self.se(self.cv2(self.cv1(x)))


class C2f_MSCA_SFAM_AW(nn.Module):
    def __init__(self, c1, c2, shortcut=False, g=1, n=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(MSCA_SFAM_Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.w = nn.Parameter(torch.ones(2 + n, dtype=torch.float32), requires_grad=True)
        self.epsilon = 0.0001

    def forward(self, x):
        w = self.w
        weight = w / (torch.sum(w, dim=0) + self.epsilon)  # 将权重进行归一化
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        weighted_y = [weight[i] * y[i] for i in range(len(y))]
        return self.cv2(torch.cat(weighted_y, 1))

    def forward_split(self, x):
        w = self.w
        weight = w / (torch.sum(w, dim=0) + self.epsilon)  # 将权重进行归一化
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        weighted_y = [weight[i] * y[i] for i in range(len(y))]
        return self.cv2(torch.cat(weighted_y, 1))


class C2f_MSCA_SFAM(nn.Module):
    def __init__(self, c1, c2, shortcut=False, g=1, n=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            MSCA_SFAM_Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

