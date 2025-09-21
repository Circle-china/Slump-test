import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv, DWConv, GhostConv, LightConv, RepConv
import torch
import torch.nn as nn




class MultiBranchSpatialChannelCoordinateAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(MultiBranchSpatialChannelCoordinateAttention, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction

        # 分支 1：侧重于水平方向的坐标注意力
        self.pool_h_1 = nn.AdaptiveAvgPool2d((None, 1))
        self.conv_h_1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        # 分支 2：侧重于垂直方向的坐标注意力
        self.pool_w_2 = nn.AdaptiveAvgPool2d((1, None))
        self.conv_w_2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        # 分支 3：通道注意力
        self.avg_pool_3 = nn.AdaptiveAvgPool2d(1)
        self.fc_3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # 动态融合层
        self.dynamic_fusion = nn.Sequential(
            nn.Conv2d(in_channels * 3, 3, kernel_size=1, stride=1, padding=0),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        identity = x
        b, c, h, w = x.size()

        # 分支 1 处理
        x_h_1 = self.pool_h_1(x)
        attn_h_1 = self.conv_h_1(x_h_1)
        attn_h_1 = attn_h_1.expand(-1, -1, h, w)

        # 分支 2 处理
        x_w_2 = self.pool_w_2(x).permute(0, 1, 3, 2)
        attn_w_2 = self.conv_w_2(x_w_2)
        attn_w_2 = attn_w_2.permute(0, 1, 3, 2).expand(-1, -1, h, w)

        # 分支 3 处理
        y_3 = self.avg_pool_3(x)
        attn_c_3 = self.fc_3(y_3)
        attn_c_3 = attn_c_3.expand(-1, -1, h, w)

        # 动态融合
        all_attn = torch.cat([attn_h_1, attn_w_2, attn_c_3], dim=1)
        fusion_weights = self.dynamic_fusion(all_attn)
        attn_h_1_weighted = attn_h_1 * fusion_weights[:, 0:1, :, :]
        attn_w_2_weighted = attn_w_2 * fusion_weights[:, 1:2, :, :]
        attn_c_3_weighted = attn_c_3 * fusion_weights[:, 2:3, :, :]

        final_attn = attn_h_1_weighted + attn_w_2_weighted + attn_c_3_weighted
        out = identity * final_attn
        return out

class MSCA_Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.se = MultiBranchSpatialChannelCoordinateAttention(c2, 32)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.se(self.cv2(self.cv1(x))) if self.add else self.se(self.cv2(self.cv1(x)))


class C2f_MSCA_AW(nn.Module):
    def __init__(self, c1, c2, shortcut = False, g = 1, n = 1, e = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(MSCA_Bottleneck(self.c, self.c, shortcut, g, k=((3,3),(3,3)), e = 1.0) for _ in range(n))
        self.w = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        self.epsilon = 0.0001

    def forward(self, x):
        w = self.w
        weight = w / (torch.sum(w, dim=0) + self.epsilon)  # 将权重进行归一化
        y = list(self.cv1(x).chunk(2,1))
        y.extend(m(y[-1]) for m in self.m)
        y = [weight[0] * y[0], weight[1] * y[1]]
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        w = self.w
        weight = w / (torch.sum(w, dim=0) + self.epsilon)  # 将权重进行归一化
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y=[weight[0]*y[0],weight[1]*y[1]]
        return self.cv2(torch.cat(y, 1))


class C2f_MSCA(nn.Module):
    def __init__(self, c1, c2, shortcut=False, g=1, n=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            MSCA_Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

