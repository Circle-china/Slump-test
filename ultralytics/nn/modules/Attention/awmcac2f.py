
import torch.nn as nn

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv, DWConv, GhostConv, LightConv, RepConv
import math

# class CustomBackbone(nn.Module):
#     def __init__(self):
#         super(CustomBackbone, self).__init__()
#         # 假设这是YOLOv8主干网络的一部分
#         self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
#         self.mca = MCA(64)
#         # 后续网络层
#         self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
#
#     def forward(self, x):
#         x = self.conv1(x)
#         x = self.mca(x)
#         x = self.conv2(x)
#         return x

#
#
# class MCA(nn.Module):
#     def __init__(self, in_channels, reduction=16):
#         super(MCA, self).__init__()
#         # 不同尺度的卷积分支
#         self.conv1x1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1)
#         self.conv3x3 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1)
#
#         # 注意力机制
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.fc = nn.Sequential(
#             nn.Linear(in_channels, in_channels // reduction, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(in_channels // reduction, in_channels, bias=False),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         # 多尺度卷积
#         branch1 = self.conv1x1(x)
#         branch2 = self.conv3x3(x)
#         out = torch.cat([branch1, branch2], dim=1)
#
#         # 注意力机制
#         b, c, _, _ = out.size()
#         y = self.avg_pool(out).view(b, c)
#         y = self.fc(y).view(b, c, 1, 1)
#         out = out * y.expand_as(out)
#
#         return out


class StdPool(nn.Module):
    def __init__(self):
        super(StdPool, self).__init__()
    def forward(self, x):
        b, c, _, _ = x.size()
        std = x.view(b, c, -1).std(dim=2, keepdim=True)
        std = std.reshape(b, c, 1, 1)
        return std
class MCAGate(nn.Module):
    def __init__(self, k_size, pool_types=['avg', 'std']):
        """Constructs a MCAGate module.
        Args:
            k_size: kernel size
            pool_types: pooling type. 'avg': average pooling, 'max': max pooling, 'std': standard deviation pooling.
        """
        super(MCAGate, self).__init__()
        self.pools = nn.ModuleList([])
        for pool_type in pool_types:
            if pool_type == 'avg':
                self.pools.append(nn.AdaptiveAvgPool2d(1))
            elif pool_type == 'max':
                self.pools.append(nn.AdaptiveMaxPool2d(1))
            elif pool_type == 'std':
                self.pools.append(StdPool())
            else:
                raise NotImplementedError
        self.conv = nn.Conv2d(1, 1, kernel_size=(1, k_size), stride=1, padding=(0, (k_size - 1) // 2), bias=False)
        self.sigmoid = nn.Sigmoid()
        self.weight = nn.Parameter(torch.rand(2))
    def forward(self, x):
        feats = [pool(x) for pool in self.pools]
        if len(feats) == 1:
            out = feats[0]
        elif len(feats) == 2:
            weight = torch.sigmoid(self.weight)
            out = 1 / 2 * (feats[0] + feats[1]) + weight[0] * feats[0] + weight[1] * feats[1]
        else:
            assert False, "Feature Extraction Exception!"
        out = out.permute(0, 3, 2, 1).contiguous()
        out = self.conv(out)
        out = out.permute(0, 3, 2, 1).contiguous()
        out = self.sigmoid(out)
        out = out.expand_as(x)
        return x * out


class MCALayer(nn.Module):
    def __init__(self, inp, reduction=16):
        """Constructs a MCA module."""
        super(MCALayer, self).__init__()

        # 计算三个方向的卷积核大小 (根据通道数动态调整)
        lambd = 1.5
        gamma = 1
        temp = round(abs((math.log2(inp) - gamma) / lambd))
        k_size = temp if temp % 2 else temp - 1  # 确保k为奇数

        # 三个方向的注意力分支
        self.h_branch = MCAGate(k_size)  # 高度方向
        self.w_branch = MCAGate(k_size)  # 宽度方向
        self.c_branch = MCAGate(k_size)  # 通道方向

    def forward(self, x):
        b, c, h, w = x.size()

        # 1. 高度方向处理: [B,C,H,W] -> [B,H,C,W]
        x_h = x.permute(0, 2, 1, 3).contiguous()
        x_h = self.h_branch(x_h)
        x_h = x_h.permute(0, 2, 1, 3).contiguous()

        # 2. 宽度方向处理: [B,C,H,W] -> [B,W,C,H]
        x_w = x.permute(0, 3, 1, 2).contiguous()
        x_w = self.w_branch(x_w)
        x_w = x_w.permute(0, 2, 3, 1).contiguous()

        # 3. 通道方向处理: [B,C,H,W]
        x_c = self.c_branch(x)

        # 4. 三个方向结果平均融合
        x_out = (x_h + x_w + x_c) / 3.0

        return x_out





class MCA_Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.se = MCALayer(32)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.se(self.cv2(self.cv1(x))) if self.add else self.se(self.cv2(self.cv1(x)))


class C2f_MCA_AW(nn.Module):
    def __init__(self, c1, c2, shortcut = False, g = 1, n = 1, e = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(MCA_Bottleneck(self.c, self.c, shortcut, g, k=((3,3),(3,3)), e = 1.0) for _ in range(n))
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


class C2f_MCA(nn.Module):
    def __init__(self, c1, c2, shortcut=False, g=1, n=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            MCA_Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


#
#
#
# import torch
# import torch.nn as nn
# import math
#
#
# class StdPool(nn.Module):
#     def forward(self, x):
#         # 处理非连续张量，先转为连续
#         x = x.contiguous()
#         # 使用reshape进行安全的形状变换
#         b, c, h, w = x.size()
#         std = x.reshape(b, c, -1).std(dim=2, keepdim=True)  # 展平H和W维度
#         return std.reshape(b, c, 1, 1)  # 恢复为(B, C, 1, 1)
#
# class MCAGate(nn.Module):
#     def __init__(self, k_size, pool_types=['avg', 'std']):
#         """Constructs a MCAGate module.
#         Args:
#             k_size: kernel size
#             pool_types: pooling type. 'avg': average pooling, 'max': max pooling, 'std': standard deviation pooling.
#         """
#         super(MCAGate, self).__init__()
#         self.pools = nn.ModuleList([])
#         for pool_type in pool_types:
#             if pool_type == 'avg':
#                 self.pools.append(nn.AdaptiveAvgPool2d(1))
#             elif pool_type == 'max':
#                 self.pools.append(nn.AdaptiveMaxPool2d(1))
#             elif pool_type == 'std':
#                 self.pools.append(StdPool())
#             else:
#                 raise NotImplementedError
#         self.conv = nn.Conv2d(1, 1, kernel_size=(1, k_size), stride=1, padding=(0, (k_size - 1) // 2), bias=False)
#         self.sigmoid = nn.Sigmoid()
#         self.weight = nn.Parameter(torch.rand(2))
#     def forward(self, x):
#         feats = [pool(x) for pool in self.pools]
#         if len(feats) == 1:
#             out = feats[0]
#         elif len(feats) == 2:
#             weight = torch.sigmoid(self.weight)
#             out = 1 / 2 * (feats[0] + feats[1]) + weight[0] * feats[0] + weight[1] * feats[1]
#         else:
#             assert False, "Feature Extraction Exception!"
#         out = out.permute(0, 3, 2, 1).contiguous()
#         out = self.conv(out)
#         out = out.permute(0, 3, 2, 1).contiguous()
#         out = self.sigmoid(out)
#         out = out.expand_as(x)
#         return x * out
#
#
# class MCALayer(nn.Module):
#     def __init__(self, in_channels):
#         super().__init__()
#         # 计算k_size（示例逻辑，需根据实际情况调整）
#         k_size = max(3, int(math.log2(in_channels)) // 2 * 2 + 1)  # 确保奇数
#         self.h_branch = MCAGate(k_size)
#         self.w_branch = MCAGate(k_size)
#         self.c_branch = MCAGate(k_size)
#
#     def forward(self, x):
#         # 高度方向处理
#         x_h = x.permute(0, 2, 1, 3)  # [N, H, C, W]
#         x_h = self.h_branch(x_h)
#         x_h = x_h.permute(0, 2, 1, 3)  # 恢复 [N, C, H, W]
#
#         # 宽度方向处理
#         x_w = x.permute(0, 3, 1, 2)  # [N, W, C, H]
#         x_w = self.w_branch(x_w)
#         x_w = x_w.permute(0, 2, 3, 1)  # 恢复 [N, C, H, W]
#
#         # 通道方向处理
#         x_c = self.c_branch(x)
#
#         return (x_h + x_w + x_c) / 3
#
#
# class MCA_Bottleneck(nn.Module):
#     def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
#         super().__init__()
#         c_ = int(c2 * e)
#         self.cv1 = Conv(c1, c_, k[0], 1)
#         self.cv2 = Conv(c_, c2, k[1], 1, g=g)
#         self.se = MCALayer(c2)  # 使用正确的通道数
#         self.add = shortcut and c1 == c2
#
#         # 权重初始化
#         self._initialize_weights()
#
#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)
#
#     def forward(self, x):
#         return x + self.se(self.cv2(self.cv1(x))) if self.add else self.se(self.cv2(self.cv1(x)))
#
#
# class C2f_MCA_AW(nn.Module):
#     """优化版C2f_MCA_AW模块，增强特征融合能力"""
#
#     def __init__(self, c1, c2, shortcut=False, g=1, n=1, e=0.5):
#         super().__init__()
#         self.c = int(c2 * e)
#         self.cv1 = Conv(c1, 2 * self.c, 1, 1)
#         self.cv2 = Conv((2 + n) * self.c, c2, 1)
#         self.m = nn.ModuleList(
#             MCA_Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
#
#         # 自适应权重，用于融合不同分支
#         self.w = nn.Parameter(torch.ones(2 + n, dtype=torch.float32), requires_grad=True)
#         self.epsilon = 1e-6
#
#         # 权重初始化
#         self._initialize_weights()
#
#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)
#
#     def forward(self, x):
#         # 初始特征分割
#         y = list(self.cv1(x).chunk(2, 1))
#
#         # 通过所有瓶颈层
#         y.extend(m(y[-1]) for m in self.m)
#
#         # 自适应权重融合
#         weight = torch.softmax(self.w, dim=0)  # 使用softmax代替简单归一化
#         y_weighted = [w * f for w, f in zip(weight, y)]
#
#         # 最终卷积整合
#         return self.cv2(torch.cat(y_weighted, 1))
#
#
# class C2f_MCA(nn.Module):
#     """优化版C2f_MCA模块，简化结构并提升性能"""
#
#     def __init__(self, c1, c2, shortcut=False, g=1, n=1, e=0.5):
#         super().__init__()
#         self.c = int(c2 * e)
#         self.cv1 = Conv(c1, 2 * self.c, 1, 1)
#         self.cv2 = Conv((2 + n) * self.c, c2, 1)
#         self.m = nn.ModuleList(
#             MCA_Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
#
#         # 权重初始化
#         self._initialize_weights()
#
#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)
#
#     def forward(self, x):
#         # 初始特征分割
#         y = list(self.cv1(x).chunk(2, 1))
#
#         # 通过所有瓶颈层
#         y.extend(m(y[-1]) for m in self.m)
#
#         # 最终卷积整合
#         return self.cv2(torch.cat(y, 1))
#
#
#
