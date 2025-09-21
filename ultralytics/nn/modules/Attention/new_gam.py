
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv, DWConv, LightConv, RepConv


class MHSA(nn.Module):
    def __init__(self, n_dims, width=14, height=14, heads=4, pos_emb=False):
        super(MHSA, self).__init__()

        self.heads = heads
        self.query = nn.Conv2d(n_dims, n_dims, kernel_size=1)
        self.key = nn.Conv2d(n_dims, n_dims, kernel_size=1)
        self.value = nn.Conv2d(n_dims, n_dims, kernel_size=1)
        self.pos = pos_emb
        if self.pos:
            self.rel_h_weight = nn.Parameter(torch.randn([1, heads, (n_dims) // heads, 1, int(height)]),
                                             requires_grad=True)
            self.rel_w_weight = nn.Parameter(torch.randn([1, heads, (n_dims) // heads, int(width), 1]),
                                             requires_grad=True)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        n_batch, C, width, height = x.size()
        q = self.query(x).view(n_batch, self.heads, C // self.heads, -1)
        k = self.key(x).view(n_batch, self.heads, C // self.heads, -1)
        v = self.value(x).view(n_batch, self.heads, C // self.heads, -1)
        # print('q shape:{},k shape:{},v shape:{}'.format(q.shape,k.shape,v.shape))  #1,4,64,256
        content_content = torch.matmul(q.permute(0, 1, 3, 2), k)  # 1,C,h*w,h*w
        # print("qkT=",content_content.shape)
        c1, c2, c3, c4 = content_content.size()
        if self.pos:
            # print("old content_content shape",content_content.shape) #1,4,256,256
            content_position = (self.rel_h_weight + self.rel_w_weight).view(1, self.heads, C // self.heads, -1).permute(
                0, 1, 3, 2)  # 1,4,1024,64

            content_position = torch.matmul(content_position, q)  # ([1, 4, 1024, 256])
            content_position = content_position if (
                    content_content.shape == content_position.shape) else content_position[:, :, :c3, ]
            assert (content_content.shape == content_position.shape)
            # print('new pos222-> shape:',content_position.shape)
            # print('new content222-> shape:',content_content.shape)
            energy = content_content + content_position
        else:
            energy = content_content
        attention = self.softmax(energy)
        out = torch.matmul(v, attention.permute(0, 1, 3, 2))  # 1,4,256,64
        out = out.view(n_batch, C, width, height)
        return out



# class GAM_MHSA(nn.Module):
#     def __init__(self, in_channels, c2, rate=4):
#         super(GAM_MHSA, self).__init__()
#
#         self.channel_attention = nn.Sequential(
#             nn.Linear(in_channels, int(in_channels / rate)),
#             nn.ReLU(inplace=True),
#             nn.Linear(int(in_channels / rate), in_channels)
#         )
#
#         self.spatial_attention = nn.Sequential(
#             nn.Conv2d(in_channels, int(in_channels / rate), kernel_size=7, padding=3),
#             nn.BatchNorm2d(int(in_channels / rate)),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(int(in_channels / rate), in_channels, kernel_size=7, padding=3),
#             nn.BatchNorm2d(in_channels)
#         )
#
#         self.mhsa=MHSA(in_channels,width=14, height=14, heads=4, pos_emb=False)
#
#     def forward(self, x):
#         b, c, h, w = x.shape
#         x_permute = x.permute(0, 2, 3, 1).view(b, -1, c)
#         x_att_permute = self.channel_attention(x_permute).view(b, h, w, c)
#         x_channel_att = x_att_permute.permute(0, 3, 1, 2).sigmoid()
#         x = x * x_channel_att
#
#         x=self.mhsa(x)
#
#
#
#         x_spatial_att = self.spatial_attention(x).sigmoid()
#         out = x * x_spatial_att
#
#         out=self.mhsa(out)
#
#
#
#         return out
#

class AWGAM(nn.Module):
    def __init__(self, in_channels, c2, rate=4,):
        super(AWGAM, self).__init__()

        self.channel_attention = nn.Sequential(
            nn.Linear(in_channels, int(in_channels / rate)),
            nn.ReLU(inplace=True),
            nn.Linear(int(in_channels / rate), in_channels)
        )

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels, int(in_channels / rate), kernel_size=7, padding=3),
            nn.BatchNorm2d(int(in_channels / rate)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(in_channels / rate), in_channels, kernel_size=7, padding=3),
            nn.BatchNorm2d(in_channels)
        )

        # self.mhsa=MHSA(in_channels,width=14, height=14, heads=4, pos_emb=False)

        self.w = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        self.epsilon = 0.0001

    def forward(self, x):
        w = self.w
        weight = w / (torch.sum(w, dim=0) + self.epsilon)  # 将权重进行归一化
        b, c, h, w = x.shape
        x_permute = x.permute(0, 2, 3, 1).view(b, -1, c)

        x_att_permute = self.channel_attention(x_permute).view(b, h, w, c)
        x_channel_att = x_att_permute.permute(0, 3, 1, 2).sigmoid()
        x_channel= x * x_channel_att



        x_spatial_att = self.spatial_attention(x_channel).sigmoid()
        out = x * x_spatial_att

        out=weight[0] * x_channel + weight[1] * out


        return out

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

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积，确保groups参数合法"""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0):
        super(DepthwiseSeparableConv, self).__init__()
        # 确保groups参数是合法的（正整数且不大于输入通道数）
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels  # groups必须等于in_channels
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class new_AWGAM(nn.Module):
    """修复后的轻量化AWGAM注意力机制"""

    def __init__(self, in_channels, rate=4):
        super(new_AWGAM, self).__init__()

        # 确保中间通道数为整数
        mid_channels = max(8, in_channels // rate)  # 设置最小通道数以避免极端情况

        # 通道注意力分支
        self.channel_attention = nn.Sequential(
            DepthwiseSeparableConv(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(mid_channels, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        # 空间注意力分支
        self.spatial_attention = nn.Sequential(
            DepthwiseSeparableConv(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(mid_channels, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        # 改进的权重融合
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 通道注意力
        x_channel_att = self.channel_attention(x)
        x_channel = x * x_channel_att

        # 空间注意力
        x_spatial_att = self.spatial_attention(x)
        x_spatial = x * x_spatial_att

        # 使用softmax归一化权重
        weight = F.softmax(self.w, dim=0)

        # 自适应融合
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out













class new_AWGAM_Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.se = AWGAM(c2, 256)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.se(self.cv2(self.cv1(x))) if self.add else self.se(self.cv2(self.cv1(x)))


class C2f_newAWGAM_AW(nn.Module):
    def __init__(self, c1, c2, shortcut = False, g = 1, n = 1, e = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(new_AWGAM_Bottleneck(self.c, self.c, shortcut, g, k=((3,3),(3,3)), e = 1.0) for _ in range(n))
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

class C2f_newAWGAM(nn.Module):
    def __init__(self, c1, c2, shortcut = False, g = 1, n = 1, e = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(new_AWGAM_Bottleneck(self.c, self.c, shortcut, g, k=((3,3),(3,3)), e = 1.0) for _ in range(n))


    def forward(self, x):
        y = list(self.cv1(x).chunk(2,1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class ShuffleConv(nn.Module):
    """ShuffleNetV2风格的高效卷积：点卷积+通道混洗"""

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=2):
        super().__init__()
        self.groups = groups
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def channel_shuffle(self, x, groups):
        batch_size, channels, height, width = x.size()
        channels_per_group = channels // groups

        # 重塑并混洗通道
        x = x.view(batch_size, groups, channels_per_group, height, width)
        x = torch.transpose(x, 1, 2).contiguous()
        x = x.view(batch_size, -1, height, width)
        return x

    def forward(self, x):
        x = self.conv(x)
        x = self.channel_shuffle(x, self.groups)
        return x
import math

class GhostConv(nn.Module):
    """Ghost卷积模块"""

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, ratio=2):
        super(GhostConv, self).__init__()
        self.ratio = ratio
        self.out_channels = out_channels
        init_channels = math.ceil(out_channels / ratio)
        new_channels = init_channels * (ratio - 1)

        # 主卷积分支（生成基础特征）
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.SiLU(inplace=True)
        )

        # 幽灵卷积分支（低成本生成额外特征）
        self.ghost_conv = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, 3, 1, 1, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        x_primary = self.primary_conv(x)  # 基础特征
        x_ghost = self.ghost_conv(x_primary)  # 幽灵特征

        # 拼接并截断到目标通道数
        x_combined = torch.cat([x_primary, x_ghost], dim=1)
        return x_combined[:, :self.out_channels, :, :]


class latest_AWGAM(nn.Module):
    """修复后的轻量化AWGAM注意力机制"""

    def __init__(self, in_channels, rate=4, ghost_ratio=2):
        super(latest_AWGAM, self).__init__()

        self.rate = rate
        self.ghost_ratio = ghost_ratio  # Ghost卷积的特征比例参数
        mid_channels = max(8, in_channels // rate)  # 中间通道数（防止过小）

        # 通道注意力分支（Ghost卷积替代深度可分离卷积）
        self.channel_att = nn.Sequential(
            GhostConv(in_channels, mid_channels, kernel_size=3, padding=1, ratio=ghost_ratio),
            GhostConv(mid_channels, in_channels, kernel_size=3, padding=1, ratio=ghost_ratio),
            nn.Sigmoid()
        )

        # 空间注意力分支（Ghost卷积替代深度可分离卷积）
        self.spatial_att = nn.Sequential(
            GhostConv(in_channels, mid_channels, kernel_size=3, padding=1, ratio=ghost_ratio),
            GhostConv(mid_channels, in_channels, kernel_size=3, padding=1, ratio=ghost_ratio),
            nn.Sigmoid()
        )

        # 自适应权重参数（通道与空间注意力的融合比例）
        self.attention_weights = nn.Parameter(torch.tensor([1.0, 1.0]), requires_grad=True)

    def forward(self, x):
        # 通道注意力计算
        channel_att_map = self.channel_att(x)
        channel_feat = x * channel_att_map  # 通道加权特征

        # 空间注意力计算
        spatial_att_map = self.spatial_att(x)
        spatial_feat = x * spatial_att_map  # 空间加权特征

        # 自适应权重融合（Softmax归一化）
        weights = F.softmax(self.attention_weights, dim=0)
        fused_feat = weights[0] * channel_feat + weights[1] * spatial_feat

        return fused_feat



class latestAWGAM_Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.se = latest_AWGAM(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.se(self.cv2(self.cv1(x))) if self.add else self.se(self.cv2(self.cv1(x)))







class C2f_latestAWGAM_AW(nn.Module):
    def __init__(self, c1, c2, shortcut = False, g = 1, n = 1, e = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(new_AWGAM_Bottleneck(self.c, self.c, shortcut, g, k=((3,3),(3,3)), e = 1.0) for _ in range(n))
        # self.w = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        # self.epsilon = 0.0001
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # w = self.w
        # weight = w / (torch.sum(w, dim=0) + self.epsilon)  # 将权重进行归一化
        weight = F.softmax(self.w, dim=0)
        y = list(self.cv1(x).chunk(2,1))
        y.extend(m(y[-1]) for m in self.m)
        y = [weight[0] * y[0], weight[1] * y[1]]
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        # w = self.w
        # weight = w / (torch.sum(w, dim=0) + self.epsilon)  # 将权重进行归一化
        weight = F.softmax(self.w, dim=0)
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y = [weight[0] * y[0], weight[1] * y[1]]
        return self.cv2(torch.cat(y, 1))

class C2f_latestAWGAM(nn.Module):
    def __init__(self, c1, c2, shortcut = False, g = 1, n = 1, e = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(new_AWGAM_Bottleneck(self.c, self.c, shortcut, g, k=((3,3),(3,3)), e = 1.0) for _ in range(n))


    def forward(self, x):
        y = list(self.cv1(x).chunk(2,1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupConv(nn.Module):
    """轻量化逐点分组卷积：将输入通道分组，每组内用3×3卷积提取特征，再通过1×1卷积融合"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=None):
        super(GroupConv, self).__init__()
        # 若未指定分组数，默认按输入通道的1/4分组（平衡计算量与特征交互）
        self.groups = groups if groups is not None else max(1, in_channels // 4)
        # 确保分组数不超过输入通道数
        self.groups = min(self.groups, in_channels)

        # 分组卷积（3×3）：每组独立提取空间特征
        self.group_conv = nn.Conv2d(
            in_channels, in_channels,  # 暂保持通道数不变，后续通过1×1卷积调整
            kernel_size=kernel_size,
            padding=padding,
            groups=self.groups
        )
        # 1×1卷积：跨通道融合特征并调整输出通道数
        self.point_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.group_conv(x)  # 分组空间特征提取
        x = self.point_conv(x)  # 跨通道融合与通道调整
        return x



#Pointwise Group Convolution
class point_AWGAM(nn.Module):
    """改进后的轻量化AWGAM注意力机制（使用逐点分组卷积替代深度可分离卷积）"""

    def __init__(self, in_channels, rate=4):
        super(point_AWGAM, self).__init__()

        # 确保中间通道数为整数（最小8通道避免极端情况）
        mid_channels = max(8, in_channels // rate)

        # 通道注意力分支（使用逐点分组卷积）
        self.channel_attention = nn.Sequential(
            GroupConv(in_channels, mid_channels, kernel_size=3, padding=1),  # 替代深度可分离卷积
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            GroupConv(mid_channels, in_channels, kernel_size=3, padding=1),  # 替代深度可分离卷积
            nn.Sigmoid()
        )

        # 空间注意力分支（使用逐点分组卷积）
        self.spatial_attention = nn.Sequential(
            GroupConv(in_channels, mid_channels, kernel_size=3, padding=1),  # 替代深度可分离卷积
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            GroupConv(mid_channels, in_channels, kernel_size=3, padding=1),  # 替代深度可分离卷积
            nn.Sigmoid()
        )

        # 自适应权重融合（保持不变）
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 通道注意力计算
        x_channel_att = self.channel_attention(x)
        x_channel = x * x_channel_att

        # 空间注意力计算
        x_spatial_att = self.spatial_attention(x)
        x_spatial = x * x_spatial_att

        # 权重归一化与特征融合
        weight = F.softmax(self.w, dim=0)
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out




import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedConvBlock(nn.Module):
    """轻量化扩张卷积块：1×1卷积降维 + 扩张卷积扩大感受野 + 1×1卷积升维"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=2, dilation=2):
        super(DilatedConvBlock, self).__init__()
        # 1×1卷积降维，减少后续计算量
        self.reduce_conv = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1)
        # 扩张卷积：在不增加参数量的情况下扩大感受野
        self.dilated_conv = nn.Conv2d(
            in_channels // 2,
            in_channels // 2,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,  # 扩张率=2，感受野等效于5×5卷积
            groups=in_channels // 2  # 分组卷积进一步轻量化
        )
        # 1×1卷积升维，恢复目标通道数
        self.expand_conv = nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.reduce_conv(x)  # 降维：减少通道数至1/2
        x = self.dilated_conv(x)  # 扩张卷积：扩大感受野
        x = self.expand_conv(x)  # 升维：恢复输出通道数
        return x


class kz_AWGAM(nn.Module):
    """改进后的轻量化AWGAM注意力机制（使用1×1+扩张卷积组合）"""

    def __init__(self, in_channels, rate=4):
        super(kz_AWGAM, self).__init__()

        # 确保中间通道数为整数（最小8通道避免极端情况）
        mid_channels = max(8, in_channels // rate)

        # 通道注意力分支（使用扩张卷积块）
        self.channel_attention = nn.Sequential(
            DilatedConvBlock(in_channels, mid_channels),  # 替代深度可分离卷积
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            DilatedConvBlock(mid_channels, in_channels),  # 替代深度可分离卷积
            nn.Sigmoid()
        )

        # 空间注意力分支（使用扩张卷积块）
        self.spatial_attention = nn.Sequential(
            DilatedConvBlock(in_channels, mid_channels),  # 替代深度可分离卷积
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            DilatedConvBlock(mid_channels, in_channels),  # 替代深度可分离卷积
            nn.Sigmoid()
        )

        # 自适应权重融合（保持不变）
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 通道注意力计算
        x_channel_att = self.channel_attention(x)
        x_channel = x * x_channel_att

        # 空间注意力计算
        x_spatial_att = self.spatial_attention(x)
        x_spatial = x * x_spatial_att

        # 权重归一化与特征融合
        weight = F.softmax(self.w, dim=0)
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out


import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearConv(nn.Module):
    """轻量化线性卷积：无激活函数的卷积操作，减少计算冗余"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=1):
        super(LinearConv, self).__init__()
        # 线性卷积（无激活函数）
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=groups  # 支持分组以进一步轻量化
        )
        # 批归一化保留，维持训练稳定性
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # 仅执行卷积+批归一化，无ReLU等激活函数（线性变换）
        x = self.conv(x)
        x = self.bn(x)
        return x


class linear_AWGAM(nn.Module):
    """改进后的轻量化AWGAM注意力机制（使用线性卷积）"""

    def __init__(self, in_channels, rate=4):
        super(linear_AWGAM, self).__init__()

        # 确保中间通道数为整数（最小8通道避免极端情况）
        mid_channels = max(8, in_channels // rate)

        # 通道注意力分支（线性卷积+分组策略）
        self.channel_attention = nn.Sequential(
            # 第一层：分组线性卷积降维（groups=4进一步减少计算）
            LinearConv(in_channels, mid_channels, kernel_size=3, padding=1, groups=4),
            nn.SiLU(inplace=True),  # 仅在中间层保留激活函数
            # 第二层：线性卷积升维
            LinearConv(mid_channels, in_channels, kernel_size=3, padding=1, groups=4),
            nn.Sigmoid()
        )

        # 空间注意力分支（同上策略）
        self.spatial_attention = nn.Sequential(
            LinearConv(in_channels, mid_channels, kernel_size=3, padding=1, groups=4),
            nn.SiLU(inplace=True),
            LinearConv(mid_channels, in_channels, kernel_size=3, padding=1, groups=4),
            nn.Sigmoid()
        )

        # 自适应权重融合（保持不变）
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 通道注意力计算
        x_channel_att = self.channel_attention(x)
        x_channel = x * x_channel_att

        # 空间注意力计算
        x_spatial_att = self.spatial_attention(x)
        x_spatial = x * x_spatial_att

        # 权重归一化与特征融合
        weight = F.softmax(self.w, dim=0)
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out


import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicPointwiseConv(nn.Module):
    """轻量化动态逐点卷积：根据输入特征动态生成1×1卷积核，增强自适应能力"""

    def __init__(self, in_channels, out_channels, reduction=4):
        super(DynamicPointwiseConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 特征压缩模块：通过全局平均池化和全连接层生成卷积核参数
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局特征压缩
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels // reduction, out_channels * in_channels, kernel_size=1)
        )

    def forward(self, x):
        b, c, h, w = x.shape
        # 生成动态卷积核参数：形状为(b, out_channels, in_channels)
        kernel = self.fc(x).view(b, self.out_channels, self.in_channels)
        # 调整输入特征形状为(b, h*w, c)，便于矩阵乘法
        x_flat = x.view(b, c, h * w).permute(0, 2, 1)  # (b, h*w, c)
        # 动态卷积：(b, h*w, c) × (b, c, out_channels) → (b, h*w, out_channels)
        out = torch.bmm(x_flat, kernel.permute(0, 2, 1))  # 批量矩阵乘法
        # 恢复特征形状：(b, out_channels, h, w)
        out = out.permute(0, 2, 1).view(b, self.out_channels, h, w)
        return out


class DT_AWGAM(nn.Module):
    """改进后的轻量化AWGAM注意力机制（使用动态逐点卷积）"""

    def __init__(self, in_channels, rate=4):
        super(DT_AWGAM, self).__init__()

        # 确保中间通道数为整数（最小8通道避免极端情况）
        mid_channels = max(8, in_channels // rate)

        # 通道注意力分支（动态逐点卷积+3×3普通卷积补充空间信息）
        self.channel_attention = nn.Sequential(
            # 动态逐点卷积降维（自适应通道特征）
            DynamicPointwiseConv(in_channels, mid_channels),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            # 轻量3×3卷积捕捉空间关联
            nn.Conv2d(mid_channels, in_channels, kernel_size=3, padding=1, groups=mid_channels),
            nn.Sigmoid()
        )

        # 空间注意力分支（同上策略）
        self.spatial_attention = nn.Sequential(
            DynamicPointwiseConv(in_channels, mid_channels),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=3, padding=1, groups=mid_channels),
            nn.Sigmoid()
        )

        # 自适应权重融合（保持不变）
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 通道注意力计算
        x_channel_att = self.channel_attention(x)
        x_channel = x * x_channel_att

        # 空间注意力计算
        x_spatial_att = self.spatial_attention(x)
        x_spatial = x * x_spatial_att

        # 权重归一化与特征融合
        weight = F.softmax(self.w, dim=0)
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out


import torch
import torch.nn as nn
import torch.nn.functional as F


class MixedDepthwiseConv(nn.Module):
    """轻量化混合深度卷积：融合1×3和3×1深度卷积，增强多尺度特征提取"""

    def __init__(self, in_channels, out_channels, padding=1):
        super(MixedDepthwiseConv, self).__init__()
        # 1×3深度卷积（捕获水平方向特征）
        self.dw_conv1 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(1, 3),
            padding=(0, padding),
            groups=in_channels
        )
        # 3×1深度卷积（捕获垂直方向特征）
        self.dw_conv2 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(3, 1),
            padding=(padding, 0),
            groups=in_channels
        )
        # 1×1卷积融合特征并调整通道数
        self.pw_conv = nn.Conv2d(in_channels * 2, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # 分别提取水平和垂直方向特征
        x1 = self.dw_conv1(x)  # 水平方向特征
        x2 = self.dw_conv2(x)  # 垂直方向特征
        # 拼接特征并融合
        x = torch.cat([x1, x2], dim=1)  # 通道维度拼接
        x = self.pw_conv(x)  # 1×1卷积融合
        x = self.bn(x)
        return x


class mixed_AWGAM(nn.Module):
    """改进后的轻量化AWGAM注意力机制（使用混合深度卷积）"""

    def __init__(self, in_channels, rate=4):
        super(mixed_AWGAM, self).__init__()

        # 确保中间通道数为整数（最小8通道避免极端情况）
        mid_channels = max(8, in_channels // rate)

        # 通道注意力分支（混合深度卷积）
        self.channel_attention = nn.Sequential(
            MixedDepthwiseConv(in_channels, mid_channels),  # 替代深度可分离卷积
            nn.SiLU(inplace=True),
            MixedDepthwiseConv(mid_channels, in_channels),  # 替代深度可分离卷积
            nn.Sigmoid()
        )

        # 空间注意力分支（混合深度卷积）
        self.spatial_attention = nn.Sequential(
            MixedDepthwiseConv(in_channels, mid_channels),  # 替代深度可分离卷积
            nn.SiLU(inplace=True),
            MixedDepthwiseConv(mid_channels, in_channels),  # 替代深度可分离卷积
            nn.Sigmoid()
        )

        # 自适应权重融合（保持不变）
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 通道注意力计算
        x_channel_att = self.channel_attention(x)
        x_channel = x * x_channel_att

        # 空间注意力计算
        x_spatial_att = self.spatial_attention(x)
        x_spatial = x * x_spatial_att

        # 权重归一化与特征融合
        weight = F.softmax(self.w, dim=0)
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out


import torch
import torch.nn as nn
import torch.nn.functional as F


class ShiftConv(nn.Module):
    """轻量化移位卷积：通过特征移位替代部分卷积操作，大幅减少计算量"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(ShiftConv, self).__init__()
        # 确保输入通道数可被4整除（用于分组移位）
        assert in_channels % 4 == 0, "in_channels must be divisible by 4 for ShiftConv"
        self.groups = 4
        self.group_channels = in_channels // self.groups

        # 仅用1×1卷积调整通道数（无3×3卷积，通过移位提取空间特征）
        self.pw_conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, groups=self.groups)
        self.pw_conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        b, c, h, w = x.shape
        # 分组：将通道分为4组
        x_grouped = torch.split(x, self.group_channels, dim=1)

        # 对3组特征进行移位（模拟3×3卷积的空间感受野）
        # 第1组：向左移位1
        x1 = x_grouped[0]
        x1_shift = F.pad(x1[:, :, :, :-1], (1, 0, 0, 0))  # 左移补右

        # 第2组：向右移位1
        x2 = x_grouped[1]
        x2_shift = F.pad(x2[:, :, :, 1:], (0, 1, 0, 0))  # 右移补左

        # 第3组：向上移位1
        x3 = x_grouped[2]
        x3_shift = F.pad(x3[:, :, :-1, :], (0, 0, 1, 0))  # 上移补下

        # 第4组：不移位（保留原始特征）
        x4 = x_grouped[3]

        # 拼接移位后的特征
        x_shifted = torch.cat([x1_shift, x2_shift, x3_shift, x4], dim=1)

        # 1×1分组卷积融合+通道调整
        x = self.pw_conv1(x_shifted)
        x = self.pw_conv2(x)
        x = self.bn(x)
        return x


class yiwei_AWGAM(nn.Module):
    """改进后的轻量化AWGAM注意力机制（使用移位卷积）"""

    def __init__(self, in_channels, rate=4):
        super(yiwei_AWGAM, self).__init__()
        # 确保输入通道数可被4整除（移位卷积要求）
        self.in_channels = in_channels if in_channels % 4 == 0 else in_channels + (4 - in_channels % 4)
        # 确保中间通道数为整数且可被4整除
        mid_channels = max(8, self.in_channels // rate)
        self.mid_channels = mid_channels if mid_channels % 4 == 0 else mid_channels + (4 - mid_channels % 4)

        # 通道注意力分支（移位卷积）
        self.channel_attention = nn.Sequential(
            # 若输入通道数不满足要求，先通过1×1卷积调整
            nn.Conv2d(in_channels, self.in_channels,
                      kernel_size=1) if in_channels != self.in_channels else nn.Identity(),
            ShiftConv(self.in_channels, self.mid_channels),  # 替代深度可分离卷积
            nn.SiLU(inplace=True),
            ShiftConv(self.mid_channels, self.in_channels),  # 替代深度可分离卷积
            # 恢复原始输入通道数
            nn.Conv2d(self.in_channels, in_channels,
                      kernel_size=1) if in_channels != self.in_channels else nn.Identity(),
            nn.Sigmoid()
        )

        # 空间注意力分支（移位卷积）
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels, self.in_channels,
                      kernel_size=1) if in_channels != self.in_channels else nn.Identity(),
            ShiftConv(self.in_channels, self.mid_channels),  # 替代深度可分离卷积
            nn.SiLU(inplace=True),
            ShiftConv(self.mid_channels, self.in_channels),  # 替代深度可分离卷积
            nn.Conv2d(self.in_channels, in_channels,
                      kernel_size=1) if in_channels != self.in_channels else nn.Identity(),
            nn.Sigmoid()
        )

        # 自适应权重融合（保持不变）
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 通道注意力计算
        x_channel_att = self.channel_attention(x)
        x_channel = x * x_channel_att

        # 空间注意力计算
        x_spatial_att = self.spatial_attention(x)
        x_spatial = x * x_spatial_att

        # 权重归一化与特征融合
        weight = F.softmax(self.w, dim=0)
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out


import torch
import torch.nn as nn
import torch.nn.functional as F


class DeformableConv2d(nn.Module):
    """修正维度处理的2D可变形卷积"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(DeformableConv2d, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 主卷积层
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, padding=padding, bias=True
        )
        # 偏移量预测层（2*k²个通道，对应k×k采样点的x/y偏移）
        self.offset_conv = nn.Conv2d(
            in_channels, 2 * kernel_size * kernel_size,
            kernel_size=kernel_size, padding=padding, bias=True
        )
        # 初始化偏移量为0（初始等价于普通卷积）
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

    def forward(self, x):
        B, C_in, H, W = x.shape  # [B, 输入通道, 高, 宽]
        k = self.kernel_size

        # 1. 预测偏移量 [B, 2k², H, W]
        offsets = self.offset_conv(x)

        # 2. 生成基础坐标网格（范围[-1,1]，适配grid_sample）
        x_range = torch.linspace(-1, 1, W, device=x.device)  # [W]
        y_range = torch.linspace(-1, 1, H, device=x.device)  # [H]
        y_grid, x_grid = torch.meshgrid(y_range, x_range, indexing='ij')  # [H, W]
        base_grid = torch.stack((x_grid, y_grid), dim=2)  # [H, W, 2]
        base_grid = base_grid.unsqueeze(0).repeat(B, 1, 1, 1)  # [B, H, W, 2]

        # 3. 调整偏移量形状并与基础网格融合
        # 偏移量重塑为 [B, H, W, k, k, 2]
        offsets = offsets.permute(0, 2, 3, 1).view(B, H, W, k, k, 2)
        # 偏移量缩放（将特征图尺度映射到像素偏移）
        offsets[..., 0] *= (W - 1) / 2  # x方向
        offsets[..., 1] *= (H - 1) / 2  # y方向

        # 基础网格扩展为 [B, H, W, k, k, 2] 并添加偏移
        deformed_grid = base_grid.unsqueeze(3).unsqueeze(3) + offsets  # [B, H, W, k, k, 2]

        # 4. 变形采样（核心修正：调整维度适配grid_sample）
        # 重塑网格为 [B, H*k, W*k, 2]（确保最后一维为2，符合2D采样）
        grid_reshaped = deformed_grid.view(B, H, W, k * k, 2) \
            .permute(0, 1, 3, 2, 4) \
            .reshape(B, H * k, W * k, 2)

        # 输入特征图重塑为 [B, C_in, H*k, W*k]（与网格维度匹配）
        x_reshaped = x.unsqueeze(2).repeat(1, 1, k * k, 1, 1) \
            .view(B, C_in, H * k, W * k)

        # 双线性插值采样
        sampled = F.grid_sample(
            x_reshaped, grid_reshaped,
            mode='bilinear', padding_mode='zeros', align_corners=False
        )  # [B, C_in, H*k, W*k]

        # 5. 特征聚合（修正维度映射）
        # 采样结果重塑为 [B, C_in, H, W, k, k]
        sampled = sampled.view(B, C_in, H, k, W, k).permute(0, 1, 2, 4, 3, 5)

        # 卷积核权重 [out_channels, C_in, k, k]
        weight = self.conv.weight.view(self.out_channels, C_in, k, k)

        # 特征与权重融合（修正einsum维度映射）
        out = torch.einsum('b c h w k1 k2, o c k1 k2 -> b o h w', sampled, weight)

        # 加偏置
        out = out + self.conv.bias.view(1, -1, 1, 1)

        return out


class kbx_AWGAM(nn.Module):
    """改进后的轻量化AWGAM注意力机制（使用修正的可变形卷积）"""

    def __init__(self, in_channels, rate=4):
        super(kbx_AWGAM, self).__init__()
        self.mid_channels = max(8, in_channels // rate)

        # 通道注意力分支
        self.channel_attention = nn.Sequential(
            DeformableConv2d(in_channels, self.mid_channels),
            nn.BatchNorm2d(self.mid_channels),
            nn.SiLU(inplace=True),
            DeformableConv2d(self.mid_channels, in_channels),
            nn.Sigmoid()
        )

        # 空间注意力分支
        self.spatial_attention = nn.Sequential(
            DeformableConv2d(in_channels, self.mid_channels),
            nn.BatchNorm2d(self.mid_channels),
            nn.SiLU(inplace=True),
            DeformableConv2d(self.mid_channels, in_channels),
            nn.Sigmoid()
        )

        # 自适应权重融合
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 通道注意力计算
        x_channel_att = self.channel_attention(x)
        x_channel = x * x_channel_att

        # 空间注意力计算
        x_spatial_att = self.spatial_attention(x)
        x_spatial = x * x_spatial_att

        # 权重归一化与融合
        weight = F.softmax(self.w, dim=0)
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out
