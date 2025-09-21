import torch
import torch.nn as nn
import torch.nn.functional as F


class AWGAM(nn.Module):
    """自适应权重全局注意力机制，融合通道、空间和自注意力"""

    def __init__(self, in_channels, rate=4):
        super(AWGAM, self).__init__()

        # 通道注意力分支
        self.channel_attention = nn.Sequential(
            nn.Linear(in_channels, int(in_channels / rate)),
            nn.ReLU(inplace=True),
            nn.Linear(int(in_channels / rate), in_channels)
        )

        # 空间注意力分支
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels, int(in_channels / rate), kernel_size=7, padding=3),
            nn.BatchNorm2d(int(in_channels / rate)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(in_channels / rate), in_channels, kernel_size=7, padding=3),
            nn.BatchNorm2d(in_channels)
        )

        # 可学习的融合权重
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.epsilon = 0.0001

    def forward(self, x):
        # 归一化权重
        weight = self.w / (torch.sum(self.w, dim=0) + self.epsilon)

        # 通道注意力
        b, c, h, w = x.shape
        x_permute = x.permute(0, 2, 3, 1).view(b, -1, c)
        x_att_permute = self.channel_attention(x_permute).view(b, h, w, c)
        x_channel_att = x_att_permute.permute(0, 3, 1, 2).sigmoid()
        x_channel = x * x_channel_att

        # 空间注意力
        x_spatial_att = self.spatial_attention(x).sigmoid()
        x_spatial = x * x_spatial_att

        # 自适应融合
        out = weight[0] * x_channel + weight[1] * x_spatial

        return out


class C2fWithAWGAM(nn.Module):
    """整合AWGAM注意力机制的C2f模块，保持轻量级设计"""

    def __init__(self, in_channels, out_channels, shortcut=True,
                 num_blocks=1, expansion=0.5, awgam_rate=4):
        super(C2fWithAWGAM, self).__init__()

        hidden_channels = int(out_channels * expansion)  # 隐藏层通道数

        # 主干分支和捷径分支
        self.main_conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1)
        self.short_conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1)

        # 创建多个残差块
        self.blocks = nn.ModuleList([
            Bottleneck(hidden_channels, hidden_channels, shortcut)
            for _ in range(num_blocks)
        ])

        # AWGAM注意力机制
        self.awgam = AWGAM(hidden_channels * (num_blocks + 1), rate=awgam_rate)

        # 最终卷积整合特征
        self.final_conv = nn.Conv2d(hidden_channels * (num_blocks + 1),
                                    out_channels, kernel_size=1, stride=1)

    def forward(self, x):
        # 主干分支和捷径分支
        x_main = self.main_conv(x)
        x_short = self.short_conv(x)

        # 通过所有残差块
        x_blocks = [x_main]
        for block in self.blocks:
            x_main = block(x_main)
            x_blocks.append(x_main)

        # 拼接所有特征
        x_cat = torch.cat(x_blocks, dim=1)

        # 应用AWGAM注意力机制
        x_attended = self.awgam(x_cat)

        # 最终卷积整合特征
        out = self.final_conv(x_attended)

        return out


class Bottleneck(nn.Module):
    """基础残差块"""

    def __init__(self, in_channels, out_channels, shortcut=True):
        super(Bottleneck, self).__init__()

        # 1x1卷积降维
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.SiLU()

        # 3x3卷积提取特征
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.SiLU()

        # 是否使用残差连接
        self.use_shortcut = shortcut and in_channels == out_channels

    def forward(self, x):
        identity = x

        # 第一个卷积层
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)

        # 第二个卷积层
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act2(out)

        # 添加残差连接
        if self.use_shortcut:
            out = out + identity

        return out