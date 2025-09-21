# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
#
# class MultiHeadAttention(nn.Module):
#     def __init__(self, embed_dim, num_heads):
#         super(MultiHeadAttention, self).__init__()
#         self.embed_dim = embed_dim
#         self.num_heads = num_heads
#         self.head_dim = embed_dim // num_heads
#
#         assert (
#                 self.head_dim * num_heads == self.embed_dim
#         ), "Embedding dimension needs to be divisible by number of heads."
#
#         self.q_proj = nn.Linear(embed_dim, embed_dim)
#         self.k_proj = nn.Linear(embed_dim, embed_dim)
#         self.v_proj = nn.Linear(embed_dim, embed_dim)
#         self.out_proj = nn.Linear(embed_dim, embed_dim)
#
#     def forward(self, query, key, value):
#         batch_size, seq_len, _ = query.size()
#         q = self.q_proj(query).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
#         k = self.k_proj(key).reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
#         v = self.v_proj(value).reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
#
#         attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
#         attn_probs = F.softmax(attn_scores, dim=-1)
#         attn_output = torch.matmul(attn_probs, v)
#         attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
#         return self.out_proj(attn_output)
#
#
# class BiFormer_ROI(nn.Module):
#     def __init__(self, in_channels, num_heads=8, roi_size=(7, 7)):
#         super(BiFormer_ROI, self).__init__()
#         self.in_channels = in_channels
#         self.num_heads = num_heads
#         self.roi_size = roi_size
#         self.mha = MultiHeadAttention(in_channels, num_heads)
#         self.fc = nn.Linear(in_channels, in_channels)
#
#     def forward(self, x, rois):
#         """
#         :param x: 输入特征图, shape: (B, C, H, W)
#         :param rois: ROI 信息, shape: (N, 5), 第一列是 batch index，后四列是 (x1, y1, x2, y2)
#         :return: 处理后的特征
#         """
#         roi_features = []
#         for roi in rois:
#             batch_idx = int(roi[0])
#             x1, y1, x2, y2 = roi[1:].long()
#             roi_feat = x[batch_idx:batch_idx + 1, :, y1:y2, x1:x2]
#             roi_feat = F.adaptive_max_pool2d(roi_feat, self.roi_size)
#             roi_feat = roi_feat.flatten(2).transpose(1, 2)  # (1, roi_size[0]*roi_size[1], C)
#             roi_features.append(roi_feat)
#
#         roi_features = torch.cat(roi_features, dim=0)  # (N, roi_size[0]*roi_size[1], C)
#         attn_output = self.mha(roi_features, roi_features, roi_features)
#         output = self.fc(attn_output)
#         return output
#




import torch
import torch.nn as nn
from torch.nn import functional as F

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