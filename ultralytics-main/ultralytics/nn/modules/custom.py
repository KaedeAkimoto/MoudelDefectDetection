"""
Custom module implementations for mold defect detection.
- C2fMAB / MABBlock: Multi-scale Aggregation Block (isomorphic optimization of C2fRELAN/RELANBlock)
- CSGHead: Context-Semantic Gating Head (isomorphic optimization of CSDNHead)
"""
import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.block import C2f


# ==================== C2fMAB (替代 C2fRELAN) ====================

class MABBlock(nn.Module):
    """
    Multi-scale Aggregation Block.
    Isomorphic optimization of RELANBlock.
    - shared stem reduces redundancy
    - depthwise conv for local detail
    - dilated conv for broader context
    - adaptive fusion preserves multi-scale information
    """
    def __init__(self, c):
        super().__init__()
        # Shared stem (reduces redundancy of two separate conv1 paths)
        self.shared = Conv(c, c, 1, act=True)
        # Branch A: local detail via depthwise conv
        self.branch_local = nn.Sequential(
            Conv(c, c, 3, 1, g=c, act=True),
            Conv(c, c, 1, act=False),
        )
        # Branch B: broader context via dilated conv
        self.branch_context = nn.Sequential(
            Conv(c, c, 1, act=True),
            Conv(c, c, 3, d=2, act=True),
        )
        # Feature fusion
        self.fuse = Conv(c * 2, c, 1, act=False)

    def forward(self, x):
        feat = self.shared(x)
        local = self.branch_local(feat)
        context = self.branch_context(feat)
        return self.fuse(torch.cat([local, context], dim=1)) + x


class C2fMAB(C2f):
    """
    C2f module with Multi-scale Aggregation Blocks for enhanced feature extraction.
    Isomorphic optimization of C2fRELAN.
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(MABBlock(self.c) for _ in range(n))


# ==================== CSGHead (替代 CSDNHead) ====================

class CSGHead(nn.Module):
    """
    Context-Semantic Gating detection head.
    Isomorphic optimization of CSDNHead.
    - Global Semantic Context (replaces Block Attention)
    - Local Detail Enhancement (replaces Neighbor Attention)
    - Cross-scale Guidance (replaces Deformable Attention——no external dependency)
    - Adaptive gating for dynamic feature fusion
    """
    def __init__(self, c, num_heads=4):
        super().__init__()
        self.num_heads = num_heads

        # Global semantic context
        self.global_ctx = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, 1),
            nn.SiLU(),
        )

        # Local detail enhancement
        self.local_detail = nn.Sequential(
            Conv(c, c, 3, g=c, act=True),
            nn.Conv2d(c, c, 1),
        )

        # Cross-scale guidance (dilated conv, no external ops)
        self.cross_scale = nn.Sequential(
            Conv(c, c, 3, d=2, act=True),
            nn.Conv2d(c, c, 1),
        )

        # Adaptive gating
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, 3, 1),
            nn.Softmax(dim=1),
        )

        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape

        global_f = self.global_ctx(x)
        local_f = self.local_detail(x)
        cross_f = self.cross_scale(x)

        gate = self.gate(x)
        out = global_f * gate[:, 0:1] + local_f * gate[:, 1:2] + cross_f * gate[:, 2:3]
        out = self.proj(out)
        return out
