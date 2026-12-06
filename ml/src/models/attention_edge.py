"""Lightweight spatial+channel attention wrappers for MobileNetV4-Small Edge deployment."""

import torch
import torch.nn as nn
import timm


class CoordAtt(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) for lightweight spatial localization."""

    def __init__(self, in_channels, reduction=32):
        super().__init__()
        mip = max(8, in_channels // reduction)
        self.conv1 = nn.Conv2d(in_channels, mip, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish(inplace=True)
        self.conv_h = nn.Conv2d(mip, in_channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        _, _, h, w = x.size()
        x_h = torch.mean(x, dim=3, keepdim=True)
        x_w = torch.mean(x, dim=2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))
        return identity * a_h * a_w


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""

    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        mid = max(8, in_channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, in_channels, 1, bias=False),
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_out = self.mlp(torch.mean(x, dim=(2, 3), keepdim=True))
        max_out = self.mlp(torch.amax(x, dim=(2, 3), keepdim=True))
        x = x * torch.sigmoid(avg_out + max_out)

        avg_sp = torch.mean(x, dim=1, keepdim=True)
        max_sp = torch.amax(x, dim=1, keepdim=True)
        sp_attn = torch.sigmoid(self.spatial_conv(torch.cat([avg_sp, max_sp], dim=1)))
        return x * sp_attn


class MobileNetV4EdgeAttention(nn.Module):
    """MobileNetV4-Conv-Small augmented with optional spatial+channel attention before pooling."""

    def __init__(self, attn_type="coordatt", num_classes=8, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model("mobilenetv4_conv_small", pretrained=pretrained, num_classes=num_classes)
        if attn_type == "coordatt":
            self.attn = CoordAtt(in_channels=960, reduction=32)
        elif attn_type == "cbam":
            self.attn = CBAM(in_channels=960, reduction=16, kernel_size=7)
        elif attn_type == "none":
            self.attn = nn.Identity()
        else:
            raise ValueError(f"Unsupported attn_type: {attn_type}")

    def forward(self, x):
        feat = self.backbone.forward_features(x)
        feat = self.attn(feat)
        return self.backbone.forward_head(feat)
