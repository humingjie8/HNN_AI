import torch
import torch.nn as nn
import torch.nn.functional as F
from .res2net_v1b import res2net50_v1b_26w_4s


class BasicConv2d(nn.Module):
    """Conv2d + BN + ReLU 的基础块；行为保持与原版一致"""
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


# =========================
# 精简版 RFB：三分支（去掉 dilation=7 的最长分支）
# =========================
class RFB_modified(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(RFB_modified, self).__init__()
        self.relu = nn.ReLU(True)

        # 分支0：1x1
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )

        # 分支1：(1x3)(3x1) + 3x3(d=3)
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3),
        )

        # 分支2：(1x5)(5x1) + 3x3(d=5)
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5),
        )

        # 注意：由 4 路 → 3 路，拼接通道数相应变为 3*out_channel
        self.conv_cat = BasicConv2d(3 * out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2), dim=1))
        x = self.relu(x_cat + self.conv_res(x))
        return x


class aggregation(nn.Module):
    """保持原密集聚合逻辑不变"""
    def __init__(self, channel):
        super(aggregation, self).__init__()
        self.relu = nn.ReLU(True)

        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_upsample1 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample2 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample3 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample4 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample5 = BasicConv2d(2*channel, 2*channel, 3, padding=1)

        self.conv_concat2 = BasicConv2d(2*channel, 2*channel, 3, padding=1)
        self.conv_concat3 = BasicConv2d(3*channel, 3*channel, 3, padding=1)
        self.conv4 = BasicConv2d(3*channel, 3*channel, 3, padding=1)
        self.conv5 = nn.Conv2d(3*channel, 1, 1)

    def forward(self, x1, x2, x3):
        x1_1 = x1
        x2_1 = self.conv_upsample1(self.upsample(x1)) * x2
        x3_1 = self.conv_upsample2(self.upsample(self.upsample(x1))) \
               * self.conv_upsample3(self.upsample(x2)) * x3

        x2_2 = torch.cat((x2_1, self.conv_upsample4(self.upsample(x1_1))), 1)
        x2_2 = self.conv_concat2(x2_2)

        x3_2 = torch.cat((x3_1, self.conv_upsample5(self.upsample(x2_2))), 1)
        x3_2 = self.conv_concat3(x3_2)

        x = self.conv4(x3_2)
        x = self.conv5(x)
        return x


class PraNet(nn.Module):
    """
    仅两处改动：
      1) 减宽：默认 channel=16；RA 分支中间通道同步减小（256→64，64→32）
      2) RFB：由4分支精简为3分支（去掉 dilation=7 的最长分支）
    其他结构/数据流保持原样（多尺度聚合 + 三级反向注意力）。
    """
    def __init__(self, channel=16, pretrained=True, pretrained_path=None):
        super(PraNet, self).__init__()
        # ---- Res2Net Backbone ----
        self.resnet = res2net50_v1b_26w_4s(pretrained=pretrained, pretrained_path=pretrained_path)

        # ---- RFB 模块（已精简为三分支）----
        self.rfb2_1 = RFB_modified(512, channel)
        self.rfb3_1 = RFB_modified(1024, channel)
        self.rfb4_1 = RFB_modified(2048, channel)

        # ---- Partial Decoder ----
        self.agg1 = aggregation(channel)

        # ---- reverse attention branch 4（减宽：256→64）----
        self.ra4_conv1 = BasicConv2d(2048, 64, kernel_size=1)
        self.ra4_conv2 = BasicConv2d(64, 64, kernel_size=5, padding=2)
        self.ra4_conv3 = BasicConv2d(64, 64, kernel_size=5, padding=2)
        self.ra4_conv4 = BasicConv2d(64, 64, kernel_size=5, padding=2)
        self.ra4_conv5 = BasicConv2d(64, 1, kernel_size=1)

        # ---- reverse attention branch 3（减宽：64→32）----
        self.ra3_conv1 = BasicConv2d(1024, 32, kernel_size=1)
        self.ra3_conv2 = BasicConv2d(32, 32, kernel_size=3, padding=1)
        self.ra3_conv3 = BasicConv2d(32, 32, kernel_size=3, padding=1)
        self.ra3_conv4 = BasicConv2d(32, 1, kernel_size=3, padding=1)

        # ---- reverse attention branch 2（减宽：64→32）----
        self.ra2_conv1 = BasicConv2d(512, 32, kernel_size=1)
        self.ra2_conv2 = BasicConv2d(32, 32, kernel_size=3, padding=1)
        self.ra2_conv3 = BasicConv2d(32, 32, kernel_size=3, padding=1)
        self.ra2_conv4 = BasicConv2d(32, 1, kernel_size=3, padding=1)

    def forward(self, x):
        # ---- 主干提特征 ----
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)      # bs, 64, 88, 88

        x1 = self.resnet.layer1(x)      # bs, 256, 88, 88
        x2 = self.resnet.layer2(x1)     # bs, 512, 44, 44
        x3 = self.resnet.layer3(x2)     # bs, 1024, 22, 22
        x4 = self.resnet.layer4(x3)     # bs, 2048, 11, 11

        # ---- RFB 降维到 channel ----
        x2_rfb = self.rfb2_1(x2)        # -> (bs, channel, 44, 44)
        x3_rfb = self.rfb3_1(x3)        # -> (bs, channel, 22, 22)
        x4_rfb = self.rfb4_1(x4)        # -> (bs, channel, 11, 11)

        # ---- 聚合得到初始分割图 ----
        ra5_feat = self.agg1(x4_rfb, x3_rfb, x2_rfb)                 # (bs, 1, 44, 44)
        lateral_map_5 = F.interpolate(ra5_feat, scale_factor=8, mode='bilinear')  # (bs, 1, 352, 352)

        # ---- reverse attention branch_4 ----
        crop_4 = F.interpolate(ra5_feat, scale_factor=0.25, mode='bilinear')      # -> (bs, 1, 11, 11)
        x = -1 * (torch.sigmoid(crop_4)) + 1
        x = x.expand(-1, 2048, -1, -1).mul(x4)
        x = self.ra4_conv1(x)
        x = F.relu(self.ra4_conv2(x))
        x = F.relu(self.ra4_conv3(x))
        x = F.relu(self.ra4_conv4(x))
        ra4_feat = self.ra4_conv5(x)
        x = ra4_feat + crop_4
        lateral_map_4 = F.interpolate(x, scale_factor=32, mode='bilinear')        # (bs, 1, 352, 352)

        # ---- reverse attention branch_3 ----
        crop_3 = F.interpolate(x, scale_factor=2, mode='bilinear')                # -> (bs, 1, 22, 22)
        x = -1 * (torch.sigmoid(crop_3)) + 1
        x = x.expand(-1, 1024, -1, -1).mul(x3)
        x = self.ra3_conv1(x)
        x = F.relu(self.ra3_conv2(x))
        x = F.relu(self.ra3_conv3(x))
        ra3_feat = self.ra3_conv4(x)
        x = ra3_feat + crop_3
        lateral_map_3 = F.interpolate(x, scale_factor=16, mode='bilinear')        # (bs, 1, 352, 352)

        # ---- reverse attention branch_2 ----
        crop_2 = F.interpolate(x, scale_factor=2, mode='bilinear')                # -> (bs, 1, 44, 44)
        x = -1 * (torch.sigmoid(crop_2)) + 1
        x = x.expand(-1, 512, -1, -1).mul(x2)
        x = self.ra2_conv1(x)
        x = F.relu(self.ra2_conv2(x))
        x = F.relu(self.ra2_conv3(x))
        ra2_feat = self.ra2_conv4(x)
        x = ra2_feat + crop_2
        lateral_map_2 = F.interpolate(x, scale_factor=8, mode='bilinear')         # (bs, 1, 352, 352)

        return lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2


if __name__ == '__main__':
    ras = PraNet(channel=16).cuda()  # 可按需改回 24/32
    inp = torch.randn(1, 3, 352, 352).cuda()
    outs = ras(inp)
    for i, o in enumerate(outs, 1):
        print(f"lateral_map_{6-i}:", list(o.shape))
