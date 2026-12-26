"""开源基线模型工厂。

2D 走 segmentation_models_pytorch（SMP 0.5，全部 encoder_weights=None 从零训）；
3D 走 MONAI 1.3（torch 2.1 兼容）；CS-Net / AV-Net 用 Code/2D Baselines 里的原实现。

统一接口：build_2d(name, in_ch, n_classes) / build_3d(name, in_ch, n_classes)
输出都是 [B, n_classes, ...] 的 logits。

3D 的 patch 是 128×76×76，不是 16 的整数倍；卷积网络内部按 16、Transformer
（UNETR/SwinUNETR）按 32 补零，前向后再裁回 76。补边只发生在模型内部，数据与
标签不动。
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'Code', '2D Baselines', 'models'))


# ---------------------------------------------------------------- 2D
class UNet3P(nn.Module):
    """UNet 3+ (Huang et al., 2020) 的紧凑实现：5 级编码、全尺度跳跃、深监督关闭。
    base 用 16：base=32 时全尺度拼接在 320×320、batch16 下会 OOM（V100 32G）。
    """

    def __init__(self, in_ch, n_classes, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.enc = nn.ModuleList([block(in_ch, c[0])])
        for i in range(4):
            self.enc.append(block(c[i], c[i + 1]))
        self.pool = nn.MaxPool2d(2)

        # D_i 拼接：所有更深的编码特征 + 本级编码特征 + 所有更深的解码节点
        # 通道数 = 2*sum(c[i+1:]) + c[i]
        self.dec = nn.ModuleList()
        for i in range(4):
            self.dec.append(block(2 * sum(c[i + 1:]) + c[i], c[i]))
        self.head = nn.Conv2d(c[0], n_classes, 1)

    def forward(self, x):
        feats = []
        t = x
        for i, e in enumerate(self.enc):
            t = e(t if i == 0 else self.pool(t))
            feats.append(t)
        dec = [None] * 5
        dec[4] = feats[4]
        for i in range(3, -1, -1):
            size = feats[i].shape[-2:]
            parts = [F.interpolate(feats[j], size=size, mode='bilinear', align_corners=False)
                     for j in range(i + 1, 5)]
            parts.append(feats[i])
            parts += [F.interpolate(dec[j], size=size, mode='bilinear', align_corners=False)
                      for j in range(i + 1, 5)]
            dec[i] = self.dec[i](torch.cat(parts, 1))
        out = self.head(dec[0])
        return F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)


class PadCrop2D(nn.Module):
    """把 H/W 补到 multiple 的整数倍，前向后裁回原尺寸（SMP 的 encoder 要求 /32）。"""

    def __init__(self, net, multiple=32):
        super().__init__()
        self.net = net
        self.m = multiple

    def forward(self, x):
        h, w = x.shape[-2:]
        nh = (h + self.m - 1) // self.m * self.m
        nw = (w + self.m - 1) // self.m * self.m
        if (nh, nw) != (h, w):
            x = F.pad(x, (0, nw - w, 0, nh - h))
        y = self.net(x)
        return y[..., :h, :w]


def _no_inplace(net):
    """CS-Net 原实现带 inplace ReLU，和现代 autograd 的复用张量冲突。"""
    for m in net.modules():
        if isinstance(m, (nn.ReLU, nn.LeakyReLU, nn.ELU, nn.SiLU)) and hasattr(m, 'inplace'):
            m.inplace = False
    return net


def build_2d(name, in_ch, n_classes):
    import segmentation_models_pytorch as smp

    if name == 'unet3p':
        return UNet3P(in_ch, n_classes)
    if name == 'csnet':
        import csnet as _cs

        # 原实现 ResEncoder.forward 用 `out += residual`，会改掉 ReLU 的输出，
        # 现代 autograd 直接报 "modified by an inplace operation"。换成非 inplace。
        def _res_fwd(self, x):
            residual = self.conv1x1(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = out + residual
            return self.relu(out)

        _cs.ResEncoder.forward = _res_fwd
        return _no_inplace(_cs.CSNet(in_ch, n_classes))
    if name == 'avnet':
        from avnet import AVNet
        return _no_inplace(AVNet(in_ch, n_classes))

    kw = dict(encoder_name='resnet34', encoder_weights=None,
              in_channels=in_ch, classes=n_classes)
    table = {
        'manet': smp.MAnet,
        'deeplabv3p': smp.DeepLabV3Plus,
        'pspnet': smp.PSPNet,
        'fpn': smp.FPN,
        'linknet': smp.Linknet,
        'pan': smp.PAN,
        'upernet': smp.UPerNet,
    }
    if name in table:
        return table[name](**kw)
    if name == 'segformer':
        return smp.Segformer(encoder_name='mit_b2', encoder_weights=None,
                             in_channels=in_ch, classes=n_classes)
    raise ValueError(f'2D zoo 里没有 {name}')


# ---------------------------------------------------------------- 3D
class PadCrop3D(nn.Module):
    """把 (D,H,W) 补到 multiple 的整数倍，前向后裁回原尺寸。"""

    def __init__(self, net, multiple):
        super().__init__()
        self.net = net
        self.m = multiple

    def forward(self, x):
        d, h, w = x.shape[-3:]
        nd = (d + self.m - 1) // self.m * self.m
        nh = (h + self.m - 1) // self.m * self.m
        nw = (w + self.m - 1) // self.m * self.m
        if (nd, nh, nw) != (d, h, w):
            x = F.pad(x, (0, nw - w, 0, nh - h, 0, nd - d))
        y = self.net(x)
        return y[..., :d, :h, :w]


class Proj2D(nn.Module):
    """3D 网络 → 2D en-face 标签：深度方向取 max（MIP），再 1×1 卷积。

    输出 [B,C,1,H,W]，和现有 IPN/IPN-V2 的接口一致（标签是 2D 投影）。
    """

    def __init__(self, net, n_classes):
        super().__init__()
        self.net = net
        self.head = nn.Conv2d(n_classes, n_classes, 1)

    def forward(self, x):
        y = self.net(x)
        if y.dim() == 5:
            y = y.max(dim=2).values
        return self.head(y).unsqueeze(2)


class ResBlock3D(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.c1 = nn.Conv3d(i, o, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm3d(o)
        self.c2 = nn.Conv3d(o, o, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm3d(o)
        self.skip = (nn.Sequential(nn.Conv3d(i, o, 1, stride, bias=False), nn.BatchNorm3d(o))
                     if (i != o or stride != 1) else nn.Identity())

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + self.skip(x), inplace=True)


class ResUNet3D(nn.Module):
    def __init__(self, in_ch, n_classes, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([ResBlock3D(in_ch, c[0])] +
                                 [ResBlock3D(c[i], c[i + 1], 2) for i in range(3)])
        self.bott = ResBlock3D(c[3], c[3] * 2, 2)
        self.up = nn.ModuleList([
            nn.ConvTranspose3d(c[3] * 2, c[3], 2, 2),
            nn.ConvTranspose3d(c[3], c[2], 2, 2),
            nn.ConvTranspose3d(c[2], c[1], 2, 2),
            nn.ConvTranspose3d(c[1], c[0], 2, 2),
        ])
        self.dec = nn.ModuleList([ResBlock3D(c[i] * 2, c[i]) for i in range(4)])
        self.head = nn.Conv3d(c[0], n_classes, 1)

    def forward(self, x):
        feats = []
        t = x
        for e in self.enc:
            t = e(t)
            feats.append(t)
        t = self.bott(t)
        for i in range(3, -1, -1):
            t = self.up[3 - i](t)
            t = self.dec[i](torch.cat([t, feats[i]], 1))
        return self.head(t)


def build_3d(name, in_ch, n_classes):
    from monai.networks import nets

    if name == 'unet3d':
        net = nets.UNet(spatial_dims=3, in_channels=in_ch, out_channels=n_classes,
                        channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
                        num_res_units=2)
        return Proj2D(PadCrop3D(net, 16), n_classes)
    if name == 'attunet3d':
        net = nets.AttentionUnet(spatial_dims=3, in_channels=in_ch, out_channels=n_classes,
                                 channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2))
        return Proj2D(PadCrop3D(net, 16), n_classes)
    if name == 'vnet':
        net = nets.VNet(spatial_dims=3, in_channels=in_ch, out_channels=n_classes,
                        dropout_prob_down=0.0, dropout_prob_up=(0.0, 0.0))
        return Proj2D(PadCrop3D(net, 16), n_classes)
    if name == 'segresnet':
        net = nets.SegResNet(spatial_dims=3, in_channels=in_ch,
                             out_channels=n_classes, init_filters=16)
        return Proj2D(PadCrop3D(net, 16), n_classes)
    if name == 'dynunet':
        net = nets.DynUNet(
            spatial_dims=3, in_channels=in_ch, out_channels=n_classes,
            kernel_size=[3, 3, 3, 3], strides=[1, 2, 2, 2],
            upsample_kernel_size=[2, 2, 2], deep_supervision=False)
        return Proj2D(PadCrop3D(net, 16), n_classes)
    if name == 'resunet3d':
        return Proj2D(PadCrop3D(ResUNet3D(in_ch, n_classes), 16), n_classes)
    if name == 'unetr':
        net = nets.UNETR(in_channels=in_ch, out_channels=n_classes,
                         img_size=(128, 96, 96), feature_size=16,
                         hidden_size=768, mlp_dim=3072, num_heads=12,
                         proj_type='conv', norm_name='instance', res_block=True,
                         dropout_rate=0.0)
        return Proj2D(PadCrop3D(net, 32), n_classes)
    if name == 'swinunetr':
        net = nets.SwinUNETR(img_size=(128, 96, 96), in_channels=in_ch,
                             out_channels=n_classes, feature_size=24,
                             use_checkpoint=False)
        return Proj2D(PadCrop3D(net, 32), n_classes)
    raise ValueError(f'3D zoo 里没有 {name}')
