"""Pure-CNN multi-head classification backbones for CIFAR-100 / Kvasir / ImageNet32.

Unifies:
  - `AGSNet_CNN` / `AGSNet_CNN_Optimized` (from `vo2_sim_kvasir/models/ags_cnn.py`)
  - `ResNet18_GN_32`                      (from `vo2_sim_kvasir/models/resnet_gn.py`)
  - `AlexNetCIFAR` & `ResNet18CIFAR`      (from original `HNN_AI/models/cifar_net.py`)

All models share the exact same forward signature:
    `model(x, task_id=t)` -> logits for task `t`
    `model(x)`            -> list of logits for all heads
and expose heads via `self.last` ModuleList for consistent parameter filtering.
"""

from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.registry import MODEL_REGISTRY


def _normalize_taskcla(
    taskcla_or_num: Union[int, Sequence[Tuple[int, int]]],
    classes_per_task: Union[int, Sequence[int]] = 5,
) -> Sequence[Tuple[int, int]]:
    if isinstance(taskcla_or_num, int):
        if isinstance(classes_per_task, int):
            return [(t, classes_per_task) for t in range(taskcla_or_num)]
        return [(t, int(c)) for t, c in enumerate(classes_per_task)]
    return [(int(t), int(c)) for t, c in taskcla_or_num]


def _make_gn(num_channels: int, max_groups: int = 16) -> nn.GroupNorm:
    groups = min(int(max_groups), num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=num_channels)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = False, gn_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True)
        self.act2 = nn.ReLU(inplace=True)
        self.norm = nn.BatchNorm2d(out_ch) if use_bn else _make_gn(out_ch, max(1, min(gn_groups, out_ch // 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.act2(self.conv2(self.act1(self.conv1(x)))))


@MODEL_REGISTRY.register("agsnet_cnn", "ags_cnn")
class AGSNetCNN(nn.Module):
    """6-block pure-CNN continual learning backbone with GroupNorm + AdaptiveAvgPool."""

    def __init__(
        self,
        inputsize=(3, 32, 32),
        taskcla=((0, 5),),
        base_nc: int = 32,
        hidden_dim: int = 128,
        use_bn_blocks: int = 1,
        pool_out: int = 4,
        gn_groups: int = 8,
        drop_conv: float = 0.15,
        drop_fc: float = 0.5,
    ):
        super().__init__()
        ncha = inputsize[0]
        self.taskcla = list(_normalize_taskcla(taskcla))
        self.nc = int(base_nc)
        self.hidden_dim = int(hidden_dim)
        self.pool_out = int(pool_out)

        self.block1 = ConvBlock(ncha, self.nc, use_bn=(use_bn_blocks >= 1), gn_groups=gn_groups)
        self.block2 = ConvBlock(self.nc, self.nc, use_bn=(use_bn_blocks >= 2), gn_groups=gn_groups)
        self.pool = nn.MaxPool2d(2, 2)
        self.drop_small = nn.Dropout(drop_conv)

        self.block3 = ConvBlock(self.nc, self.nc * 2, use_bn=(use_bn_blocks >= 3), gn_groups=gn_groups)
        self.block4 = ConvBlock(self.nc * 2, self.nc * 2, use_bn=(use_bn_blocks >= 4), gn_groups=gn_groups)
        self.block5 = ConvBlock(self.nc * 2, self.nc * 4, use_bn=(use_bn_blocks >= 5), gn_groups=gn_groups)
        self.block6 = ConvBlock(self.nc * 4, self.nc * 4, use_bn=(use_bn_blocks >= 6), gn_groups=gn_groups)

        self.adapt_pool = nn.AdaptiveAvgPool2d((self.pool_out, self.pool_out))
        flat_dim = self.nc * 4 * self.pool_out * self.pool_out

        self.fc = nn.Linear(flat_dim, self.hidden_dim)
        self.fc_norm = nn.LayerNorm(self.hidden_dim)
        self.fc_act = nn.ReLU(inplace=True)
        self.fc_drop = nn.Dropout(drop_fc)

        self.last = nn.ModuleList([nn.Linear(self.hidden_dim, n) for _, n in self.taskcla])

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop_small(self.pool(self.block2(self.block1(x))))
        x = self.drop_small(self.pool(self.block4(self.block3(x))))
        x = self.drop_small(self.pool(self.block6(self.block5(x))))
        x = torch.flatten(self.adapt_pool(x), 1)
        return self.fc_drop(self.fc_act(self.fc_norm(self.fc(x))))

    def forward(self, x: torch.Tensor, task_id: int = None):
        feat = self.extract_features(x)
        if task_id is not None:
            return self.last[task_id](feat)
        return [head(feat) for head in self.last]


class _BasicBlockGN(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, gn_groups: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _make_gn(planes, gn_groups)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _make_gn(planes, gn_groups)
        self.act2 = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                _make_gn(planes, gn_groups),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out)) + self.shortcut(x)
        return self.act2(out)


@MODEL_REGISTRY.register("resnet18_gn", "resnet18_gn_32")
class ResNet18GN32(nn.Module):
    """32x32-adapted ResNet-18 with GroupNorm (no BN running-stat drift across long CL streams)."""

    def __init__(
        self,
        inputsize=(3, 32, 32),
        taskcla=((0, 5),),
        base_nc: int = 64,
        gn_groups: int = 16,
        drop_fc: float = 0.0,
    ):
        super().__init__()
        ncha = inputsize[0]
        self.taskcla = list(_normalize_taskcla(taskcla))
        self.base_nc = int(base_nc)
        self.gn_groups = int(gn_groups)
        self.in_planes = self.base_nc

        self.conv1 = nn.Conv2d(ncha, self.base_nc, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn1 = _make_gn(self.base_nc, self.gn_groups)
        self.act1 = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(self.base_nc, 2, stride=1)
        self.layer2 = self._make_layer(self.base_nc * 2, 2, stride=2)
        self.layer3 = self._make_layer(self.base_nc * 4, 2, stride=2)
        self.layer4 = self._make_layer(self.base_nc * 8, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feat_dim = self.base_nc * 8
        self.fc_drop = nn.Dropout(drop_fc) if drop_fc > 0.0 else nn.Identity()
        self.last = nn.ModuleList([nn.Linear(self.feat_dim, n) for _, n in self.taskcla])
        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(_BasicBlockGN(self.in_planes, planes, stride=s, gn_groups=self.gn_groups))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.gn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc_drop(torch.flatten(self.avgpool(x), 1))

    def forward(self, x: torch.Tensor, task_id: int = None):
        feat = self.extract_features(x)
        if task_id is not None:
            return self.last[task_id](feat)
        return [head(feat) for head in self.last]


@MODEL_REGISTRY.register("alexnet_cifar")
class AlexNetCIFAR(nn.Module):
    """Lightweight 32x32 AlexNet-style CNN with multi-task heads (`self.last`)."""

    def __init__(self, inputsize=(3, 32, 32), taskcla=((0, 5),), dropout: float = 0.2):
        super().__init__()
        ncha = inputsize[0]
        self.taskcla = list(_normalize_taskcla(taskcla))

        self.conv1 = nn.Conv2d(ncha, 64, kernel_size=4, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=2, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.adapt_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(min(0.5, dropout + 0.3))
        self.fc1 = nn.Linear(256 * 4 * 4, 2048)
        self.fc2 = nn.Linear(2048, 2048)
        self.relu = nn.ReLU(inplace=True)
        self.last = nn.ModuleList([nn.Linear(2048, n) for _, n in self.taskcla])

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.pool(self.relu(self.conv1(x))))
        h = self.drop1(self.pool(self.relu(self.conv2(h))))
        h = self.drop2(self.adapt_pool(self.relu(self.conv3(h))))
        h = h.flatten(1)
        h = self.drop2(self.relu(self.fc1(h)))
        h = self.drop2(self.relu(self.fc2(h)))
        return h

    def forward(self, x: torch.Tensor, task_id: int = None):
        feat = self.extract_features(x)
        if task_id is not None:
            return self.last[task_id](feat)
        return [head(feat) for head in self.last]


class _BasicBlockBN(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out)) + self.shortcut(x)
        return F.relu(out)


@MODEL_REGISTRY.register("resnet18_cifar")
class ResNet18CIFAR(nn.Module):
    """Slim ResNet-18 (nf=20) tailored for 32x32 CIFAR inputs with multi-task heads."""

    def __init__(self, inputsize=(3, 32, 32), taskcla=((0, 5),), nf: int = 20):
        super().__init__()
        ncha = inputsize[0]
        self.taskcla = list(_normalize_taskcla(taskcla))
        self.in_planes = int(nf)

        self.conv1 = nn.Conv2d(ncha, self.in_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.layer1 = self._make_layer(nf, 2, stride=1)
        self.layer2 = self._make_layer(nf * 2, 2, stride=2)
        self.layer3 = self._make_layer(nf * 4, 2, stride=2)
        self.layer4 = self._make_layer(nf * 8, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.last = nn.ModuleList([nn.Linear(nf * 8, n) for _, n in self.taskcla])

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(_BasicBlockBN(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        return self.avgpool(out).flatten(1)

    def forward(self, x: torch.Tensor, task_id: int = None):
        feat = self.extract_features(x)
        if task_id is not None:
            return self.last[task_id](feat)
        return [head(feat) for head in self.last]
