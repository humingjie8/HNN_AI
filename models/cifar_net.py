from typing import Sequence, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_classes_per_task(task_num: int, classes_per_task: Union[int, Sequence[int]]):
    if isinstance(classes_per_task, int):
        return [classes_per_task] * task_num
    classes = list(classes_per_task)
    if len(classes) != task_num:
        raise ValueError(f'len(classes_per_task)={len(classes)} != task_num={task_num}')
    return classes


class AlexNetCIFAR(nn.Module):
    """Lightweight 32x32 AlexNet-style CNN with multi-task heads (matching NMI CL setup)."""

    def __init__(
        self,
        task_num: int = 20,
        classes_per_task: Union[int, Sequence[int]] = 5,
        in_channels: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.task_num = task_num
        head_dims = _normalize_classes_per_task(task_num, classes_per_task)

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=4, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=2, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(min(0.5, dropout + 0.3))

        # 32x32 -> conv1(31) -> pool(15) -> conv2(15) -> pool(7) -> conv3(8) -> pool(4) => 256 * 4 * 4
        self.fc1 = nn.Linear(256 * 4 * 4, 2048)
        self.fc2 = nn.Linear(2048, 2048)
        self.relu = nn.ReLU(inplace=True)

        self.heads = nn.ModuleList([nn.Linear(2048, num_cls) for num_cls in head_dims])

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.pool(self.relu(self.conv1(x))))
        h = self.drop1(self.pool(self.relu(self.conv2(h))))
        h = self.drop2(self.pool(self.relu(self.conv3(h))))
        h = h.flatten(1)
        h = self.drop2(self.relu(self.fc1(h)))
        h = self.drop2(self.relu(self.fc2(h)))
        return h

    def forward(self, x: torch.Tensor, task_id: int = None):
        feat = self.extract_features(x)
        if task_id is not None:
            return self.heads[task_id](feat)
        return [head(feat) for head in self.heads]


class _BasicBlock(nn.Module):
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
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet18CIFAR(nn.Module):
    """Slim ResNet-18 tailored for 32x32 CIFAR inputs with multi-task heads."""

    def __init__(
        self,
        task_num: int = 20,
        classes_per_task: Union[int, Sequence[int]] = 5,
        in_channels: int = 3,
        nf: int = 20,
    ):
        super().__init__()
        self.task_num = task_num
        self.in_planes = nf
        head_dims = _normalize_classes_per_task(task_num, classes_per_task)

        self.conv1 = nn.Conv2d(in_channels, nf, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(nf)
        self.layer1 = self._make_layer(nf, 2, stride=1)
        self.layer2 = self._make_layer(nf * 2, 2, stride=2)
        self.layer3 = self._make_layer(nf * 4, 2, stride=2)
        self.layer4 = self._make_layer(nf * 8, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        feat_dim = nf * 8
        self.heads = nn.ModuleList([nn.Linear(feat_dim, num_cls) for num_cls in head_dims])

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return self.avgpool(out).flatten(1)

    def forward(self, x: torch.Tensor, task_id: int = None):
        feat = self.extract_features(x)
        if task_id is not None:
            return self.heads[task_id](feat)
        return [head(feat) for head in self.heads]
