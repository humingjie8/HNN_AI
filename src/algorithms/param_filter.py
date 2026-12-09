from typing import Iterable, Iterator, Sequence, Tuple

import torch
import torch.nn as nn


class ParameterFilter:
    """Selects which model parameters are managed by a continual learning algorithm.

    Decouples CL algorithms from benchmark-specific head naming and BatchNorm handling
    (e.g., excluding multi-head `last.` / `heads.` in Class-IL, `resnet.fc` in PraNet,
    or optionally excluding BatchNorm layers in Domain-IL).
    """

    def __init__(
        self,
        ignore_substrings: Sequence[str] = ("last.", "heads.", "resnet.fc"),
        exclude_bn: bool = False,
    ):
        self.ignore_substrings = tuple(ignore_substrings)
        self.exclude_bn = bool(exclude_bn)

    def _collect_bn_param_names(self, model: nn.Module) -> set:
        if not self.exclude_bn:
            return set()
        bn_names = set()
        for mod_name, module in model.named_modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                for p_name, _ in module.named_parameters(recurse=False):
                    full = f"{mod_name}.{p_name}" if mod_name else p_name
                    bn_names.add(full)
        return bn_names

    def is_ignored(self, name: str, bn_names: Iterable[str] = ()) -> bool:
        if name in bn_names:
            return True
        return any(sub in name for sub in self.ignore_substrings)

    def iter_managed_parameters(self, model: nn.Module) -> Iterator[Tuple[str, nn.Parameter]]:
        bn_names = self._collect_bn_param_names(model)
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if self.is_ignored(name, bn_names):
                continue
            yield name, param
