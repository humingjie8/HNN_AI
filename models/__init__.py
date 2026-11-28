from .cifar_net import AlexNetCIFAR, ResNet18CIFAR
from .pranet_cl import PraNet
from .unet import UNET


def build_model(model_name: str, task_num: int, **kwargs):
    name = model_name.lower()
    if name == 'pranet':
        return PraNet(task_num=task_num, **kwargs)
    if name == 'unet':
        return UNET(task_num=task_num, in_channels=3, out_channels=1, **kwargs)
    if name == 'alexnet_cifar':
        return AlexNetCIFAR(task_num=task_num, **kwargs)
    if name == 'resnet18_cifar':
        return ResNet18CIFAR(task_num=task_num, **kwargs)
    raise ValueError(f'Unsupported model: {model_name}')


__all__ = ['PraNet', 'UNET', 'AlexNetCIFAR', 'ResNet18CIFAR', 'build_model']
