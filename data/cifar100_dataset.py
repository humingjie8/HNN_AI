from typing import Dict, List, Sequence
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms


# Official CIFAR-100 20 superclasses (5 fine classes each), matching S-CIFAR-100 in NMI 2023.
CIFAR100_SUPERCLASSES = [
    ('aquatic_mammals', ['beaver', 'dolphin', 'otter', 'seal', 'whale']),
    ('fish', ['aquarium_fish', 'flatfish', 'ray', 'shark', 'trout']),
    ('flowers', ['orchid', 'poppy', 'rose', 'sunflower', 'tulip']),
    ('food_containers', ['bottle', 'bowl', 'can', 'cup', 'plate']),
    ('fruit_and_vegetables', ['apple', 'mushroom', 'orange', 'pear', 'sweet_pepper']),
    ('household_electrical_devices', ['clock', 'keyboard', 'lamp', 'telephone', 'television']),
    ('household_furniture', ['bed', 'chair', 'couch', 'table', 'wardrobe']),
    ('insects', ['bee', 'beetle', 'butterfly', 'caterpillar', 'cockroach']),
    ('large_carnivores', ['bear', 'leopard', 'lion', 'tiger', 'wolf']),
    ('large_man_made_outdoor_things', ['bridge', 'castle', 'house', 'road', 'skyscraper']),
    ('large_natural_outdoor_scenes', ['cloud', 'forest', 'mountain', 'plain', 'sea']),
    ('large_omnivores_and_herbivores', ['camel', 'cattle', 'chimpanzee', 'elephant', 'kangaroo']),
    ('medium_sized_mammals', ['fox', 'porcupine', 'possum', 'raccoon', 'skunk']),
    ('non_insect_invertebrates', ['crab', 'lobster', 'snail', 'spider', 'worm']),
    ('people', ['baby', 'boy', 'girl', 'man', 'woman']),
    ('reptiles', ['crocodile', 'dinosaur', 'lizard', 'snake', 'turtle']),
    ('small_mammals', ['hamster', 'mouse', 'rabbit', 'shrew', 'squirrel']),
    ('trees', ['maple_tree', 'oak_tree', 'palm_tree', 'pine_tree', 'willow_tree']),
    ('vehicles_1', ['bicycle', 'bus', 'motorcycle', 'pickup_truck', 'train']),
    ('vehicles_2', ['lawn_mower', 'rocket', 'streetcar', 'tank', 'tractor']),
]

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class _TaskRemappedSubset(Dataset):
    """Subset of a classification dataset with global labels remapped to 0..C-1."""

    def __init__(self, base_dataset: Dataset, indices: Sequence[int], label_map: Dict[int, int]):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        img, target = self.base_dataset[self.indices[idx]]
        return img, self.label_map[int(target)]


def get_cifar100_loaders(
    dataroot: str,
    batchsize: int = 64,
    split: str = 'random',
    task_num: int = 20,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 1,
    shuffle_train: bool = True,
    download: bool = True,
) -> List[Dict]:
    """Build per-task CIFAR-100 DataLoaders for R-CIFAR-100 ('random') or S-CIFAR-100 ('superclass')."""
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])

    train_full = torchvision.datasets.CIFAR100(
        root=dataroot, train=True, download=download, transform=train_transform
    )
    test_full = torchvision.datasets.CIFAR100(
        root=dataroot, train=False, download=download, transform=test_transform
    )

    train_targets = np.asarray(train_full.targets)
    test_targets = np.asarray(test_full.targets)

    rng = np.random.default_rng(seed)
    if split == 'superclass':
        if task_num != 20:
            raise ValueError('S-CIFAR-100 (superclass split) requires task_num=20.')
        class_to_idx = train_full.class_to_idx
        order = rng.permutation(len(CIFAR100_SUPERCLASSES))
        task_specs = []
        for idx in order:
            sc_name, fine_names = CIFAR100_SUPERCLASSES[idx]
            fine_ids = [class_to_idx[name] for name in fine_names]
            task_specs.append((sc_name, fine_ids))
    elif split == 'random':
        if 100 % task_num != 0:
            raise ValueError(f'100 classes must be divisible by task_num={task_num}.')
        classes_per_task = 100 // task_num
        perm = rng.permutation(100)
        task_specs = [
            (f'task_{t:02d}', perm[t * classes_per_task:(t + 1) * classes_per_task].tolist())
            for t in range(task_num)
        ]
    else:
        raise ValueError(f'Unsupported cifar_split: {split}. Use "random" or "superclass".')

    dataset_loaders = []
    for task_name, class_ids in task_specs:
        label_map = {cid: local_id for local_id, cid in enumerate(class_ids)}
        train_idx = np.where(np.isin(train_targets, class_ids))[0]
        test_idx = np.where(np.isin(test_targets, class_ids))[0]

        train_subset = _TaskRemappedSubset(train_full, train_idx, label_map)
        test_subset = _TaskRemappedSubset(test_full, test_idx, label_map)

        train_loader = DataLoader(
            train_subset,
            batch_size=batchsize,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        test_loader = DataLoader(
            test_subset,
            batch_size=batchsize,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        dataset_loaders.append({
            'name': task_name,
            'train_loader': train_loader,
            'val_loader': test_loader,
            'test_loader': test_loader,
            'num_classes': len(class_ids),
            'class_ids': class_ids,
        })

    return dataset_loaders
