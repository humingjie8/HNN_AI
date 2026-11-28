import os
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageFile
import torch
import torch.utils.data as data
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

VALID_EXTS = ('.jpg', '.jpeg', '.png')


class PolypDataset(data.Dataset):
    """Paired RGB image + binary mask dataset for polyp segmentation."""

    def __init__(self, image_root: str, gt_root: str, trainsize: int):
        self.trainsize = trainsize
        self.images = sorted(
            os.path.join(image_root, f)
            for f in os.listdir(image_root)
            if f.lower().endswith(VALID_EXTS)
        )
        self.gts = sorted(
            os.path.join(gt_root, f)
            for f in os.listdir(gt_root)
            if f.lower().endswith(VALID_EXTS)
        )
        self._filter_files()
        self.size = len(self.images)

        self.img_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.gt_transform = transforms.Compose([
            transforms.Resize((self.trainsize, self.trainsize)),
            transforms.ToTensor(),
        ])

    def _filter_files(self) -> None:
        if len(self.images) != len(self.gts):
            raise ValueError(
                f'Image count ({len(self.images)}) != mask count ({len(self.gts)})'
            )
        valid_images, valid_gts = [], []
        for img_path, gt_path in zip(self.images, self.gts):
            with Image.open(img_path) as img, Image.open(gt_path) as gt:
                if img.size == gt.size:
                    valid_images.append(img_path)
                    valid_gts.append(gt_path)
        self.images = valid_images
        self.gts = valid_gts

    @staticmethod
    def _rgb_loader(path: str) -> Image.Image:
        with open(path, 'rb') as f:
            return Image.open(f).convert('RGB')

    @staticmethod
    def _binary_loader(path: str) -> Image.Image:
        with open(path, 'rb') as f:
            return Image.open(f).convert('L')

    def __getitem__(self, index: int):
        image = self.img_transform(self._rgb_loader(self.images[index]))
        gt = self.gt_transform(self._binary_loader(self.gts[index]))
        return image, gt

    def __len__(self) -> int:
        return self.size


def get_image_mask_folder_paths(dataroot: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Discover all subfolders under `dataroot` that contain both `images/` and `masks/`."""
    discovered = []
    for root, dirs, _ in os.walk(dataroot):
        dirs.sort()
        if 'images' in dirs and 'masks' in dirs:
            image_folder = os.path.join(root, 'images')
            mask_folder = os.path.join(root, 'masks')
            folder_name = os.path.basename(root)
            discovered.append((folder_name, image_folder, mask_folder))

    discovered.sort(key=lambda item: item[0])
    folder_paths = [(img, msk) for _, img, msk in discovered]
    folder_names = [name for name, _, _ in discovered]
    return folder_paths, folder_names


def get_loaders(
    dataroot: str,
    batchsize: int,
    trainsize: int,
    ratio_set: Sequence[float],
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 1,
    shuffle_train: bool = True,
    drop_last_train: bool = True,
) -> List[Dict]:
    """Build per-task train/val/test DataLoaders for continual learning."""
    if not os.path.isdir(dataroot):
        raise FileNotFoundError(f'Dataset root directory not found: {dataroot}')

    paths, names = get_image_mask_folder_paths(dataroot)
    if not paths:
        raise ValueError(f'No subfolders with both images/ and masks/ found in: {dataroot}')

    train_ratio, val_ratio, _ = ratio_set
    dataset_loaders = []

    for (image_root, gt_root), name in zip(paths, names):
        dataset = PolypDataset(image_root, gt_root, trainsize)
        n_total = len(dataset)
        train_size = int(train_ratio * n_total)
        val_size = int(val_ratio * n_total)
        test_size = n_total - train_size - val_size

        generator = torch.Generator().manual_seed(seed)
        train_set, val_set, test_set = random_split(
            dataset, [train_size, val_size, test_size], generator=generator
        )

        effective_drop_last = drop_last_train and (len(train_set) >= batchsize)
        train_loader = DataLoader(
            train_set,
            batch_size=batchsize,
            shuffle=shuffle_train,
            drop_last=effective_drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_set,
            batch_size=batchsize,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=batchsize,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        dataset_loaders.append({
            'name': name,
            'train_loader': train_loader,
            'val_loader': val_loader,
            'test_loader': test_loader,
        })

    return dataset_loaders
