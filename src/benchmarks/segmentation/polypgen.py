import os
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageFile
import torch
import torch.utils.data as data
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


class PolypDataset(data.Dataset):
    """Streaming dataset for multi-center polyp segmentation (PolypGen2021)."""

    @staticmethod
    def _norm_stem(filename: str) -> str:
        stem = os.path.splitext(os.path.basename(filename))[0]
        if stem.endswith("_mask"):
            stem = stem[:-5]
        return stem.rstrip("]")

    def __init__(self, image_root: str, gt_root: str, trainsize: int = 256):
        self.trainsize = int(trainsize)
        valid_exts = (".jpg", ".jpeg", ".png")

        image_files = sorted(
            f for f in os.listdir(image_root) if f.lower().endswith(valid_exts)
        )
        gt_by_stem = {
            self._norm_stem(f): os.path.join(gt_root, f)
            for f in sorted(os.listdir(gt_root))
            if f.lower().endswith(valid_exts)
        }

        self.images: List[str] = []
        self.gts: List[str] = []
        for f in image_files:
            gt_path = gt_by_stem.get(self._norm_stem(f))
            if gt_path is not None:
                self.images.append(os.path.join(image_root, f))
                self.gts.append(gt_path)

        if not self.images:
            raise ValueError(f"No stem-matched image/mask pairs found in {image_root} and {gt_root}")

        self.filter_files()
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

    def __getitem__(self, index: int):
        image = self.rgb_loader(self.images[index])
        gt = self.binary_loader(self.gts[index])
        return self.img_transform(image), self.gt_transform(gt)

    def filter_files(self) -> None:
        assert len(self.images) == len(self.gts), (
            f"Image count ({len(self.images)}) != GT count ({len(self.gts)})"
        )
        images, gts = [], []
        for img_path, gt_path in zip(self.images, self.gts):
            with Image.open(img_path) as img, Image.open(gt_path) as gt:
                if img.size == gt.size:
                    images.append(img_path)
                    gts.append(gt_path)
        self.images = images
        self.gts = gts

    @staticmethod
    def rgb_loader(path: str) -> Image.Image:
        with open(path, "rb") as f:
            return Image.open(f).convert("RGB")

    @staticmethod
    def binary_loader(path: str) -> Image.Image:
        with open(path, "rb") as f:
            return Image.open(f).convert("L")

    def __len__(self) -> int:
        return self.size


def discover_polyp_centers(dataroot: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Recursively discover all subdirectories containing both 'images' and 'masks'."""
    folder_paths: List[Tuple[str, str]] = []
    folder_names: List[str] = []

    for root, dirs, _ in os.walk(dataroot):
        dirs.sort()
        if "images" in dirs and "masks" in dirs:
            folder_paths.append((os.path.join(root, "images"), os.path.join(root, "masks")))
            folder_names.append(os.path.basename(root))

    return folder_paths, folder_names


def get_polypgen_loaders(
    dataroot: str,
    batch_size: int = 8,
    trainsize: int = 256,
    ratio_set: Sequence[float] = (0.8, 0.2, 0.0),
    domain_order: Optional[Sequence[str]] = None,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 1,
) -> List[Dict]:
    """Build per-domain train/val/test/fisher DataLoaders for PolypGen Domain-IL."""
    generator = torch.Generator().manual_seed(seed)
    paths, names = discover_polyp_centers(dataroot)
    if not paths:
        raise FileNotFoundError(
            f"No subdirectories with 'images' and 'masks' found under: {dataroot}"
        )

    pairs = list(zip(names, paths))
    if domain_order:
        name_to_pair = {n: p for n, p in pairs}
        ordered_pairs = []
        for req in domain_order:
            if req not in name_to_pair:
                raise KeyError(
                    f"Requested domain '{req}' not found. Available: {list(name_to_pair.keys())}"
                )
            ordered_pairs.append((req, name_to_pair[req]))
        pairs = ordered_pairs

    train_ratio, val_ratio, test_ratio = ratio_set
    dataset_loaders: List[Dict] = []

    for order, (name, (image_root, gt_root)) in enumerate(pairs):
        dataset = PolypDataset(image_root, gt_root, trainsize=trainsize)
        total_len = len(dataset)
        train_size = int(train_ratio * total_len)
        if float(test_ratio) <= 0.0:
            val_size = total_len - train_size
            test_size = 0
        else:
            val_size = int(val_ratio * total_len)
            test_size = total_len - train_size - val_size

        train_set, val_set, test_set = random_split(
            dataset, [train_size, val_size, test_size], generator=generator
        )
        eval_set = test_set if len(test_set) > 0 else val_set

        effective_drop_last = drop_last and (len(train_set) >= batch_size)
        train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=effective_drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        fisher_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        test_loader = DataLoader(
            eval_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        dataset_loaders.append({
            "task_id": order,
            "name": name,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "test_loader": test_loader,
            "fisher_loader": fisher_loader,
            "image_root": image_root,
            "gt_root": gt_root,
        })

    return dataset_loaders
