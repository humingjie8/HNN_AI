from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}


def _has_labeled_images(path: Optional[str]) -> bool:
    return bool(path) and os.path.isdir(os.path.join(path, "labeled_images"))


def _resolve_split_root(
    dataroot: str,
    explicit_dir: Optional[str],
    split_kind: str,
) -> str:
    """Resolve train (`train_image_only`) or test (`test`) split directory containing `labeled_images`."""
    candidates: List[str] = []
    if split_kind == "train":
        if explicit_dir:
            candidates.extend([
                explicit_dir,
                os.path.join(explicit_dir, "train_image_only"),
            ])
        candidates.extend([
            os.path.join(dataroot, "clear100-train-image-only", "train_image_only"),
            os.path.join(dataroot, "clear100-train-image-only"),
            os.path.join(dataroot, "train_image_only"),
            os.path.join(dataroot, "clear100", "train_image_only"),
            os.path.join(dataroot, "clear100", "clear100-train-image-only", "train_image_only"),
        ])
    elif split_kind == "test":
        if explicit_dir:
            candidates.extend([
                explicit_dir,
                os.path.join(explicit_dir, "test"),
            ])
        candidates.extend([
            os.path.join(dataroot, "clear100-test", "test"),
            os.path.join(dataroot, "clear100-test"),
            os.path.join(dataroot, "test"),
            os.path.join(dataroot, "clear100", "test"),
            os.path.join(dataroot, "clear100", "clear100-test", "test"),
        ])
    else:
        raise ValueError(f"Unsupported split_kind '{split_kind}'. Expected 'train' or 'test'.")

    for cand in candidates:
        if _has_labeled_images(cand):
            return os.path.abspath(cand)

    searched = "\n  - ".join(os.path.abspath(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate CLEAR-100 '{split_kind}' directory containing 'labeled_images'. Searched:\n  - {searched}"
    )


def _load_class_names(split_root: str) -> List[str]:
    """Load canonical ordered class names from `class_names.txt`, `label_map_dict.json`, or subdirectories."""
    txt_path = os.path.join(split_root, "class_names.txt")
    if os.path.isfile(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
        if names:
            return names

    json_path = os.path.join(split_root, "label_map_dict.json")
    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        if isinstance(mapping, dict) and mapping:
            return [k for k, _ in sorted(mapping.items(), key=lambda item: int(item[1]))]

    labeled_dir = os.path.join(split_root, "labeled_images")
    bucket_dirs = sorted(
        (d.path for d in os.scandir(labeled_dir) if d.is_dir()),
        key=lambda p: os.path.basename(p),
    )
    if not bucket_dirs:
        raise RuntimeError(f"No bucket directories found under {labeled_dir}")
    return sorted(d.name for d in os.scandir(bucket_dirs[0]) if d.is_dir())


def _discover_bucket_ids(train_labeled_dir: str, test_labeled_dir: str) -> List[int]:
    def _int_dirs(root: str) -> set:
        ids = set()
        for entry in os.scandir(root):
            if entry.is_dir() and entry.name.isdigit():
                ids.add(int(entry.name))
        return ids

    common = _int_dirs(train_labeled_dir) & _int_dirs(test_labeled_dir)
    if not common:
        raise RuntimeError(
            f"No overlapping integer bucket directories found between {train_labeled_dir} and {test_labeled_dir}"
        )
    return sorted(common)


def _collect_bucket_samples(
    labeled_images_dir: str,
    bucket_id: int,
    class_to_idx: Dict[str, int],
) -> List[Tuple[str, int]]:
    bucket_dir = os.path.join(labeled_images_dir, str(bucket_id))
    if not os.path.isdir(bucket_dir):
        raise FileNotFoundError(f"CLEAR-100 bucket directory not found: {bucket_dir}")

    samples: List[Tuple[str, int]] = []
    for cls_name in sorted(class_to_idx.keys()):
        cls_dir = os.path.join(bucket_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        label = class_to_idx[cls_name]
        for entry in sorted(os.scandir(cls_dir), key=lambda e: e.name):
            if not entry.is_file():
                continue
            _, ext = os.path.splitext(entry.name)
            if ext.lower() in VALID_IMAGE_EXTS:
                samples.append((entry.path, label))
    return samples


def _cap_samples_balanced(
    samples: List[Tuple[str, int]],
    max_samples: int,
    seed: int,
) -> List[Tuple[str, int]]:
    """Deterministically subsample up to `max_samples` items while preserving class balance."""
    if max_samples <= 0 or len(samples) <= max_samples:
        return samples

    by_cls: Dict[int, List[Tuple[str, int]]] = {}
    for item in samples:
        by_cls.setdefault(item[1], []).append(item)

    rng = np.random.default_rng(seed)
    n_classes = max(1, len(by_cls))
    base_per_cls = max(1, max_samples // n_classes)
    remainder = max(0, max_samples - base_per_cls * n_classes)

    cls_keys = sorted(by_cls.keys())
    rng.shuffle(cls_keys)

    capped: List[Tuple[str, int]] = []
    for idx, cls_id in enumerate(cls_keys):
        items = list(by_cls[cls_id])
        perm = rng.permutation(len(items))
        take = base_per_cls + (1 if idx < remainder else 0)
        for p in perm[:take]:
            capped.append(items[int(p)])

    capped.sort(key=lambda x: (x[1], x[0]))
    return capped


def _stratified_train_val_split(
    samples: List[Tuple[str, int]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Stratified per-class train/val split without external dependencies."""
    if val_ratio <= 0.0:
        return list(samples), []
    if val_ratio >= 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")

    by_cls: Dict[int, List[Tuple[str, int]]] = {}
    for item in samples:
        by_cls.setdefault(item[1], []).append(item)

    rng = np.random.default_rng(seed)
    train_samples: List[Tuple[str, int]] = []
    val_samples: List[Tuple[str, int]] = []

    for cls_id in sorted(by_cls.keys()):
        items = by_cls[cls_id]
        n = len(items)
        if n < 2:
            train_samples.extend(items)
            continue
        n_val = max(1, min(n - 1, int(round(n * val_ratio))))
        perm = rng.permutation(n)
        for i in perm[:n_val]:
            val_samples.append(items[int(i)])
        for i in perm[n_val:]:
            train_samples.append(items[int(i)])

    return train_samples, val_samples


def _interleave_samples_by_class(
    samples: Sequence[Tuple[str, int]],
    seed: int,
) -> List[Tuple[str, int]]:
    """Deterministically interleave samples round-robin across shuffled classes.

    Ensures any prefix truncation (`fisher_max_samples > 0` with `shuffle=False`)
    covers all classes uniformly while remaining identical across compared methods.
    """
    by_cls: Dict[int, List[Tuple[str, int]]] = {}
    for item in samples:
        by_cls.setdefault(item[1], []).append(item)

    rng = np.random.default_rng(seed)
    cls_keys = sorted(by_cls.keys())
    rng.shuffle(cls_keys)

    shuffled_buckets: List[List[Tuple[str, int]]] = []
    max_len = 0
    for cls_id in cls_keys:
        items = list(by_cls[cls_id])
        perm = rng.permutation(len(items))
        shuffled = [items[int(i)] for i in perm]
        shuffled_buckets.append(shuffled)
        if len(shuffled) > max_len:
            max_len = len(shuffled)

    interleaved: List[Tuple[str, int]] = []
    for pos in range(max_len):
        for bucket in shuffled_buckets:
            if pos < len(bucket):
                interleaved.append(bucket[pos])
    return interleaved


class CLEAR100Dataset(Dataset):
    """Picklable image dataset for a single CLEAR-100 temporal bucket."""

    def __init__(self, samples: Sequence[Tuple[str, int]], transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as raw:
            img = raw.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class ThreadedPrefetchLoader:
    """Thread-pool DataLoader drop-in that avoids Windows `spawn` / `shm.dll` failures."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 64,
        shuffle: bool = False,
        drop_last: bool = False,
        num_threads: int = 8,
        pin_memory: bool = False,
        generator: Optional[torch.Generator] = None,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.num_threads = max(1, int(num_threads))
        self.pin_memory = bool(pin_memory)
        self.generator = generator
        self.prefetch_batches = max(2, self.num_threads)

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return math.ceil(n / self.batch_size)

    def _load_batch(self, batch_indices: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        imgs: List[torch.Tensor] = []
        labels: List[int] = []
        for idx in batch_indices:
            img, lbl = self.dataset[idx]
            imgs.append(img)
            labels.append(int(lbl))
        return torch.stack(imgs, dim=0), torch.tensor(labels, dtype=torch.long)

    def __iter__(self):
        n = len(self.dataset)
        if n == 0:
            return
        if self.shuffle:
            indices = torch.randperm(n, generator=self.generator).tolist()
        else:
            indices = list(range(n))

        batches: List[List[int]] = []
        for start in range(0, n, self.batch_size):
            batch = indices[start : start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                continue
            batches.append(batch)

        if not batches:
            return

        pending = deque()
        with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
            try:
                it = iter(batches)
                for _ in range(min(self.prefetch_batches, len(batches))):
                    pending.append(pool.submit(self._load_batch, next(it)))

                while pending:
                    fut = pending.popleft()
                    try:
                        next_batch = next(it)
                        pending.append(pool.submit(self._load_batch, next_batch))
                    except StopIteration:
                        pass

                    x, y = fut.result()
                    if self.pin_memory:
                        x = x.pin_memory()
                        y = y.pin_memory()
                    yield x, y
            finally:
                for fut in pending:
                    fut.cancel()


def _build_transforms(img_size: int, augment: bool):
    resize_size = int(round(img_size * 256 / 224))
    eval_tf = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if augment:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        train_tf = eval_tf
    return train_tf, eval_tf


def get_clear100_loaders(
    dataroot: str = "./data",
    train_dir: Optional[str] = None,
    test_dir: Optional[str] = None,
    batch_size: int = 64,
    img_size: int = 224,
    bucket_ids: Optional[Sequence[int]] = None,
    val_ratio: float = 0.1,
    augment: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    seed: int = 0,
    max_samples_per_bucket: int = 0,
) -> List[Dict]:
    """Build per-domain DataLoaders for CLEAR-100 Domain-Incremental Learning."""
    train_root = _resolve_split_root(dataroot, train_dir, "train")
    test_root = _resolve_split_root(dataroot, test_dir, "test")

    train_labeled_dir = os.path.join(train_root, "labeled_images")
    test_labeled_dir = os.path.join(test_root, "labeled_images")

    train_classes = _load_class_names(train_root)
    test_classes = _load_class_names(test_root)
    if train_classes != test_classes:
        if set(train_classes) != set(test_classes):
            raise ValueError("Train and test CLEAR-100 class lists do not match.")
    class_names = train_classes
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    if bucket_ids is None:
        selected_buckets = _discover_bucket_ids(train_labeled_dir, test_labeled_dir)
    else:
        selected_buckets = [int(b) for b in bucket_ids]

    train_tf, eval_tf = _build_transforms(img_size=int(img_size), augment=bool(augment))
    use_pin = bool(pin_memory) and torch.cuda.is_available()
    workers = max(0, int(num_workers))

    loaders_list: List[Dict] = []
    for task_id, bucket_id in enumerate(selected_buckets):
        full_train_samples = _collect_bucket_samples(train_labeled_dir, bucket_id, class_to_idx)
        test_samples = _collect_bucket_samples(test_labeled_dir, bucket_id, class_to_idx)

        if max_samples_per_bucket > 0:
            full_train_samples = _cap_samples_balanced(
                full_train_samples, int(max_samples_per_bucket), seed=seed + bucket_id
            )
            test_samples = _cap_samples_balanced(
                test_samples, int(max_samples_per_bucket), seed=seed + 1000 + bucket_id
            )

        train_samples, val_samples = _stratified_train_val_split(
            full_train_samples, val_ratio=float(val_ratio), seed=seed + task_id
        )

        fisher_samples = _interleave_samples_by_class(train_samples, seed=seed + 2000 + task_id)
        train_ds = CLEAR100Dataset(train_samples, transform=train_tf)
        fisher_ds = CLEAR100Dataset(fisher_samples, transform=eval_tf)
        test_ds = CLEAR100Dataset(test_samples, transform=eval_tf)

        gen = torch.Generator()
        gen.manual_seed(seed + task_id)

        def _make_loader(ds, shuffle_flag: bool, drop_last_flag: bool, generator=None):
            if workers > 0 and os.name == "nt":
                return ThreadedPrefetchLoader(
                    dataset=ds,
                    batch_size=int(batch_size),
                    shuffle=shuffle_flag,
                    drop_last=drop_last_flag,
                    num_threads=workers,
                    pin_memory=use_pin,
                    generator=generator,
                )
            return DataLoader(
                ds,
                batch_size=int(batch_size),
                shuffle=shuffle_flag,
                drop_last=drop_last_flag,
                num_workers=workers,
                pin_memory=use_pin,
                persistent_workers=False,
                generator=generator,
            )

        train_loader = _make_loader(train_ds, True, bool(drop_last), generator=gen)
        fisher_loader = _make_loader(fisher_ds, False, False)
        test_loader = _make_loader(test_ds, False, False)

        if val_samples:
            val_ds = CLEAR100Dataset(val_samples, transform=eval_tf)
            val_loader = _make_loader(val_ds, False, False)
        else:
            val_loader = test_loader

        loaders_list.append({
            "task_id": task_id,
            "name": f"bucket_{bucket_id:02d}",
            "bucket_id": bucket_id,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "test_loader": test_loader,
            "fisher_loader": fisher_loader,
            "num_classes": len(class_names),
            "class_names": class_names,
            "n_train": len(train_samples),
            "n_val": len(val_samples),
            "n_test": len(test_samples),
        })

    return loaders_list
