from concurrent.futures import ThreadPoolExecutor
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class KvasirTaskDataset(Dataset):
    """PyTorch Dataset for a single Kvasir task with optional threaded uint8 RAM caching."""

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        img_size: int = 224,
        transform=None,
        cached_images: Optional[List[Image.Image]] = None,
    ):
        self.samples = samples
        self.img_size = img_size
        self.transform = transform
        self.cached_images = cached_images

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        if self.cached_images is not None:
            img = self.cached_images[idx]
        else:
            with Image.open(img_path) as raw:
                img = raw.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _preload_resized_images(samples: List[Tuple[str, int]], img_size: int, max_workers: int = 8) -> List[Image.Image]:
    """Decode and resize images concurrently using threads (avoids Windows spawn/shm.dll issues)."""
    def _load_one(item):
        path, _ = item
        with Image.open(path) as raw:
            return raw.convert("RGB").resize((img_size, img_size), Image.BILINEAR)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_load_one, samples))


def _build_image_index(root_path: str) -> Dict[Tuple[str, str], str]:
    """Index `<root_path>/<finding>/<stem>.<ext>` directly, ignoring duplicate `location/` folder."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    index: Dict[Tuple[str, str], str] = {}
    fallback_by_stem: Dict[str, str] = {}

    if not os.path.isdir(root_path):
        raise FileNotFoundError(f"Kvasir data root not found: {root_path}")

    for entry in sorted(os.scandir(root_path), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        finding = entry.name
        if finding.lower() == "location":
            # `location/` duplicates a subset of anatomical landmark images
            continue
        for f in os.scandir(entry.path):
            if not f.is_file():
                continue
            stem, ext = os.path.splitext(f.name)
            if ext.lower() not in valid_exts:
                continue
            index[(finding, stem)] = f.path
            fallback_by_stem.setdefault(stem, f.path)

    return index, fallback_by_stem


def _resolve_samples(
    df: pd.DataFrame,
    exact_index: Dict[Tuple[str, str], str],
    fallback_by_stem: Dict[str, str],
) -> Tuple[List[Tuple[str, int]], List[str]]:
    """Convert a task DataFrame to `(img_path, local_label)` pairs with sorted finding names."""
    findings = sorted(df["Finding"].unique().tolist())
    finding_to_idx = {name: i for i, name in enumerate(findings)}

    samples: List[Tuple[str, int]] = []
    seen_paths = set()

    for _, row in df.iterrows():
        stem = str(row["Video file"]).strip()
        finding = str(row["Finding"]).strip()
        path = exact_index.get((finding, stem)) or fallback_by_stem.get(stem)
        if path is None or path in seen_paths:
            continue
        seen_paths.add(path)
        samples.append((path, finding_to_idx[finding]))

    return samples, findings


def _stratified_train_val_split(
    samples: List[Tuple[str, int]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Stratified train/val split with safe fallback if any class has < 2 samples."""
    labels = np.array([lbl for _, lbl in samples])
    counts = np.bincount(labels)
    n_samples = len(samples)
    n_classes = len(counts)

    if n_samples < 2:
        return samples, samples

    if np.all(counts >= 2) and int(round(n_samples * val_ratio)) >= n_classes:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx, val_idx = next(splitter.split(np.zeros(n_samples), labels))
    else:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n_samples)
        n_val = max(1, int(round(n_samples * val_ratio)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    return train_samples, val_samples


def _build_transforms(augment: bool):
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    if augment:
        train_tf = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        train_tf = eval_tf

    return train_tf, eval_tf


def get(
    seed: int = 0,
    pc_valid: float = 0.10,
    tasknum: int = 5,
    root_path: str = "dat/labeled-images",
    csv_path: str = "dat/labeled-images/image-labels.csv",
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,
    augment: bool = False,
    max_samples_per_task: int = 0,
    cache_in_ram: bool = True,
):
    """Build the 5-task Kvasir continual learning benchmark with lazy PyTorch DataLoaders.

    Returns:
        data: dict keyed by task id `0..T-1`, each containing:
            - name: task name
            - ncla: number of classes (4)
            - classes: list of Finding names
            - train_loader: shuffled DataLoader for training
            - fisher_loader: deterministic (eval-transform) DataLoader over train split for Fisher
            - valid_loader: DataLoader over validation split
            - n_train / n_valid: sample counts
        taskcla: list of `(task_id, n_classes)` tuples
        inputsize: `[3, img_size, img_size]`
    """
    np_rng = np.random.RandomState(seed)
    py_rng = random.Random(seed)

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Kvasir labels CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    exact_index, fallback_by_stem = _build_image_index(root_path)

    # --- Task construction (3 Upper-GI landmark + Lower-GI non-landmark; 2 Lower-GI landmark + Upper-GI non-landmark) ---
    upper_gi_anatomical = df[(df["Organ"] == "Upper GI") & (df["Classification"] == "anatomical-landmarks")]
    upper_gi_anatomical_findings = sorted(upper_gi_anatomical["Finding"].unique().tolist())

    lower_gi_non_anatomical = df[(df["Organ"] == "Lower GI") & (df["Classification"] != "anatomical-landmarks")]
    lower_gi_non_anatomical_sorted = list(lower_gi_non_anatomical["Finding"].value_counts().index[:9])
    np_rng.shuffle(lower_gi_non_anatomical_sorted)
    lower_gi_sets = [lower_gi_non_anatomical_sorted[i : i + 3] for i in range(0, 9, 3)]

    def create_specific_df(anat_df, non_anat_df, anat_finding, non_anat_findings):
        return pd.concat(
            [
                anat_df[anat_df["Finding"] == anat_finding],
                non_anat_df[non_anat_df["Finding"].isin(non_anat_findings)],
            ],
            ignore_index=True,
        )

    cl_dfs: List[pd.DataFrame] = []
    for i in range(3):
        cl_dfs.append(
            create_specific_df(
                upper_gi_anatomical,
                lower_gi_non_anatomical,
                upper_gi_anatomical_findings[i],
                lower_gi_sets[i],
            )
        )

    lower_gi_anatomical = df[(df["Organ"] == "Lower GI") & (df["Classification"] == "anatomical-landmarks")]
    lower_gi_anatomical_sorted = list(lower_gi_anatomical["Finding"].value_counts().index[:3])

    upper_gi_non_anatomical = df[(df["Organ"] == "Upper GI") & (df["Classification"] != "anatomical-landmarks")]
    upper_gi_non_anatomical_sorted = list(upper_gi_non_anatomical["Finding"].value_counts().index[:9])

    upper_gi_set1 = np_rng.choice(upper_gi_non_anatomical_sorted, 3, replace=False).tolist()
    upper_gi_set2 = np_rng.choice(upper_gi_non_anatomical_sorted, 3, replace=False).tolist()
    upper_gi_sets = [upper_gi_set1, upper_gi_set2]

    for i in range(2):
        cl_dfs.append(
            create_specific_df(
                lower_gi_anatomical,
                upper_gi_non_anatomical,
                lower_gi_anatomical_sorted[i],
                upper_gi_sets[i],
            )
        )

    # Deterministic task ordering controlled by `seed`
    order = list(range(len(cl_dfs)))
    py_rng.shuffle(order)

    max_tasks = len(cl_dfs)
    num_tasks = max_tasks if tasknum is None else min(int(tasknum), max_tasks)

    train_tf, eval_tf = _build_transforms(augment=augment)
    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    data: Dict[object, object] = {}
    taskcla: List[Tuple[int, int]] = []
    inputsize = [3, img_size, img_size]

    print(
        f"Kvasir task order (seed={seed}): {[idx + 1 for idx in order[:num_tasks]]} "
        f"| cache_in_ram={cache_in_ram}"
    )

    for t in range(num_tasks):
        orig_idx = order[t]
        samples, findings = _resolve_samples(cl_dfs[orig_idx], exact_index, fallback_by_stem)

        if max_samples_per_task and max_samples_per_task > 0 and len(samples) > max_samples_per_task:
            # Keep balanced representation across classes when capping for smoke tests
            by_cls: Dict[int, List[Tuple[str, int]]] = {}
            for s in samples:
                by_cls.setdefault(s[1], []).append(s)
            per_cls = max(2, max_samples_per_task // max(1, len(by_cls)))
            capped = []
            for cls_id in sorted(by_cls.keys()):
                cls_items = by_cls[cls_id]
                py_rng.shuffle(cls_items)
                capped.extend(cls_items[:per_cls])
            samples = capped

        train_samples, valid_samples = _stratified_train_val_split(
            samples, val_ratio=pc_valid, seed=seed + t
        )

        train_cache = _preload_resized_images(train_samples, img_size) if cache_in_ram else None
        valid_cache = _preload_resized_images(valid_samples, img_size) if cache_in_ram else None

        train_ds = KvasirTaskDataset(
            train_samples, img_size=img_size, transform=train_tf, cached_images=train_cache
        )
        fisher_ds = KvasirTaskDataset(
            train_samples, img_size=img_size, transform=eval_tf, cached_images=train_cache
        )
        valid_ds = KvasirTaskDataset(
            valid_samples, img_size=img_size, transform=eval_tf, cached_images=valid_cache
        )

        gen = torch.Generator()
        gen.manual_seed(seed + t)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            generator=gen,
        )
        fisher_loader = DataLoader(
            fisher_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=False,
        )
        valid_loader = DataLoader(
            valid_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=False,
        )

        ncla = len(findings)
        data[t] = {
            "name": f"kvasir-task{orig_idx + 1}",
            "ncla": ncla,
            "classes": findings,
            "train_loader": train_loader,
            "fisher_loader": fisher_loader,
            "valid_loader": valid_loader,
            "n_train": len(train_samples),
            "n_valid": len(valid_samples),
        }
        taskcla.append((t, ncla))
        print(
            f"  Task {t} ({data[t]['name']}): train={len(train_samples)}, "
            f"valid={len(valid_samples)}, classes={findings}"
        )

    data["ncla"] = sum(n for _, n in taskcla)
    return data, taskcla, inputsize
