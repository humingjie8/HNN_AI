import os
import pickle
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# Standard ImageNet-32x32 RGB channel statistics (Chrabaszcz et al., 2017)
IMAGENET32_MEAN = (0.4811, 0.4575, 0.4079)
IMAGENET32_STD = (0.2604, 0.2532, 0.2682)


class FastTensorBatchLoader:
    """High-throughput tensor mini-batch loader for 32x32 uint8 image tensors.

    Avoids per-sample Python/PIL overhead on Windows (num_workers=0) by slicing
    whole uint8 mini-batches and performing vectorized normalization + optional
    RandomCrop(32, pad=4) and RandomHorizontalFlip(p=0.5) directly on target device.
    """

    def __init__(
        self,
        images_uint8: torch.Tensor,
        labels_long: torch.Tensor,
        batch_size: int = 128,
        shuffle: bool = False,
        augment: bool = False,
        drop_last: bool = False,
        seed: int = 0,
        device: Optional[torch.device] = None,
        mean: Tuple[float, float, float] = IMAGENET32_MEAN,
        std: Tuple[float, float, float] = IMAGENET32_STD,
        crop_pad: int = 4,
    ):
        assert images_uint8.ndim == 4 and images_uint8.shape[1:] == (3, 32, 32)
        self.x = images_uint8.contiguous()
        self.y = labels_long.contiguous()
        self.n = int(self.x.size(0))
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.augment = bool(augment)
        self.drop_last = bool(drop_last) and (self.n >= self.batch_size)
        self.crop_pad = int(crop_pad)
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.generator = torch.Generator()
        self.generator.manual_seed(int(seed))

        self.mean = torch.tensor(mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._grid_32 = torch.arange(32, dtype=torch.long, device=self.device)
        self._c_idx = torch.arange(3, dtype=torch.long, device=self.device)

    def __len__(self) -> int:
        if self.n == 0:
            return 0
        if self.drop_last:
            return self.n // self.batch_size
        return (self.n + self.batch_size - 1) // self.batch_size

    def _augment_batch(self, xb: torch.Tensor) -> torch.Tensor:
        """Vectorized per-sample RandomCrop(32, pad) + RandomHorizontalFlip(0.5)."""
        bsz = xb.size(0)
        pad = self.crop_pad
        if pad > 0:
            padded = F.pad(xb, (pad, pad, pad, pad), mode="constant", value=0.0)
            max_off = 2 * pad + 1
            top = torch.randint(0, max_off, (bsz,), generator=self.generator).to(
                self.device, non_blocking=True
            )
            left = torch.randint(0, max_off, (bsz,), generator=self.generator).to(
                self.device, non_blocking=True
            )
            rows = top[:, None, None] + self._grid_32[None, :, None]
            cols = left[:, None, None] + self._grid_32[None, None, :]
            b_idx = torch.arange(bsz, device=self.device)[:, None, None, None]
            c_idx = self._c_idx[None, :, None, None]
            xb = padded[b_idx, c_idx, rows[:, None, :, :], cols[:, None, :, :]]

        flip_mask = (torch.rand(bsz, generator=self.generator) < 0.5).to(
            self.device, non_blocking=True
        )
        if flip_mask.any():
            xb[flip_mask] = xb[flip_mask].flip(-1)
        return xb

    def __iter__(self):
        if self.n == 0:
            return

        if self.shuffle:
            perm = torch.randperm(self.n, generator=self.generator)
        else:
            perm = None

        limit = (self.n // self.batch_size) * self.batch_size if self.drop_last else self.n
        for start in range(0, limit, self.batch_size):
            end = min(start + self.batch_size, self.n)
            if perm is not None:
                idx = perm[start:end]
                xb_u8 = self.x[idx]
                yb = self.y[idx]
            else:
                xb_u8 = self.x[start:end]
                yb = self.y[start:end]

            xb = xb_u8.to(self.device, non_blocking=True).to(torch.float32).div_(255.0)
            if self.augment:
                xb = self._augment_batch(xb)
            xb.sub_(self.mean).div_(self.std)
            yb = yb.to(self.device, non_blocking=True)
            yield xb, yb


def _resolve_train_batch_paths(root_path: str) -> List[str]:
    candidates = [
        os.path.join(root_path, "Imagenet32_train"),
        root_path,
    ]
    for base in candidates:
        paths = [os.path.join(base, f"train_data_batch_{i}") for i in range(1, 11)]
        if all(os.path.isfile(p) for p in paths):
            return paths
    raise FileNotFoundError(
        f"Could not find train_data_batch_1..10 under '{root_path}' or '{os.path.join(root_path, 'Imagenet32_train')}'"
    )


def _load_val_dict(root_path: str) -> dict:
    direct_candidates = [
        os.path.join(root_path, "Imagenet32_val", "val_data"),
        os.path.join(root_path, "val_data"),
    ]
    for p in direct_candidates:
        if os.path.isfile(p):
            with open(p, "rb") as f:
                return pickle.load(f)

    zip_path = os.path.join(root_path, "Imagenet32_val.zip")
    if os.path.isfile(zip_path):
        extract_dir = os.path.join(root_path, "Imagenet32_val")
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        val_file = os.path.join(extract_dir, "val_data")
        if os.path.isfile(val_file):
            with open(val_file, "rb") as f:
                return pickle.load(f)
        # Fallback: load first entry directly from zip
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open(zf.infolist()[0]) as f:
                return pickle.load(f)

    raise FileNotFoundError(
        f"Could not find ImageNet-32 validation data under '{root_path}' "
        f"(checked Imagenet32_val/val_data, val_data, and Imagenet32_val.zip)."
    )


def _append_grouped_by_task(
    x_flat: np.ndarray,
    y_zero_based: np.ndarray,
    task_lut: np.ndarray,
    local_lut: np.ndarray,
    per_task_x: List[List[np.ndarray]],
    per_task_y: List[List[np.ndarray]],
) -> None:
    """Group a flat (N, 3072) uint8 batch by task id and append slices to per-task buffers."""
    t_ids = task_lut[y_zero_based]
    keep = t_ids >= 0
    if not np.all(keep):
        x_flat = x_flat[keep]
        y_zero_based = y_zero_based[keep]
        t_ids = t_ids[keep]
    if len(t_ids) == 0:
        return

    local_y = local_lut[y_zero_based]
    order = np.argsort(t_ids, kind="mergesort")
    t_sorted = t_ids[order]
    x_sorted = x_flat[order]
    y_sorted = local_y[order]

    unique_t, start_idx = np.unique(t_sorted, return_index=True)
    end_idx = np.append(start_idx[1:], len(t_sorted))
    for t_val, s, e in zip(unique_t, start_idx, end_idx):
        per_task_x[int(t_val)].append(x_sorted[s:e])
        per_task_y[int(t_val)].append(y_sorted[s:e])


def _cap_balanced_samples(
    x: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    n_classes: int,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray]:
    if max_samples <= 0 or len(y) <= max_samples:
        return x, y
    per_cls = max(1, max_samples // max(1, n_classes))
    picked_indices = []
    for c in range(n_classes):
        idx = np.flatnonzero(y == c)
        if len(idx) > per_cls:
            idx = rng.choice(idx, size=per_cls, replace=False)
        picked_indices.append(idx)
    all_idx = np.concatenate(picked_indices)
    rng.shuffle(all_idx)
    return x[all_idx], y[all_idx]


def get(
    seed: int = 0,
    tasknum: int = 100,
    classes_per_task: int = 10,
    root_path: str = r"D:\data\imagenet_32",
    batch_size: int = 128,
    eval_batch_size: int = 256,
    augment: bool = True,
    max_samples_per_task: int = 0,
    device: Optional[torch.device] = None,
):
    """Build Split-ImageNet-32 continual learning benchmark (up to 1,000 classes).

    Default configuration: 100 tasks x 10 classes/task = 1,000 ImageNet classes.
    Uses official ImageNet-32 train batches (1,281,167 images) and validation split
    (50,000 images, 50/class) cached as compact uint8 tensors in RAM.
    """
    total_classes = 1000
    classes_per_task = int(classes_per_task)
    if classes_per_task < 2 or classes_per_task > total_classes:
        raise ValueError(f"classes_per_task must be in [2, {total_classes}], got {classes_per_task}")

    max_tasks = total_classes // classes_per_task
    num_tasks = max_tasks if (tasknum is None or int(tasknum) <= 0) else min(int(tasknum), max_tasks)
    if num_tasks * classes_per_task > total_classes:
        raise ValueError(
            f"Requested {num_tasks} tasks x {classes_per_task} classes exceeds {total_classes} ImageNet classes."
        )

    rng = np.random.RandomState(int(seed))
    class_perm = rng.permutation(total_classes)

    task_lut = np.full(total_classes, -1, dtype=np.int32)
    local_lut = np.full(total_classes, -1, dtype=np.int64)
    task_class_lists: List[List[int]] = []

    for t in range(num_tasks):
        cls_slice = class_perm[t * classes_per_task : (t + 1) * classes_per_task].tolist()
        task_class_lists.append(cls_slice)
        for local_idx, global_cls in enumerate(cls_slice):
            task_lut[global_cls] = t
            local_lut[global_cls] = local_idx

    per_task_train_x: List[List[np.ndarray]] = [[] for _ in range(num_tasks)]
    per_task_train_y: List[List[np.ndarray]] = [[] for _ in range(num_tasks)]
    per_task_val_x: List[List[np.ndarray]] = [[] for _ in range(num_tasks)]
    per_task_val_y: List[List[np.ndarray]] = [[] for _ in range(num_tasks)]

    batch_paths = _resolve_train_batch_paths(root_path)
    print(
        f"Loading Split-ImageNet-32 from {root_path} | "
        f"tasks={num_tasks} x {classes_per_task} classes = {num_tasks * classes_per_task} classes | "
        f"seed={seed} | augment={augment}"
    )

    for p in batch_paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        x_flat = np.asarray(d["data"], dtype=np.uint8)
        y_zero = np.asarray(d["labels"], dtype=np.int64) - 1
        _append_grouped_by_task(
            x_flat, y_zero, task_lut, local_lut, per_task_train_x, per_task_train_y
        )

    val_dict = _load_val_dict(root_path)
    val_x_flat = np.asarray(val_dict["data"], dtype=np.uint8)
    val_y_zero = np.asarray(val_dict["labels"], dtype=np.int64) - 1
    _append_grouped_by_task(
        val_x_flat, val_y_zero, task_lut, local_lut, per_task_val_x, per_task_val_y
    )

    data: Dict[object, object] = {}
    taskcla: List[Tuple[int, int]] = []
    inputsize = [3, 32, 32]
    total_train_count = 0
    total_val_count = 0

    for t in range(num_tasks):
        tx = np.concatenate(per_task_train_x[t], axis=0)
        ty = np.concatenate(per_task_train_y[t], axis=0)
        per_task_train_x[t].clear()
        per_task_train_y[t].clear()

        if max_samples_per_task and max_samples_per_task > 0:
            tx, ty = _cap_balanced_samples(
                tx, ty, int(max_samples_per_task), classes_per_task, rng
            )

        vx = np.concatenate(per_task_val_x[t], axis=0)
        vy = np.concatenate(per_task_val_y[t], axis=0)
        per_task_val_x[t].clear()
        per_task_val_y[t].clear()

        tx_tensor = torch.from_numpy(tx.reshape(-1, 3, 32, 32))
        ty_tensor = torch.from_numpy(ty.astype(np.int64, copy=False))
        vx_tensor = torch.from_numpy(vx.reshape(-1, 3, 32, 32))
        vy_tensor = torch.from_numpy(vy.astype(np.int64, copy=False))

        train_loader = FastTensorBatchLoader(
            tx_tensor,
            ty_tensor,
            batch_size=batch_size,
            shuffle=True,
            augment=augment,
            drop_last=True,
            seed=seed + t,
            device=device,
        )
        fisher_loader = FastTensorBatchLoader(
            tx_tensor,
            ty_tensor,
            batch_size=eval_batch_size,
            shuffle=False,
            augment=False,
            drop_last=True,
            seed=seed + t,
            device=device,
        )
        valid_loader = FastTensorBatchLoader(
            vx_tensor,
            vy_tensor,
            batch_size=eval_batch_size,
            shuffle=False,
            augment=False,
            seed=seed + t,
            device=device,
        )

        n_tr = len(ty_tensor)
        n_va = len(vy_tensor)
        total_train_count += n_tr
        total_val_count += n_va

        data[t] = {
            "name": f"in32-task{t + 1:03d}",
            "ncla": classes_per_task,
            "classes": task_class_lists[t],
            "train_loader": train_loader,
            "fisher_loader": fisher_loader,
            "valid_loader": valid_loader,
            "n_train": n_tr,
            "n_valid": n_va,
        }
        taskcla.append((t, classes_per_task))

    data["ncla"] = sum(n for _, n in taskcla)
    print(
        f"ImageNet-32 ready: {num_tasks} tasks | total train={total_train_count:,}, "
        f"total valid={total_val_count:,} | avg train/task={total_train_count / num_tasks:.1f}, "
        f"valid/task={total_val_count / num_tasks:.1f}"
    )
    return data, taskcla, inputsize
