"""
dataset.py

PyTorch Dataset, DataLoader, and fast in-memory/GPU tensor batcher around the
preprocessed climate tensors.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ClimateDataset(Dataset):
    def __init__(self, processed_dir: str, split: str = "train"):
        data_path = os.path.join(processed_dir, split, "data.npy")
        labels_path = os.path.join(processed_dir, split, "labels.npy")

        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"'{data_path}' not found. Run src/data_preprocessing.py "
                f"or src/create_dummy_data.py first."
            )
        self.data = np.load(data_path)  # (N, C, H, W), normalized to [-1, 1]

        if os.path.exists(labels_path):
            self.labels = np.load(labels_path).astype(np.int64)
        else:
            print(f"[warn] '{labels_path}' not found — using all-zero month labels.")
            self.labels = np.zeros(self.data.shape[0], dtype=np.int64)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        field = torch.from_numpy(self.data[idx]).float()
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return field, label


class FastTensorBatcher:
    """
    High-throughput in-memory (optionally GPU-resident) batch iterator.
    Eliminates DataLoader worker spawn and CPU->GPU copy overhead per batch when
    the climate tensor fits comfortably in memory (<= 512 MB).
    """

    def __init__(
        self,
        processed_dir: str,
        split: str = "train",
        batch_size: int = 64,
        shuffle: bool = True,
        device: torch.device = torch.device("cpu"),
        max_gpu_cache_mb: float = 512.0,
    ):
        ds = ClimateDataset(processed_dir, split)
        self.batch_size = min(batch_size, len(ds))
        self.shuffle = shuffle
        self.n_samples = len(ds)

        data_tensor = torch.from_numpy(ds.data).float()
        labels_tensor = torch.from_numpy(ds.labels).long()

        size_mb = (data_tensor.numel() * data_tensor.element_size()) / (1024 ** 2)
        self.on_device = device.type == "cuda" and size_mb <= max_gpu_cache_mb
        if self.on_device:
            self.data = data_tensor.to(device)
            self.labels = labels_tensor.to(device)
            self.device = device
        else:
            self.data = data_tensor
            self.labels = labels_tensor
            self.device = device

    def __len__(self):
        return max(1, self.n_samples // self.batch_size)

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(self.n_samples, device=self.data.device)
        else:
            perm = torch.arange(self.n_samples, device=self.data.device)

        n_full = (self.n_samples // self.batch_size) * self.batch_size
        if n_full == 0:
            yield self.data.to(self.device), self.labels.to(self.device)
            return

        for start in range(0, n_full, self.batch_size):
            idx = perm[start:start + self.batch_size]
            batch_x = self.data[idx]
            batch_y = self.labels[idx]
            if not self.on_device:
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)
            yield batch_x, batch_y


def get_dataloader(
    processed_dir: str,
    split: str,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
):
    dataset = ClimateDataset(processed_dir, split)
    effective_batch = min(batch_size, len(dataset))
    return DataLoader(
        dataset,
        batch_size=effective_batch,
        shuffle=shuffle,
        drop_last=(len(dataset) >= effective_batch),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
