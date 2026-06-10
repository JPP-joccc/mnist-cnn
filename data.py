"""MNIST 数据加载与预处理"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_mnist_transforms():
    """与 MNIST 官方数据一致的归一化"""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def get_inference_transform():
    """单张图片推理时使用相同归一化"""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def load_datasets(
    data_dir: Union[str, Path] = "./data",
    val_ratio: float = 0.1,
    download: bool = True,
):
    """
    加载 MNIST 并划分训练 / 验证 / 测试集。

    - 官方测试集 10000 张作为 test
    - 官方训练集按 val_ratio 划出验证集
    """
    data_dir = Path(data_dir)
    transform = get_mnist_transforms()

    full_train = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=download,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=download,
        transform=transform,
    )

    val_size = int(len(full_train) * val_ratio)
    train_size = len(full_train) - val_size
    train_dataset, val_dataset = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    return train_dataset, val_dataset, test_dataset


def create_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size: int = 64,
    num_workers: int = 0,
):
    """创建 DataLoader"""
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader
