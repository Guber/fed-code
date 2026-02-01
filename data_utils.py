# data_utils.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset


def load_mnist_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    return train_data, test_data


def load_cifar_data():
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    test_data = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    return train_data, test_data


def create_client_data(train_data, num_clients: int, seed: int = 0, shuffle: bool = True):
    """
    Create per-client dataset partitions.

    Current strategy: IID split (equal-sized shards).
    - Uses a seeded permutation for reproducibility.
    - Returns a list of torch.utils.data.Subset objects.
    """
    total_data = len(train_data)
    if num_clients <= 0:
        raise ValueError("num_clients must be > 0")
    if total_data == 0:
        return [Subset(train_data, []) for _ in range(num_clients)]

    # Build indices
    indices = torch.arange(total_data)

    if shuffle:
        g = torch.Generator()
        g.manual_seed(seed)
        indices = indices[torch.randperm(total_data, generator=g)]

    # Split indices as evenly as possible
    shard_size = total_data // num_clients
    remainder = total_data % num_clients

    client_subsets = []
    start = 0
    for i in range(num_clients):
        extra = 1 if i < remainder else 0
        end = start + shard_size + extra
        client_indices = indices[start:end].tolist()
        client_subsets.append(Subset(train_data, client_indices))
        start = end

    return client_subsets
