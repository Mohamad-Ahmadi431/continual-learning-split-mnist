import torch
from torchvision import datasets, transforms


# Load MNIST
transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


# Define tasks
tasks = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [8, 9]
]


# Separate training data for each task
for i, classes in enumerate(tasks):

    indices = [
        index for index, label in enumerate(train_data.targets)
        if label.item() in classes
    ]

    print(f"Task {i+1}: Classes {classes}")
    print(f"Number of samples: {len(indices)}")