import torch
from torchvision import datasets, transforms

# تبدیل تصویر به Tensor
transform = transforms.ToTensor()

# دریافت مجموعه داده آموزشی
train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# دریافت مجموعه داده آزمایشی
test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))

# نمایش یک نمونه
image, label = train_data[0]

print("Image shape:", image.shape)
print("Label:", label)