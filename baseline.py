import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import torch.optim as optim

import random
import time

torch.manual_seed(42)
random.seed(42)

# Device
device = torch.device("cpu")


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


# Create Neural Network
class DigitClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.network(x)


model = DigitClassifier().to(device)

# Calculate model parameters and memory
total_params = sum(p.numel() for p in model.parameters())

model_memory = sum(
    p.numel() * p.element_size()
    for p in model.parameters()
)

print("\nModel Information:")
print("Total Parameters:", total_params)
print(f"Model Memory: {model_memory / 1024:.2f} KB")
print(f"Model Memory: {model_memory / (1024 ** 2):.4f} MB")

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# Create task datasets
def get_task_data(dataset, classes):

    indices = [
        i for i, label in enumerate(dataset.targets)
        if label.item() in classes
    ]

    return Subset(dataset, indices)


# Evaluate model
def evaluate(model, dataset):

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False
    )

    correct = 0
    total = 0

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


# Sequential Training
epochs = 3
#آموزش متوالی(وضایف را به ترتیب به شبکه میدهد)
total_start_time= time.perf_counter()

for task_id, classes in enumerate(tasks):

    print(f"\nTraining Task {task_id + 1}: {classes}")

    task_dataset = get_task_data(train_data, classes)

    loader = DataLoader(
        task_dataset,
        batch_size=64,
        shuffle=True
    )

    model.train()

    for epoch in range(epochs):

        total_loss = 0

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            #به روزرسانی وزن ها
            #شبکه با استفاده از خطای محاسبه شده وزن هایش را تغیر میدهد
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {total_loss / len(loader):.4f}"
        )

    # Evaluate all learned tasks
    print("\nEvaluation:")

    #ارزیابی وضایف قبلی
    for previous_task in range(task_id + 1):

        test_dataset = get_task_data(
            test_data,
            tasks[previous_task]
        )

        accuracy = evaluate(model, test_dataset)

        print(
            f"Task {previous_task + 1}: "
            f"Accuracy = {accuracy:.2f}%"
        )
total_training_time = time.perf_counter() - total_start_time

print(f"\nTotal Training Time: {total_training_time:.2f} seconds")