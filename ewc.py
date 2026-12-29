import torch
import torch.nn as nn
import torch.optim as optim

import random
import copy
import time

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Reproducibility
torch.manual_seed(42)
random.seed(42)
lambda_ewc=500

# Device
device = torch.device("cpu")

# Load MNIST
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Split MNIST into 5 tasks
tasks = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [8, 9]
]

# Neural Network
class DigitClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


# Create Model
model = DigitClassifier().to(device)

print("\nNeural Network:")
print(model)

# Training Configuration

epochs = 3
batch_size = 64
learning_rate = 0.001

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=learning_rate
)


def get_task_indices(dataset, classes):
    indices = []

    for index, label in enumerate(dataset.targets):
        if label.item() in classes:
            indices.append(index)

    return indices

train_tasks = [
    get_task_indices(train_dataset, task)
    for task in tasks
]

test_tasks = [
    get_task_indices(test_dataset, task)
    for task in tasks
]

print("Split MNIST Tasks:")

def evaluate(model, dataset, indices):

    model.eval()

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False
    )

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.view(images.size(0), -1)
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total

    return accuracy
# Calculate Fisher Information

def compute_fisher(model, dataset, indices, max_samples=1000):

    model.eval()

    fisher = {}

    for name, parameter in model.named_parameters():
        fisher[name] = torch.zeros_like(parameter)

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False
    )

    sample_count = 0

    for images, labels in loader:

        if sample_count >= max_samples:
            break

        images = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        model.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        for name, parameter in model.named_parameters():

            if parameter.grad is not None:
                fisher[name] += parameter.grad.detach() ** 2

        sample_count += 1

    for name in fisher:
        fisher[name] /= sample_count

    return fisher
# Save Important Parameters

def consolidate_parameters(model):

    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

# EWC Penalty

def compute_ewc_loss(model, fisher, old_parameters, lambda_ewc):

    ewc_loss = 0

    for name, parameter in model.named_parameters():

        importance = fisher[name]
        old_parameter = old_parameters[name]

        ewc_loss += (
            importance * (parameter - old_parameter) ** 2
        ).sum()

    return (lambda_ewc / 2) * ewc_loss

for i, task in enumerate(tasks):
    print(
        f"Task {i + 1}: Classes {task}, "
        f"Train Samples: {len(train_tasks[i])}, "
        f"Test Samples: {len(test_tasks[i])}"
    )

# EWC Training

fisher = None
old_parameters = None

lambda_ewc = 500

for task_id, task_indices in enumerate(train_tasks):

    print(f"\nTraining Task {task_id + 1}: {tasks[task_id]}")

    start_time = time.perf_counter()

    train_loader = DataLoader(
        Subset(train_dataset, task_indices),
        batch_size=batch_size,
        shuffle=True
    )

    model.train()

    for epoch in range(epochs):

        total_loss = 0
        total_ewc_loss = 0

        for images, labels in train_loader:

            images = images.view(images.size(0), -1)
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            task_loss = criterion(outputs, labels)

            if fisher is not None:

                ewc_loss = compute_ewc_loss(
                    model,
                    fisher,
                    old_parameters,
                    lambda_ewc
                )

                loss = task_loss + ewc_loss
                total_ewc_loss += ewc_loss.item()

            else:

                ewc_loss = torch.tensor(0.0)
                loss = task_loss

            loss.backward()
            optimizer.step()

            total_loss += task_loss.item()

        average_loss = total_loss / len(train_loader)
        average_ewc_loss = total_ewc_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Task Loss: {average_loss:.6f} "
            f"- EWC Penalty: {average_ewc_loss:.10e}"
        )
