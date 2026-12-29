import torch
import torch.nn as nn
import torch.optim as optim

import random
import time
import sys


from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# --------------------------------
# 1. Set random seeds
# --------------------------------

torch.manual_seed(42)
random.seed(42)


device = torch.device("cpu")


# --------------------------------
# 2. Load MNIST
# --------------------------------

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


# --------------------------------
# 3. Define tasks
# --------------------------------

tasks = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [8, 9]
]


# --------------------------------
# 4. Define neural network
# --------------------------------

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


# --------------------------------
# 5. Loss and optimizer
# --------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------
# 6. Get task indices
# --------------------------------

def get_task_indices(dataset, classes):

    indices = [
        i for i, label in enumerate(dataset.targets)
        if label.item() in classes
    ]

    return indices


# --------------------------------
# 7. Evaluate model
# --------------------------------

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


# --------------------------------
# 8. Experience Replay settings
# --------------------------------

samples_per_class = 200

memory_indices = []


# --------------------------------
# 9. Sequential training
# --------------------------------

epochs = 3

total_start_time= time.perf_counter()

for task_id, classes in enumerate(tasks):

    print(f"\nTraining Task {task_id + 1}: {classes}")

    # Get current task data
    current_indices = get_task_indices(
        train_data,
        classes
    )

    # Combine current data with replay memory
    combined_indices = current_indices + memory_indices

    training_dataset = Subset(
        train_data,
        combined_indices
    )

    loader = DataLoader(
        training_dataset,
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

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {total_loss / len(loader):.4f}"
        )

    # Evaluate all learned tasks
    print("\nEvaluation:")

    for previous_task in range(task_id + 1):

        test_indices = get_task_indices(
            test_data,
            tasks[previous_task]
        )

        test_dataset = Subset(
            test_data,
            test_indices
        )

        accuracy = evaluate(model, test_dataset)

        print(
            f"Task {previous_task + 1}: "
            f"Accuracy = {accuracy:.2f}%"
        )

    # --------------------------------
    # Update replay memory
    # --------------------------------

    for class_id in classes:

        class_indices = [
            i for i in current_indices
            if train_data.targets[i].item() == class_id
        ]

        selected_indices = random.sample(
            class_indices,
            samples_per_class
        )

        memory_indices.extend(selected_indices)

    print(
        f"\nReplay Memory Size: {len(memory_indices)}"
    )

# Calculate replay buffer memory
replay_memory = sys.getsizeof(memory_indices)

for index in memory_indices:
    replay_memory += sys.getsizeof(index)

print("\nReplay Buffer Information:")
print("Stored Samples:", len(memory_indices))
print(f"Replay Buffer Memory: {replay_memory / 1024:.2f} KB")
print(f"Replay Buffer Memory: {replay_memory / (1024 ** 2):.4f} MB")

total_training_time = time.perf_counter() - total_start_time

print(f"\nTotal Training Time: {total_training_time:.2f} seconds")