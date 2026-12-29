import torch
import torch.nn as nn


# Define the neural network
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


# Create the model
model = DigitClassifier()


# Display the model architecture
print(model)

# Get one sample from MNIST
from torchvision import datasets, transforms

transform = transforms.ToTensor()

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

image, label = dataset[0]

# Flatten the image
x = image.view(-1)

# Add batch dimension
x = x.unsqueeze(0)

# Forward pass
output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Output scores:", output)

# Predicted class
prediction = output.argmax(dim=1)

print("Actual label:", label)
print("Predicted label:", prediction.item())

# Define loss function
criterion = nn.CrossEntropyLoss()

# Calculate loss
loss = criterion(output, torch.tensor([label]))

print("Actual label:", label)
print("Predicted label:", prediction.item())
print("Loss:", loss.item())