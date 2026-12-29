import matplotlib.pyplot as plt
from torchvision import datasets, transforms

transform = transforms.ToTensor()

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

image, label = dataset[0]

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Label: {label}")
plt.axis("off")
plt.show()
print("Image shape:",image.shape)
print("Label",label)
# Convert image into a one-dimensional vector
flat_image = image.view(-1)

print("Original shape:", image.shape)
print("Flattened shape:", flat_image.shape)
print("First 10 pixel values:", flat_image[:10])