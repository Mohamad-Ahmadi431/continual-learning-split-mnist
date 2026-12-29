import matplotlib.pyplot as plt

methods = ["Baseline", "Experience Replay"]
accuracy = [19.72, 82.43]

plt.figure(figsize=(8, 5))

bars = plt.bar(methods, accuracy)

plt.title("Average Accuracy Comparison")
plt.ylabel("Average Accuracy (%)")
plt.ylim(0, 100)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("accuracy_comparison.png", dpi=300)
plt.show()

# Average Forgetting Comparison

methods = ["Baseline", "Experience Replay"]
forgetting = [99.43, 20.52]

plt.figure(figsize=(8, 5))

bars = plt.bar(methods, forgetting)

plt.title("Average Forgetting Comparison")
plt.ylabel("Average Forgetting (Percentage Points)")
plt.ylim(0, 110)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}",
        ha="center"
    )

plt.tight_layout()
plt.savefig("forgetting_comparison.png", dpi=300)
plt.show()
# Training Time Comparison

methods = ["Baseline", "Experience Replay"]
training_time = [41.23, 46.70]

plt.figure(figsize=(8, 5))

bars = plt.bar(methods, training_time)

plt.title("Training Time Comparison")
plt.ylabel("Time (Seconds)")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.5,
        f"{height:.2f}s",
        ha="center"
    )

plt.tight_layout()
plt.savefig("training_time_comparison.png", dpi=300)
plt.show()

# Memory Consumption Comparison

methods = ["Baseline", "Experience Replay"]
memory = [0.3882, 0.4589]

plt.figure(figsize=(8, 5))

bars = plt.bar(methods, memory)

plt.title("Memory Consumption Comparison")
plt.ylabel("Memory (MB)")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.005,
        f"{height:.4f} MB",
        ha="center"
    )

plt.tight_layout()
plt.savefig("memory_comparison.png", dpi=300)
plt.show()