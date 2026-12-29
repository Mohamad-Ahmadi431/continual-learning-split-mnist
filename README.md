#Continual Learning on Split MNIST

##Project Overview

This project presents an experimental study of Continual Learning (CL) and Catastrophic Forgetting in neural networks.

In traditional machine learning, models are often trained on a fixed dataset. However, in real-world applications, intelligent systems may need to learn new tasks sequentially while retaining the knowledge acquired from previous tasks. This creates a major challenge: when a neural network is trained on new tasks, its performance on previously learned tasks may significantly decrease. This phenomenon is known as catastrophic forgetting.

The main objective of this project is to experimentally investigate this problem using the Split MNIST benchmark and evaluate the effectiveness of Experience Replay in reducing catastrophic forgetting.

Two learning approaches are implemented and compared:

Baseline: Sequential learning without retaining or replaying previous task samples.

Experience Replay (ER): Sequential learning supported by a memory buffer containing selected samples from previously learned tasks.

The experiments evaluate these approaches using several criteria:

Final average accuracy across all tasks.

Average catastrophic forgetting.

Total experimental runtime.

Memory requirements of the model and replay buffer.

Research Motivation

This study is motivated by the challenges involved in developing intelligent systems that can continuously learn and improve their capabilities over time.

Continual learning is considered one of the important supporting capabilities for such systems, since acquiring new knowledge should not necessarily result in losing previously learned skills.

Although this project does not implement a complete self-improving system, it investigates one of the fundamental learning challenges relevant to its development: retaining previously acquired knowledge while learning new tasks.

The project is intended as an experimental foundation for further research into continual learning, self-improving systems, and more advanced autonomous learning architectures.

##Continual Learning on Split MNIST

Project Overview

This project presents an experimental study of Continual Learning (CL) and Catastrophic Forgetting in neural networks.

In traditional machine learning, models are often trained on a fixed dataset. However, in real-world applications, intelligent systems may need to learn new tasks sequentially while retaining the knowledge acquired from previous tasks. This creates a major challenge: when a neural network is trained on new tasks, its performance on previously learned tasks may significantly decrease. This phenomenon is known as catastrophic forgetting.

The main objective of this project is to experimentally investigate this problem using the Split MNIST benchmark and evaluate the effectiveness of Experience Replay in reducing catastrophic forgetting.

Two learning approaches are implemented and compared:

Baseline: Sequential learning without retaining or replaying previous task samples.

Experience Replay (ER): Sequential learning supported by a memory buffer containing selected samples from previously learned tasks.

The experiments evaluate these approaches using several criteria:

Final average accuracy across all tasks.

Average catastrophic forgetting.

Total experimental runtime.

Memory requirements of the model and replay buffer.

Research Motivation

This study is motivated by the challenges involved in developing intelligent systems that can continuously learn and improve their capabilities over time.

Continual learning is considered one of the important supporting capabilities for such systems, since acquiring new knowledge should not necessarily result in losing previously learned skills.

Although this project does not implement a complete self-improving system, it investigates one of the fundamental learning challenges relevant to its development: retaining previously acquired knowledge while learning new tasks.

The project is intended as an experimental foundation for further research into continual learning, self-improving systems, and more advanced autonomous learning architectures.

##Experimental Setup

1. Dataset

The experiments are conducted using the MNIST handwritten digit dataset, which contains grayscale images of handwritten digits from 0 to 9.

Each image has a resolution of 28 × 28 pixels and is flattened into a 784-dimensional input vector before being passed to the neural network.

To simulate a continual learning scenario, the dataset is organized into five sequential tasks using the Split MNIST benchmark:

TaskClassesTask 10, 1Task 22, 3Task 34, 5Task 46, 7Task 58, 9 

The model is trained on these tasks sequentially rather than receiving all classes at once.

After learning each new task, the model is evaluated on the test data of the previously learned tasks to measure knowledge retention and catastrophic forgetting.

2. Neural Network Architecture

A Multi-Layer Perceptron (MLP) is used as the classification model.

The network consists of the following layers:

LayerConfigurationInput Layer784 featuresHidden Layer128 neuronsActivationReLUOutput Layer10 neurons 

The architecture can be represented as:

Linear(784, 128) → ReLU → Linear(128, 10)

The model contains 101,770 trainable parameters.

A shared 10-class output layer is used throughout the experiment.

3. Training Configuration

The following configuration is used for both learning approaches:

ParameterValueOptimizerAdamLearning Rate0.001Loss FunctionCross-Entropy LossEpochs per Task3Batch Size64Random Seed42Execution DeviceCPU 

Using the same model architecture and training configuration allows a more consistent comparison between the Baseline and Experience Replay approaches.

4. Replay Memory Configuration

For the Experience Replay approach, a memory buffer is used to retain selected samples from previously encountered classes.

The buffer stores 200 sample indices per class, resulting in a maximum of 2,000 stored samples after all five tasks have been learned.

During training on a new task, stored samples from previous tasks are replayed alongside the current task's training samples.

This allows the model to revisit previously learned information while adapting to new classes.

##Learning Methods

Two continual learning approaches are implemented and experimentally compared in this project.

1. Baseline: Sequential Learning

The Baseline approach represents standard sequential training without any mechanism for retaining or replaying samples from previous tasks.

The model is initially trained on Task 1. After completing that task, it is trained on Task 2 using only the new task's training data. This process continues sequentially until all five tasks have been learned.

The model parameters are updated during each new training stage. Since previously learned samples are not revisited, the model may lose previously acquired knowledge as it adapts to new tasks.

This approach serves as a reference for measuring catastrophic forgetting.

2. Experience Replay (ER)

Experience Replay is a memory-based continual learning approach designed to reduce catastrophic forgetting by revisiting selected samples from previous tasks.

In this implementation, a replay buffer is maintained throughout the learning process.

The buffer stores 200 sample indices per class. When a new task is introduced, samples from the replay buffer are combined with the current task's training data during training.

As the model progresses through the five tasks, the replay buffer grows until it contains 2,000 samples, representing 200 samples from each of the ten classes.

By exposing the model to both new and previously learned examples, Experience Replay helps preserve earlier knowledge while learning new classes.

3. Comparison Strategy

Both approaches use the same neural network architecture, optimizer, learning rate, batch size, number of epochs per task, and random seed.

The main difference is the availability of previous task samples during training:

Baseline: Learns exclusively from the current task.

Experience Replay: Learns from the current task and selected samples retained from previous tasks.

The final performance of both approaches is evaluated across all five tasks using the same test sets.

4. Additional Experimental Implementation

An implementation of Elastic Weight Consolidation (EWC) is also included in the repository as an exploratory experiment.

However, EWC is not included in the final quantitative comparison because the experimental evaluation was not sufficiently developed to support a reliable comparison with the other two approaches.

##Experimental Results

This section presents the experimental results obtained from the Baseline and Experience Replay approaches on the Split MNIST benchmark.

All experiments were conducted using the same model architecture and training configuration, with a random seed of 42.

1. Final Average Accuracy

Final Average Accuracy measures the model's average classification accuracy across all five tasks after completing the entire learning sequence.

MethodFinal Average AccuracyBaseline19.72%Experience Replay82.43% 

Experience Replay achieved substantially higher final average accuracy than the Baseline approach.

The results indicate that replaying selected samples from previous tasks helps the model retain previously acquired knowledge while learning new classes.

￼

2. Catastrophic Forgetting

Average Forgetting measures the average reduction in accuracy on previously learned tasks after subsequent tasks have been introduced.

For each task, forgetting is calculated as the difference between its highest previously recorded accuracy and its final accuracy.

The average is calculated over the first four tasks, since the fifth task has no subsequent task in this experiment.

MethodAverage ForgettingBaseline99.43 percentage pointsExperience Replay20.52 percentage points 

The Baseline approach experienced severe forgetting, while Experience Replay considerably reduced the loss of previously acquired knowledge.

￼

3. Total Experimental Runtime

The total experimental runtime includes task training and evaluation, measured using the same execution environment.

MethodTotal RuntimeBaseline41.23 secondsExperience Replay46.70 seconds 

Experience Replay required approximately 13.3% more runtime than the Baseline approach.

This additional computational cost is associated with processing replay samples alongside current task data.

￼

4. Memory Requirements

Memory usage is estimated by considering the model parameters and, for Experience Replay, the additional memory required by the replay buffer.

MethodModel MemoryReplay Buffer MemoryCombined Measured MemoryBaseline0.3882 MB0 MB0.3882 MBExperience Replay0.3882 MB0.0707 MB0.4589 MB 

Both approaches use the same neural network architecture and therefore have identical model parameter memory.

Experience Replay introduces additional memory overhead for storing sample indices in the replay buffer.

Note: These measurements represent model parameter memory and the Python memory occupied by replay indices. They do not represent total process RAM usage or the memory required to store the complete MNIST dataset.

￼

5. Overall Experimental Findings

The experimental results demonstrate a clear trade-off between learning performance and resource requirements.

Experience Replay achieved substantially higher final average accuracy and lower catastrophic forgetting than the Baseline approach. However, it required additional runtime and memory for maintaining and processing the replay buffer.

Under the experimental configuration used in this project, Experience Replay provided a more effective balance between knowledge retention and computational resource requirements.

These findings are limited to the Split MNIST benchmark, the implemented neural network architecture, and the selected training configuration.

##Limitations and Future Work

1. Experimental Limitations

Despite the results obtained, this study has several limitations:

Limited Benchmark: The experiments were conducted only on the Split MNIST benchmark. The results may not directly generalize to more complex datasets or real-world continual learning environments.

Limited Method Comparison: The final quantitative comparison includes only two approaches: Baseline sequential learning and Experience Replay. Other continual learning methods, such as Elastic Weight Consolidation (EWC), were not included in the final evaluation.

Single Random Seed: All reported experiments were conducted using a single random seed (42). Therefore, the results do not establish statistical robustness across different initializations or experimental runs.

Model Architecture: A relatively simple Multilayer Perceptron (MLP) was used. More advanced architectures may produce different results.

Limited Memory Measurement: The reported memory values include model parameter memory and the Python memory occupied by replay indices. They do not represent total system memory consumption.

Hardware Constraints: The experiments were conducted on a CPU-based environment. Runtime measurements may differ on other hardware configurations.

2. Future Work

Several directions can extend this project:

Evaluating additional continual learning methods, including regularization-based and architecture-based approaches.

Repeating experiments with multiple random seeds to obtain more reliable statistical results.

Testing the methods on more challenging datasets and benchmarks.

Investigating the relationship between knowledge retention, computational efficiency, and memory requirements.

Exploring how continual learning can support systems that evaluate their own performance, acquire new capabilities, and retain previously learned knowledge.

Ultimately, this project provides a small experimental foundation for further research into continual learning and its potential role in developing more capable self-improving intelligent systems.

##Project Structure

Continual_Lerning_Project/ 
│ 
├── data_preparation/ 
│ ├── mnist_data.py 
│ └── show_image.py 
│ 
├── results/ 
│ ├── accuracy_comparison.png 
│ ├── forgetting_comparison.png 
│ ├── memory_comparison.png 
│ └── training_time_comparison.png 
│ 
├── baseline.py 
├── experience_replay.py 
├── ewc.py 
├── first_network.py 
├── split_mnist.py 
├── results_visualization.py 
├── .gitignore 
└── README.md 

Main Files

baseline.py: Implements sequential learning without replay.

experience_replay.py: Implements sequential learning using an experience replay buffer.

ewc.py: Contains an exploratory implementation of Elastic Weight Consolidation (EWC), which is not included in the final quantitative comparison.

split_mnist.py: Contains the Split MNIST task configuration and related functionality.

first_network.py: Defines the neural network architecture.

data_preparation/mnist_data.py: Handles MNIST dataset preparation.

data_preparation/show_image.py: Provides functionality for displaying dataset images.

results_visualization.py: Generates the experimental comparison charts.

results/: Stores the generated experimental figures.

.gitignore: Specifies files and directories excluded from Git tracking.

##How to Run

1. Clone the Repository

git clone https://github.com/Mohamad-Ahmadi431/continual-learning-split-mnist.git cd continual-learning-split-mnist 

2. Create a Virtual Environment

python3 -m venv .venv source .venv/bin/activate 

3. Install Dependencies

pip install torch torchvision matplotlib 

4. Run the Baseline Experiment

python baseline.py 

5. Run the Experience Replay Experiment

python experience_replay.py 

6. Generate Result Visualizations

python results_visualization.py 

The visualization script generates four comparison figures:

Accuracy Comparison

Forgetting Comparison

Runtime Comparison

Memory Comparison

Note: Run the commands from the project root directory. The MNIST dataset may need to be downloaded when running the experiments for the first time.