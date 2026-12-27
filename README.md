# MNIST Digit Classifier (PyTorch)

A handwritten digit classification project built with PyTorch using a feedforward neural network (`DigiModel`) trained on the [MNIST](http://yann.lecun.com/exdb/mnist/) dataset.

## Features

- Automatically uses CUDA (GPU) when available, falling back to CPU
- Downloads and loads the MNIST training and test datasets with `torchvision`
- Trains a 3-layer fully connected neural network with ReLU activations
- Evaluates test accuracy across the full MNIST test set
- Saves the trained model weights to `mnist_model.pth`
- Visualizes a sample test image with `matplotlib` and prints the actual vs. predicted digit

## Model Architecture

`DigiModel` is a simple Multi-Layer Perceptron (MLP):

```text
Input (28 x 28 = 784)
  -> Linear(784, 128) -> ReLU
  -> Linear(128, 64)  -> ReLU
  -> Linear(64, 10)   (Logits for digits 0–9)
```

## Training Configuration

| Parameter | Value |
| --- | --- |
| Loss Function | `CrossEntropyLoss` |
| Optimizer | `Adam` |
| Learning Rate | `0.001` |
| Batch Size | `64` |
| Epochs | `5` |

## Project Structure

```text
mnist-digit-classifier-pytorch/
├── mnist_classifier.py   # Training, evaluation, saving, and sample prediction script
├── requirements.txt      # Python dependencies
├── .gitignore            # Ignores downloaded data, saved weights, and caches
└── README.md             # Project documentation
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Zoroluf/mnist-digit-classifier-pytorch.git
cd mnist-digit-classifier-pytorch
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the script

```bash
python mnist_classifier.py
```

On the first run, the MNIST dataset will be downloaded into a local `data/` directory. After training completes, the script will:

1. Print the loss for each epoch and final test accuracy.
2. Save the model weights to `mnist_model.pth`.
3. Display the test image at `index = 0` and print both the actual and predicted labels.

> You can change the `index` variable in `mnist_classifier.py` to inspect predictions on different test images.
