# Cats vs Dogs Image Classification (Keras)

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/tensorflow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A **Keras / TensorFlow** project for classifying **cats vs dogs** images.  
Includes dataset download, preprocessing, augmentation, CNN model with residual connections, and training with callbacks.

---

## 📁 Project Structure

```bash
├── callbacks.py # EarlyStopping & ModelCheckpoint
├── constants.py # Project configuration constants
├── dataset.py # Dataset download, preprocessing & augmentation
├── model.py # CNN model definition
├── train.py # Training script
├── dataset/ # Auto-created dataset folder
└── README.md # Project documentation
```

---

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Callbacks](#callbacks)
- [Dataset](#dataset)
- [Data Augmentation](#data-augmentation)

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Korny998/cats-and-dogs-with-Keras3.git
cd cats-and-dogs-with-Keras3
```

2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate the environment:

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

4. Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

1. **Download and preprocess the dataset and train the CNN model:**

```python
python train.py
```

## Model Architecture

The CNN model consists of the following layers:

1. Input rescaling (1/255)
2. Conv2D stem
3. SeparableConv2D layers with residual connections
4. BatchNormalization
5. GlobalAveragePooling2D
6. Dropout (0.25)
7. Dense output for binary classification (logits)

- Loss Function:

```python
BinaryCrossentropy(from_logits=True)
```

- Optimizer:

```python
Adam(learning_rate=3e-5)
```

- Metric:

```python
BinaryAccuracy(name='acc')
```

# Callbacks:

- EarlyStopping: monitors val_acc, stops after 5 epochs without improvement
- ModelCheckpoint: saves the best model based on val_acc to best_model

## Dataset

The dataset will be downloaded and extracted automatically during the first run of train.py. The dataset is downloaded automatically from:

```bash
https://storage.yandexcloud.net/academy.ai/cat-and-dog.zip
```

- Training / Validation Split: 80% / 20%
- Handled by image_dataset_from_directory in dataset.py

# Data Augmentation

Applied only to the training set:
- Horizontal flip
- Random rotation (±0.15 radians)
- Random brightness
- Random translation
- Random contrast

Improves generalization and reduces overfitting.