import io
import os
import zipfile

import requests
from keras import layers
from keras.utils import image_dataset_from_directory
from tensorflow import data as tf_data

from constants import (
    BATCH_SIZE, IMAGE_PATH, IMAGE_SIZE, PROJECT_DIR
)


url: str = 'https://storage.yandexcloud.net/academy.ai/cat-and-dog.zip'

request = requests.get(url, timeout=30)
request.raise_for_status()

data_dir: str = os.path.join(PROJECT_DIR, 'dataset')
os.makedirs(data_dir, exist_ok=True)

if not os.path.exists(os.path.join(data_dir, 'training_set')):
    with zipfile.ZipFile(io.BytesIO(request.content)) as z:
        z.extractall(data_dir)

train_ds, val_ds = image_dataset_from_directory(
    IMAGE_PATH,
    validation_split=0.2,
    subset='both',
    seed=42,
    shuffle=True,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

data_augmentation_layers = [
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.15),
    layers.RandomBrightness(factor=0.2),
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
    layers.RandomContrast(factor=0.1)
]


def data_augmentation(images):
    """Apply a sequence of data augmentation layers to images."""
    for layer in data_augmentation_layers:
        images = layer(images)
    return images


train_ds = train_ds.map(
    lambda img, label: (data_augmentation(img), label),
    num_parallel_calls=tf_data.AUTOTUNE
)

train_ds = train_ds.prefetch(tf_data.AUTOTUNE)
val_ds = val_ds.prefetch(tf_data.AUTOTUNE)
