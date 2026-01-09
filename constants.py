import os


# Project directories
PROJECT_DIR: str = os.path.dirname(__file__)

# Path to image dataset
IMAGE_PATH: str = os.path.join(
    PROJECT_DIR, 'dataset',
    'training_set', 'training_set'
)

# Training parameters
BATCH_SIZE: int = 180
EPOCHS: int = 20

# Image dimensions
IMAGE_SIZE = (180, 180)
