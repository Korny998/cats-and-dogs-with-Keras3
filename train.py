from keras.optimizers import Adam
from keras.losses import BinaryCrossentropy
from keras.metrics import BinaryAccuracy

from callbacks import callbacks
from constants import EPOCHS, IMAGE_SIZE
from dataset import train_ds, val_ds
from model import make_model


def train():
    """Build, compile, and train the model."""
    model = make_model(
        input_shape=(*IMAGE_SIZE, 3),
        num_classes=2
    )

    model.compile(
        optimizer=Adam(3e-5),
        loss=BinaryCrossentropy(from_logits=True),
        metrics=[BinaryAccuracy(name='acc')]
    )

    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        validation_data=val_ds
    )

    return history


if __name__ == '__main__':
    train()
