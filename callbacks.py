from keras.callbacks import EarlyStopping, ModelCheckpoint


callbacks = [
    EarlyStopping(
        monitor='val_acc',
        mode='max',
        min_delta=0.001,
        patience=5
    ),
    ModelCheckpoint(
        filepath='best_model',
        monitor='val_acc',
        save_best_only=True,
        mode='max',
        verbose=0
    )
]
