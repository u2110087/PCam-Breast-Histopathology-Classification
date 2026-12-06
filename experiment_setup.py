import tensorflow as tf
import numpy as np
import pandas as pd
from pathlib import Path
from IPython.display import display
SEED=42
TRAIN_LIMIT=10000
VAL_LIMIT=2000
TEST_LIMIT=2000
BATCH_SIZE=32
EPOCHS=20
LEARNING_RATE=1e-4
PATIENCE=5
AUTOTUNE=tf.data.AUTOTUNE
tf.keras.utils.set_random_seed(SEED)

from datasets import load_dataset, get_dataset_split_names
import numpy as np

# Dataset
HF_DATASET = "1aurent/PatchCamelyon"

print("Checking available dataset splits...")

# Check available splits
available = get_dataset_split_names(HF_DATASET)
print("Available splits:", available)

# Find validation split
val_name = next(
    (s for s in ["validation", "valid", "val"] if s in available),
    None
)

if not {"train", "test"}.issubset(set(available)) or val_name is None:
    raise ValueError(
        f"Dataset {HF_DATASET} does not provide "
        f"required train/validation/test splits. "
        f"Available: {available}"
    )

# Load images using streaming
def load_partition(split_name, limit):
    stream = load_dataset(
        HF_DATASET,
        split=split_name,
        streaming=True
    )

    if limit is not None:
        stream = stream.take(limit)

    xs, ys = [], []

    for item in stream:
        image = item["image"].convert("RGB")
        label = int(item["label"])

        xs.append(np.array(image))
        ys.append(label)

    return (
        np.asarray(xs, dtype=np.uint8),
        np.asarray(ys, dtype=np.int32)
    )

# Load train, validation and test
X_train, y_train = load_partition(
    "train", TRAIN_LIMIT
)

X_val, y_val = load_partition(
    val_name, VAL_LIMIT
)

X_test, y_test = load_partition(
    "test", TEST_LIMIT
)

print("\nDataset loaded successfully!")

print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

print("\nClass distribution:")
print("Train:", np.bincount(y_train, minlength=2))
print("Validation:", np.bincount(y_val, minlength=2))
print("Test:", np.bincount(y_test, minlength=2))



import tensorflow as tf
import numpy as np

# Reproducibility
tf.keras.utils.set_random_seed(SEED)

# Data augmentation for training only
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip(
        "horizontal_and_vertical"
    ),
    tf.keras.layers.RandomRotation(0.25)
], name="data_augmentation")

def prepare_dataset(X, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices(
        (X, y.astype("float32"))
    )

    if training:
        ds = ds.shuffle(
            buffer_size=min(len(X), 10000),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    def preprocess(image, label):
        image = tf.cast(image, tf.float32)
        image = tf.ensure_shape(
            image, [96, 96, 3]
        )

        # Keep pixels in [0, 255].
        # Each model will apply its own preprocessing.
        label = tf.reshape(label, (1,))
        return image, label

    ds = ds.map(
        preprocess,
        num_parallel_calls=AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)

    if training:
        ds = ds.map(
            lambda x, y: (
                data_augmentation(x, training=True),
                y
            ),
            num_parallel_calls=AUTOTUNE
        )

    ds = ds.prefetch(AUTOTUNE)
    return ds

train_ds = prepare_dataset(
    X_train, y_train, training=True
)

val_ds = prepare_dataset(
    X_val, y_val, training=False
)

test_ds = prepare_dataset(
    X_test, y_test, training=False
)

for images_batch, labels_batch in train_ds.take(1):
    print("Image batch:", images_batch.shape)
    print("Label batch:", labels_batch.shape)
    print("Pixel range:",
          float(tf.reduce_min(images_batch)),
          float(tf.reduce_max(images_batch)))

print("Datasets prepared successfully!")


import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import (
    ResNet50,
    EfficientNetB0
)

# Model 1: Custom CNN
def build_custom_cnn():
    inputs = layers.Input(shape=(96, 96, 3))

    x = layers.Rescaling(1./255)(inputs)

    for filters in [32, 64, 128]:
        x = layers.Conv2D(
            filters, 3,
            padding="same",
            activation="relu"
        )(x)
        x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        1, activation="sigmoid"
    )(x)

    return models.Model(inputs, outputs, name="Custom_CNN")


# Model 2: ResNet50
def build_resnet50():
    inputs = layers.Input(shape=(96, 96, 3))

    # Avoid Lambda serialization problems
    x = layers.Rescaling(
        scale=1.0,
        offset=-127.5
    )(inputs)

    # ResNet50 requires BGR and mean subtraction.
    # Use serializable operations instead.
    x = layers.Lambda(
        lambda t: tf.reverse(t, axis=[-1])
    )(x)

    base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(96, 96, 3)
    )

    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        1, activation="sigmoid"
    )(x)

    return models.Model(inputs, outputs, name="ResNet50")


# Model 3: EfficientNet-B0
def build_efficientnet():
    inputs = layers.Input(shape=(96, 96, 3))

    base = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(96, 96, 3)
    )

    base.trainable = False

    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        1, activation="sigmoid"
    )(x)

    return models.Model(
        inputs, outputs,
        name="EfficientNetB0"
    )


builders = {
    "Custom_CNN": build_custom_cnn,
    "ResNet50": build_resnet50,
    "EfficientNetB0": build_efficientnet
}

