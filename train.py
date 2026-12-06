from experiment_setup import *

import tensorflow as tf
import pandas as pd
import numpy as np
import time
import gc

from pathlib import Path

# Folder for the main experiment
OUT = Path("pcam_stage2_full_results")
OUT.mkdir(parents=True, exist_ok=True)

# Check required variables
required = [
    "builders",
    "train_ds",
    "val_ds",
    "EPOCHS",
    "LEARNING_RATE",
    "PATIENCE"
]

for name in required:
    if name not in globals():
        raise NameError(f"Missing variable: {name}")

# Check model names
print("Models:", list(builders.keys()))

# Check data
print("Train batches:", len(train_ds))
print("Validation batches:", len(val_ds))

training_results = []

for model_name, build_model in builders.items():

    print("\n" + "=" * 55)
    print("TRAINING:", model_name)
    print("=" * 55)

    tf.keras.backend.clear_session()
    gc.collect()

    model = build_model()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),
            tf.keras.metrics.Precision(
                name="precision"
            ),
            tf.keras.metrics.Recall(
                name="recall"
            ),
            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )

    checkpoint_path = OUT / f"{model_name}.weights.h5"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]

    start_time = time.perf_counter()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.perf_counter() - start_time

    # Restore the best checkpoint
    model.load_weights(str(checkpoint_path))

    # Save training history
    history_df = pd.DataFrame(history.history)

    history_df.to_csv(
        OUT / f"{model_name}_history.csv",
        index=False
    )

    # Record training information
    training_results.append({
        "model": model_name,
        "epochs_completed": len(history.history["loss"]),
        "best_val_loss": min(history.history["val_loss"]),
        "training_time_minutes": training_time / 60,
        "total_parameters": model.count_params()
    })

    print(f"\nFinished: {model_name}")
    print(f"Epochs: {len(history.history['loss'])}")
    print(f"Training time: {training_time/60:.2f} min")
    print(f"Best val_loss: {min(history.history['val_loss']):.4f}")

    del model
    gc.collect()

# Save summary
training_summary = pd.DataFrame(training_results)

training_summary.to_csv(
    OUT / "training_summary.csv",
    index=False
)

print("\nALL TRAINING COMPLETED!")
display(training_summary)


import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("pcam_stage2_full_results")

model_names = [
    "Custom_CNN",
    "ResNet50",
    "EfficientNetB0"
]

histories = {}

for name in model_names:
    file_path = OUT / f"{name}_history.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Training history not found: {file_path}. "
            "Complete Step 33 first."
        )

    histories[name] = pd.read_csv(file_path)

# Figure 1: Training and validation loss
plt.figure(figsize=(10, 6))

for name, history in histories.items():
    epochs = range(1, len(history) + 1)

    plt.plot(
        epochs,
        history["loss"],
        label=f"{name} Train"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        linestyle="--",
        label=f"{name} Validation"
    )

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "training_validation_loss.png",
    dpi=300
)
plt.show()

# Figure 2: Training and validation accuracy
plt.figure(figsize=(10, 6))

for name, history in histories.items():
    epochs = range(1, len(history) + 1)

    plt.plot(
        epochs,
        history["accuracy"],
        label=f"{name} Train"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        linestyle="--",
        label=f"{name} Validation"
    )

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "training_validation_accuracy.png",
    dpi=300
)
plt.show()

print("Both training graphs saved successfully!")
