from experiment_setup import *

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import gc

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

OUT = Path("pcam_stage2_full_results")

model_names = [
    "Custom_CNN",
    "ResNet50",
    "EfficientNetB0"
]

# Check test data
assert "test_ds" in globals(), "Run dataset preparation first"
assert "builders" in globals(), "Run model architecture cell first"

# Collect true labels once
y_true = np.concatenate([
    y.numpy().reshape(-1)
    for _, y in test_ds
]).astype(int)

print("Test samples:", len(y_true))

results = []

for name in model_names:

    print("\nEvaluating:", name)

    tf.keras.backend.clear_session()
    gc.collect()

    # Rebuild architecture
    model = builders[name]()

    # Load trained weights
    checkpoint = OUT / f"{name}.weights.h5"

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    model.load_weights(str(checkpoint))

    # Warm-up inference
    for batch_x, _ in test_ds.take(1):
        _ = model(batch_x, training=False)

    # Measure prediction time
    start = time.perf_counter()

    scores = model.predict(
        test_ds,
        verbose=0
    ).reshape(-1)

    inference_time = time.perf_counter() - start

    assert len(scores) == len(y_true)

    # Binary classification threshold
    y_pred = (scores >= 0.5).astype(int)

    # Metrics
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, scores
        ),
        "pr_auc_ap": average_precision_score(
            y_true, scores
        ),
        "inference_ms_per_image":
            inference_time * 1000 / len(y_true),
        "parameters": model.count_params()
    }

    results.append(metrics)

    # Save predictions
    np.savez(
        OUT / f"{name}_test_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        y_score=scores
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(5, 4))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    ).plot(ax=ax, cmap="Blues", values_format="d")

    ax.set_title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        OUT / f"{name}_confusion_matrix.png",
        dpi=300
    )

    plt.show()

    print("F1-score:", round(metrics["f1"], 4))
    print("ROC-AUC:", round(metrics["roc_auc"], 4))

    del model
    gc.collect()

# Save comparison table
metrics_df = pd.DataFrame(results)

metrics_df.to_csv(
    OUT / "model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
display(metrics_df.round(4))

print("\nEvaluation completed successfully!")


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

OUT = Path("pcam_stage2_full_results")

model_names = [
    "Custom_CNN",
    "ResNet50",
    "EfficientNetB0"
]

# ROC curves
plt.figure(figsize=(8, 6))

for name in model_names:
    data = np.load(
        OUT / f"{name}_test_predictions.npz"
    )

    y_true = data["y_true"]
    scores = data["y_score"]

    fpr, tpr, _ = roc_curve(y_true, scores)
    auc_value = roc_auc_score(y_true, scores)

    plt.plot(
        fpr, tpr,
        label=f"{name} (AUC={auc_value:.3f})"
    )

plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — PCam Model Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "roc_curves.png",
    dpi=300
)
plt.show()

# Precision–Recall curves
plt.figure(figsize=(8, 6))

for name in model_names:
    data = np.load(
        OUT / f"{name}_test_predictions.npz"
    )

    y_true = data["y_true"]
    scores = data["y_score"]

    precision, recall, _ = precision_recall_curve(
        y_true, scores
    )

    ap = average_precision_score(y_true, scores)

    plt.plot(
        recall, precision,
        label=f"{name} (AP={ap:.3f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curves — PCam")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "precision_recall_curves.png",
    dpi=300
)
plt.show()

print("ROC and PR curves saved successfully!")
