"""Training script for Handwritten Digit and Character Recognition CNN."""

import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

from src.model import MNIST_LABELS, build_cnn_model


def load_mnist_data():
    """Load and normalize the MNIST handwritten digit dataset."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)
    return (x_train, y_train), (x_test, y_test), MNIST_LABELS


def plot_training_history(history, save_path: str):
    """Save accuracy and loss curves to disk."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Train CNN for Handwritten Digit Recognition."
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument(
        "--model-out",
        type=str,
        default="models/handwriting_cnn.keras",
        help="Path to save the trained model",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print("[INFO] Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test), labels = load_mnist_data()

    print("[INFO] Building CNN model...")
    model = build_cnn_model(input_shape=(28, 28, 1), num_classes=len(labels))
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            args.model_out, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
    ]

    print(f"[INFO] Starting training for {args.epochs} epochs...")
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
    )

    print("[INFO] Evaluating on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[RESULT] Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=labels))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix Shape:", cm.shape)

    plot_training_history(history, "outputs/training_curves.png")
    print(f"[INFO] Model saved to {args.model_out}")
    print("[INFO] Training curves saved to outputs/training_curves.png")


if __name__ == "__main__":
    main()
