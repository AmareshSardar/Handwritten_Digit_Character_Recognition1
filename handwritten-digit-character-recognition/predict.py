"""Inference script for recognizing handwritten digits/characters from scanned images."""

import argparse
import os
import cv2
import numpy as np
import tensorflow as tf

from src.model import MNIST_LABELS
from src.preprocess import load_image, preprocess_image, segment_characters


def predict_image(
    image_path: str,
    model_path: str = "models/handwriting_cnn.keras",
    output_path: str = "outputs/annotated_result.png",
    use_adaptive: bool = False,
):
    """Run full preprocessing, segmentation, and CNN prediction on an input image."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run 'python train.py' first."
        )

    model = tf.keras.models.load_model(model_path)
    original = load_image(image_path)
    stages = preprocess_image(original, use_adaptive=use_adaptive)
    segments = segment_characters(stages["cleaned"])

    if not segments:
        print("[WARN] No characters detected in the image.")
        return ""

    annotated = original.copy()
    recognized_chars = []

    for (x, y, w, h), char_img in segments:
        batch = np.expand_dims(char_img, axis=0)
        probs = model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx]) * 100.0
        label = MNIST_LABELS[pred_idx]
        recognized_chars.append(label)

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 180, 0), 2)
        cv2.putText(
            annotated,
            f"{label} ({confidence:.1f}%)",
            (x, max(15, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 120, 255),
            2,
        )

    result_text = "".join(recognized_chars)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, annotated)

    print(f"[RESULT] Recognized Sequence: {result_text}")
    print(f"[INFO] Annotated image saved to: {output_path}")
    return result_text


def main():
    parser = argparse.ArgumentParser(description="Recognize handwritten digits from an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--model",
        type=str,
        default="models/handwriting_cnn.keras",
        help="Path to trained Keras model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/annotated_result.png",
        help="Path to save annotated output image",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Use adaptive thresholding for uneven lighting",
    )
    args = parser.parse_args()
    predict_image(args.image, args.model, args.output, args.adaptive)


if __name__ == "__main__":
    main()
