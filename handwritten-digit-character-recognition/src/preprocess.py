"""Image preprocessing and character segmentation pipeline using OpenCV."""

from typing import Dict, List, Tuple
import cv2
import numpy as np


def load_image(image_path: str) -> np.ndarray:
    """Load an image from disk in BGR format."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at path: {image_path}")
    return image


def preprocess_image(
    image: np.ndarray,
    blur_kernel: int = 5,
    use_adaptive: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Apply grayscale conversion, noise removal, binarization, and morphological cleanup.

    Args:
        image: Input BGR or grayscale image.
        blur_kernel: Odd kernel size for Gaussian blur.
        use_adaptive: Use adaptive thresholding instead of Otsu's thresholding.

    Returns:
        Dictionary containing intermediate images: gray, denoised, binary, cleaned.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Noise removal using Gaussian Blur
    k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    denoised = cv2.GaussianBlur(gray, (k, k), 0)

    # Binarization (white ink on black background to match MNIST/EMNIST)
    if use_adaptive:
        binary = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2,
        )
    else:
        _, binary = cv2.threshold(
            denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

    # Morphological opening to remove salt-and-pepper noise, then light dilation
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.dilate(cleaned, kernel, iterations=1)

    return {
        "gray": gray,
        "denoised": denoised,
        "binary": binary,
        "cleaned": cleaned,
    }


def format_character_roi(roi: np.ndarray, target_size: int = 28) -> np.ndarray:
    """
    Resize a cropped binary character ROI to target_size x target_size while preserving
    aspect ratio and centering it on a square black canvas (MNIST/EMNIST format).
    """
    h, w = roi.shape
    if h == 0 or w == 0:
        return np.zeros((target_size, target_size, 1), dtype=np.float32)

    # Scale longest side to 20 pixels to leave a 4-pixel margin on each side
    inner_size = int(target_size * 0.72)
    scale = inner_size / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Place resized ROI centered on a target_size x target_size canvas
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    # Normalize to [0, 1] and add channel dimension
    normalized = canvas.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=-1)


def segment_characters(
    binary_image: np.ndarray,
    min_area: int = 40,
    min_height: int = 10,
    min_width: int = 4,
) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """
    Detect external contours and extract individual character ROIs sorted left-to-right.

    Returns:
        List of tuples: ((x, y, w, h), formatted_28x28_array)
    """
    contours, _ = cv2.findContours(
        binary_image.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h >= min_area and h >= min_height and w >= min_width:
            boxes.append((x, y, w, h))

    # Sort left-to-right (for single-line forms); group by line if multi-line
    boxes.sort(key=lambda b: b[0])

    segments = []
    for x, y, w, h in boxes:
        roi = binary_image[y : y + h, x : x + w]
        formatted = format_character_roi(roi)
        segments.append(((x, y, w, h), formatted))

    return segments
