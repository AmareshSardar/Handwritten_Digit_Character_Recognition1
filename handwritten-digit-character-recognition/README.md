# Handwritten Digit and Character Recognition System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

An end-to-end **Image Processing & Deep Learning** system that preprocesses scanned handwritten images through noise removal and binarization, segments individual digits or characters using contour analysis, and classifies them with a Convolutional Neural Network (CNN) for automated form processing.

---

## System Pipeline

![System Pipeline](docs/images/system_pipeline.png)

## Key Features

- **Image Preprocessing Pipeline (OpenCV):** Grayscale conversion, Gaussian denoising, Otsu / Adaptive binarization, and morphological cleanup.
- **Automated Character Segmentation:** External contour detection with aspect-ratio-preserving 28x28 centering and normalization.
- **Deep CNN Classifier (TensorFlow/Keras):** Multi-block Conv2D + BatchNormalization + MaxPooling + Dropout architecture achieving >99% accuracy on MNIST.
- **CLI & Interactive Web App:** Command-line inference script (`predict.py`) and an interactive Streamlit dashboard (`app.py`) to inspect each image-processing stage live.
- **Extensible to Full Alphanumeric Characters:** Modular architecture ready for MNIST (10 digits) and EMNIST Balanced (47 characters).

---

## Project Structure

```text
handwritten-digit-character-recognition/
├── app.py                  # Interactive Streamlit web application
├── train.py                # CNN model training & evaluation script
├── predict.py              # CLI inference script for scanned images
├── generate_sample.py      # Generates a synthetic multi-digit test image
├── requirements.txt        # Python dependencies
├── LICENSE                 # MIT License
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── preprocess.py       # Grayscale, denoising, binarization & segmentation
│   └── model.py            # CNN architecture definition
├── docs/
│   └── images/             # Architecture & pipeline diagrams
├── models/                 # Saved trained models (.keras)
└── samples/                # Sample handwritten images for testing
```

---

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/handwritten-digit-character-recognition.git
cd handwritten-digit-character-recognition
```

### 2. Install Dependencies
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Train the CNN Model
```bash
python train.py --epochs 12 --batch-size 128
```
This automatically downloads the MNIST dataset, trains the CNN, saves the best model to `models/handwriting_cnn.keras`, and exports training accuracy/loss curves to `outputs/training_curves.png`.

### 4. Generate a Sample Image & Run Prediction
```bash
python generate_sample.py
python predict.py --image samples/sample_form.png
```

### 5. Launch the Interactive Web App
```bash
streamlit run app.py
```

---

## Supported Datasets

- **MNIST Handwritten Digit Dataset** (60,000 train / 10,000 test images, 10 classes) — *Built-in default*
- **EMNIST Dataset** (Extended MNIST with digits + uppercase/lowercase letters)
- **IAM Handwriting Dataset** (Full handwritten forms and sentences)

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
