# Model Training Guide

This guide will show you how to train your food recognition model using `train.py`.

## Overview
The training script utilizes **EfficientNetB0**, a highly efficient and accurate architecture suitable for mobile (Flutter) deployment. It uses transfer learning (ImageNet weights) and fine-tunes on your food images.

## Environment Setup

### Option A: Local Windows Machine
If you have a powerful local GPU (Nvidia):
1. Create a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Prepare dataset as described in `dataset_setup_guide.md`.

### Option B: Google Colab (Recommended for Free GPU)
If you do not have a local GPU, Colab is highly recommended.
1. Zip your project folder and upload it to Google Drive.
2. Open a new Google Colab notebook.
3. Mount Google Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
4. Change directory to your project folder:
   ```bash
   %cd /content/drive/MyDrive/path_to_your_project
   ```
5. Install requirements (most are pre-installed in Colab):
   ```bash
   !pip install -r requirements.txt
   ```

## Running the Training
To start training, simply run:
```bash
python train.py
```

### What happens during training?
1. **Data Augmentation**: Images are randomly rotated, flipped, and zoomed to improve model robustness.
2. **Transfer Learning**: The script freezes the base layers of EfficientNetB0 initially and trains the custom classification head.
3. **Callbacks**:
   - `ModelCheckpoint`: Saves the best version of your model to `saved_models/food_recognition_model.keras`.
   - `EarlyStopping`: Stops training if the model stops improving, saving time and preventing overfitting.
   - `ReduceLROnPlateau`: Reduces learning rate when the validation loss plateaus.
4. **Evaluation**: After training, it will evaluate on a test set, print the accuracy, and save plots (Accuracy/Loss curves and Confusion Matrix) into the `plots/` directory.

## Troubleshooting
- **Out of Memory (OOM) Errors**: If you get memory errors, open `train.py` and reduce the `BATCH_SIZE` (e.g., from 32 to 16).
- **Poor Accuracy**: Increase the number of `EPOCHS`, or consider using `EfficientNetB3` if you have ample compute resources.
