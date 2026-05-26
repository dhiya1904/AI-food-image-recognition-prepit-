# ============================================================
# PrepIt Food Recognition — Google Colab Training Script
# ============================================================
# HOW TO USE:
# 1. Upload your entire project folder to Google Drive
# 2. Open Google Colab (colab.research.google.com)
# 3. Create a new notebook
# 4. Copy-paste each cell block below into separate Colab cells
# 5. Runtime > Change runtime type > GPU (T4 recommended)
# 6. Run cells top to bottom
# ============================================================


# ─── CELL 1: Mount Google Drive ───────────────────────────────────────────────
"""
from google.colab import drive
drive.mount('/content/drive')
"""

# ─── CELL 2: Set your project path ────────────────────────────────────────────
"""
import os

# ✏️ CHANGE THIS to where your project folder is in Drive
PROJECT_PATH = '/content/drive/MyDrive/prepit/image recog'

os.chdir(PROJECT_PATH)
print("Working directory:", os.getcwd())
print("Files found:", os.listdir('.'))
"""

# ─── CELL 3: Install requirements ─────────────────────────────────────────────
"""
# Most packages are pre-installed in Colab. Install any missing ones:
!pip install -q fastapi uvicorn python-multipart seaborn
"""

# ─── CELL 4: Extract datasets ─────────────────────────────────────────────────
"""
# Run the setup script to unzip both archives
!python setup_datasets.py
"""

# ─── CELL 5: Verify GPU is available ──────────────────────────────────────────
"""
import tensorflow as tf

print("TensorFlow version:", tf.__version__)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU available: {gpus}")
else:
    print("⚠️  No GPU found. Training will be slow. Go to Runtime > Change runtime type > GPU")
"""

# ─── CELL 6: Configure training settings ──────────────────────────────────────
"""
# Open train.py and adjust these constants if needed:
#
#   DATASET_DIR  = "dataset_images/Food Classification dataset"
#   BATCH_SIZE   = 32   ← reduce to 16 if you get OOM errors
#   EPOCHS       = 20   ← increase for better accuracy
#
# You can also quickly override them here before running:
import train
train.BATCH_SIZE = 32
train.EPOCHS     = 20
print("Config ready.")
"""

# ─── CELL 7: Start Training ────────────────────────────────────────────────────
"""
# This will train the model and save the best checkpoint automatically.
!python train.py
"""

# ─── CELL 8: View Training Plots ──────────────────────────────────────────────
"""
from IPython.display import Image as IPImage, display

print("=== Training History ===")
display(IPImage('plots/training_history.png'))

print("=== Confusion Matrix ===")
display(IPImage('plots/confusion_matrix.png'))
"""

# ─── CELL 9: Test Inference (single image) ────────────────────────────────────
"""
from predict import FoodPredictor
from PIL import Image
import requests
from io import BytesIO

# Initialize the predictor (loads the saved model automatically)
predictor = FoodPredictor()

# ✏️ Replace with a real food image path or URL
TEST_IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/1/16/Biryani_-_by_joshima.jpg/320px-Biryani_-_by_joshima.jpg"

response = requests.get(TEST_IMAGE_URL)
image_bytes = response.content

result = predictor.predict(image_bytes)
print(result)
"""

# ─── CELL 10: Download Model to Local Machine ─────────────────────────────────
"""
from google.colab import files

# Download the trained model file
files.download('saved_models/food_recognition_model.keras')

# Download the class index mapping
files.download('class_indices.json')

print("Download started! Check your browser's download folder.")
"""
