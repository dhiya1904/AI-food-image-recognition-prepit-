# Dataset Setup Guide

This guide will help you structure the provided zip files so that the model training script can read them.

## 1. Extract the Archives
You have two archives in your project directory:
- `archive.zip` (Contains the Food Image Classification Dataset)
- `archive (1).zip` (Contains the Nutrition and Macros Datasets)

**Step 1:** Extract `archive.zip` to a folder named `dataset_images`.
Inside `dataset_images`, you should see a structure where each sub-folder is a food class (e.g., `dataset_images/Food Classification dataset/Baked Potato/...`). We will point our training script to the folder containing these class directories.

**Step 2:** Extract `archive (1).zip` to a folder named `dataset_nutrition`.
Inside `dataset_nutrition`, you should have CSV files (e.g., `GROUP-1_Description.csv`, etc.). We will use these files to build our nutrition look-up dictionary.

## 2. Directory Structure Check
Ensure your project looks roughly like this before running `train.py`:
```
C:\Users\dhiya k\Desktop\prepit\image recog\
│
├── dataset_images\
│   └── Food Classification dataset\
│       ├── Baked Potato\
│       ├── Burger\
│       ├── ... (other food classes)
│
├── dataset_nutrition\
│   └── FINAL FOOD DATASET\
│       └── DATASET\
│           ├── GROUP-1_Description.csv
│           ├── ...
│
├── app.py
├── predict.py
├── train.py
└── requirements.txt
```

## 3. Handling Nutrition CSVs
The training script will just train the model on images. The inference script (`predict.py`) will load the nutrition CSVs to match predicted classes with their nutritional values. Make sure the names of the food folders closely match the items listed in your nutrition CSVs. If there are mismatches, you may need to add aliases in the prediction logic.
