import os
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import json

# Configuration
DATASET_DIR = "dataset_images/Food Classification dataset"  # Adjust based on extraction
MODEL_SAVE_PATH = "saved_models/food_recognition_model.keras"
PLOTS_DIR = "plots"
BATCH_SIZE = 32
IMG_SIZE = (224, 224) # Expected by EfficientNetB0
EPOCHS = 20

def create_dirs():
    """Creates directories for models and plots."""
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

def build_model(num_classes):
    """Builds the EfficientNetB0 transfer learning model."""
    # Load base model, weights from ImageNet, excluding the top classification layer
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE, 3))
    
    # Freeze the base model to train only the top layers initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x) # Dropout to prevent overfitting
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def plot_history(history):
    """Plots training/validation accuracy and loss."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    
    # Loss plot
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_ylabel('Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    
    plt.savefig(os.path.join(PLOTS_DIR, 'training_history.png'))
    plt.close()

def plot_confusion_matrix(model, validation_generator):
    """Generates and plots a confusion matrix for the validation data."""
    # Get predictions
    validation_generator.reset()
    Y_pred = model.predict(validation_generator, steps=np.ceil(validation_generator.samples / BATCH_SIZE))
    y_pred = np.argmax(Y_pred, axis=1)
    y_true = validation_generator.classes
    
    class_names = list(validation_generator.class_indices.keys())
    
    # Plot confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    # Save confusion matrix plot
    plt.savefig(os.path.join(PLOTS_DIR, 'confusion_matrix.png'))
    plt.close()

def main():
    create_dirs()
    
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Dataset directory '{DATASET_DIR}' not found.")
        print("Please ensure you have extracted 'archive.zip' into 'dataset_images/'.")
        return

    print("Setting up Data Generators with Augmentation...")
    # Data Augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,          # Normalize pixel values
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2     # 80/20 train/validation split
    )
    
    # Validation data should only be rescaled, not augmented
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )
    
    validation_generator = val_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False # Important for confusion matrix
    )
    
    num_classes = len(train_generator.class_indices)
    print(f"Found {num_classes} classes.")
    
    if num_classes == 0:
        print("No classes found. Please check dataset directory structure.")
        return
        
    # Save class indices to a file for inference
    print("Saving class indices to 'class_indices.json'...")
    with open('class_indices.json', 'w') as f:
        json.dump(train_generator.class_indices, f)
        
    print("Building model...")
    model = build_model(num_classes)
    
    # Callbacks
    checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1)
    
    callbacks_list = [checkpoint, early_stop, reduce_lr]
    
    print("Starting training...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks_list
    )
    
    print("Plotting training history...")
    plot_history(history)
    
    print("Generating Confusion Matrix...")
    plot_confusion_matrix(model, validation_generator)
    
    print("Training complete! Best model saved to:", MODEL_SAVE_PATH)

if __name__ == '__main__':
    main()
