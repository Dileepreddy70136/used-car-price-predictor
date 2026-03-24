"""
train_cnn.py — Train MobileNetV2 for Car Condition Classification
==================================================================
Transfer Learning Pipeline:
1. Load MobileNetV2 pretrained on ImageNet (feature extraction)
2. Freeze base layers
3. Add custom classification head (Good / Average / Bad)
4. Train on car damage images
5. Evaluate and save model

Architecture:
  MobileNetV2 (frozen) → GlobalAvgPool → Dense(128) → Dropout → Dense(3, softmax)
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Add parent directory to path for config import ──────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DAMAGE_IMG_DIR, CNN_MODEL_PATH, EVAL_DIR, METADATA_PATH,
    IMG_SIZE, IMG_SHAPE, BATCH_SIZE, CNN_EPOCHS, CNN_LEARNING_RATE,
    NUM_CNN_CLASSES, CNN_CLASSES
)

# ─── Check TensorFlow availability ──────────────────────────────
try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    print(f"TensorFlow version: {tf.__version__}")
except ImportError:
    print("ERROR: TensorFlow is required for CNN training.")
    print("Install with: pip install tensorflow")
    sys.exit(1)


def create_data_generators():
    """
    Create training and validation image data generators.
    
    Uses ImageDataGenerator for:
    - Real-time data augmentation (rotation, flip, zoom, shift)
    - Automatic class label assignment from directory structure
    - 80/20 train/validation split
    
    Returns:
        tuple: (train_generator, val_generator, class_names)
    """
    print("\n  Setting up data generators...")
    
    # ─── Data augmentation for training ──────────────────────────
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 127.5,           # Scale to [-1, 1] for MobileNetV2
        preprocessing_function=lambda x: x - 1.0,
        rotation_range=20,              # Random rotation
        width_shift_range=0.15,         # Horizontal shift
        height_shift_range=0.15,        # Vertical shift
        horizontal_flip=True,           # Random horizontal flip
        zoom_range=0.15,                # Random zoom
        brightness_range=[0.8, 1.2],    # Brightness variation
        fill_mode="nearest",            # Fill strategy
        validation_split=0.2            # 20% for validation
    )
    
    # ─── Training generator ──────────────────────────────────────
    train_generator = train_datagen.flow_from_directory(
        DAMAGE_IMG_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True
    )
    
    # ─── Validation generator ────────────────────────────────────
    val_generator = train_datagen.flow_from_directory(
        DAMAGE_IMG_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )
    
    # ─── Print class information ─────────────────────────────────
    class_names = list(train_generator.class_indices.keys())
    print(f"  Classes: {class_names}")
    print(f"  Training samples: {train_generator.samples}")
    print(f"  Validation samples: {val_generator.samples}")
    
    return train_generator, val_generator, class_names


def build_model():
    """
    Build MobileNetV2-based transfer learning model.
    
    Architecture:
    1. MobileNetV2 base (pretrained on ImageNet, FROZEN)
    2. Global Average Pooling
    3. Dense(128, ReLU) → BatchNorm → Dropout(0.3)
    4. Dense(64, ReLU) → BatchNorm → Dropout(0.2)
    5. Dense(3, Softmax) — Output (good/average/bad)
    
    Returns:
        tf.keras.Model: Compiled model ready for training
    """
    print("\n  Building MobileNetV2 transfer learning model...")
    
    # ─── Load MobileNetV2 without top classification layers ─────
    base_model = MobileNetV2(
        input_shape=IMG_SHAPE,
        include_top=False,          # Remove original classifier
        weights="imagenet"          # Use ImageNet pretrained weights
    )
    
    # ─── Freeze all base model layers ────────────────────────────
    # This prevents destroying pretrained features during training
    base_model.trainable = False
    
    print(f"  Base model layers: {len(base_model.layers)} (all frozen)")
    
    # ─── Build custom classification head ────────────────────────
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),       # Convert feature maps to vector
        
        Dense(128, activation="relu"),  # First hidden layer
        BatchNormalization(),
        Dropout(0.3),                   # Regularization
        
        Dense(64, activation="relu"),   # Second hidden layer
        BatchNormalization(),
        Dropout(0.2),
        
        Dense(NUM_CNN_CLASSES, activation="softmax")  # Output: 3 classes
    ])
    
    # ─── Compile model ───────────────────────────────────────────
    model.compile(
        optimizer=Adam(learning_rate=CNN_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # ─── Print model summary ─────────────────────────────────────
    print("\n  Model Architecture:")
    model.summary(print_fn=lambda x: print(f"    {x}"))
    
    return model


def train_model(model, train_gen, val_gen):
    """
    Train the CNN model with callbacks.
    
    Uses:
    - EarlyStopping: Stop if validation loss doesn't improve for 5 epochs
    - ReduceLROnPlateau: Reduce learning rate on plateau
    
    Args:
        model: Compiled Keras model
        train_gen: Training data generator
        val_gen: Validation data generator
        
    Returns:
        tf.keras.callbacks.History: Training history
    """
    print(f"\n  Training for up to {CNN_EPOCHS} epochs...\n")
    
    # ─── Define callbacks ────────────────────────────────────────
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # ─── Train ───────────────────────────────────────────────────
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=CNN_EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def evaluate_and_save(model, val_gen, history, class_names):
    """
    Evaluate model performance and save artifacts.
    
    Generates:
    - Training/validation accuracy and loss plots
    - Confusion-style accuracy report
    - Saves trained model as .h5 file
    
    Args:
        model: Trained Keras model
        val_gen: Validation data generator
        history: Training history object
        class_names: List of class names
    """
    # ─── Evaluate on validation set ──────────────────────────────
    print("\n  Evaluating model on validation set...")
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"  Validation Loss: {val_loss:.4f}")
    print(f"  Validation Accuracy: {val_acc:.4f} ({val_acc*100:.1f}%)")
    
    # ─── Save training history plots ─────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", 
                 color="#6366f1", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", 
                 color="#ef4444", linewidth=2)
    axes[0].set_title("CNN Training Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(history.history["loss"], label="Train Loss", 
                 color="#6366f1", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss", 
                 color="#ef4444", linewidth=2)
    axes[1].set_title("CNN Training Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(EVAL_DIR, "cnn_training_history.png")
    plt.savefig(plot_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Training plots saved to: {plot_path}")
    
    # ─── Save model ──────────────────────────────────────────────
    model.save(CNN_MODEL_PATH)
    print(f"  CNN model saved to: {CNN_MODEL_PATH}")
    
    return val_loss, val_acc


def main():
    """Main CNN training pipeline."""
    print("=" * 60)
    print("  CNN TRAINING: Car Condition Classification")
    print("  Model: MobileNetV2 (Transfer Learning)")
    print("=" * 60)
    
    # ─── Step 1: Create data generators ──────────────────────────
    train_gen, val_gen, class_names = create_data_generators()
    
    # ─── Step 2: Build model ─────────────────────────────────────
    model = build_model()
    
    # ─── Step 3: Train ───────────────────────────────────────────
    history = train_model(model, train_gen, val_gen)
    
    # ─── Step 4: Evaluate and save ───────────────────────────────
    val_loss, val_acc = evaluate_and_save(model, val_gen, history, class_names)
    
    print("\n" + "=" * 60)
    print(f"  CNN TRAINING COMPLETE!")
    print(f"  Validation Accuracy: {val_acc*100:.1f}%")
    print("=" * 60)
    
    return val_acc


if __name__ == "__main__":
    main()
