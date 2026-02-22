"""
Model Training Script

This script loads collected landmark data and trains the ASL classifier.
The trained model is saved for use in the main application.

Usage:
    python train_model.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import argparse
from classifier import ASLClassifier


# Configuration (paths relative to this file)
_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.normpath(os.path.join(_HERE, ".."))
# Prefer C: drive (more space) for both dataset and model
_C_LANDMARKS = os.path.join(os.path.expanduser("~"), "Documents", "asl_landmarks")
_M_LANDMARKS = os.path.join(BASE_DIR, "data", "landmarks")
DATA_DIR = _C_LANDMARKS if os.path.exists(os.path.join(_C_LANDMARKS, "X_landmarks.npy")) else _M_LANDMARKS
MODEL_DIR = os.path.join(BASE_DIR, "models")
_MODEL_C = os.path.join(os.path.expanduser("~"), "Documents", "asl_classifier.pkl")
MODEL_PATH = _MODEL_C  # Save to C: drive to avoid M: space issues


def load_data():
    """
    Load training data from saved numpy files.
    
    Returns:
        tuple: (X, y) feature and label arrays
    """
    X_path = os.path.join(DATA_DIR, "X_landmarks.npy")
    y_path = os.path.join(DATA_DIR, "y_labels.npy")
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        raise FileNotFoundError(
            "Training data not found. Please run data_collection.py first."
        )
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    print(f"Loaded {len(X)} samples")
    print(f"Feature shape: {X.shape}")
    print(f"Labels: {np.unique(y)}")
    
    return X, y


def apply_scale_normalization(X):
    """Scale-normalize wrist-relative landmarks by a hand-internal distance.

    X is expected to be shape (N, 63) and wrist-relative already.
    We use the distance from wrist(0) to middle_mcp(9) as scale.
    """
    Xr = X.reshape(-1, 21, 3).astype(np.float32)
    scale = np.linalg.norm(Xr[:, 9, :] - Xr[:, 0, :], axis=1)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    Xn = (Xr / scale[:, None, None]).reshape(-1, 63)
    return Xn


def plot_confusion_matrix(cm, labels, save_path=None, show=False):
    """
    Plot and optionally save the confusion matrix.
    
    Args:
        cm: Confusion matrix array
        labels: List of class labels
        save_path: Path to save the plot (optional)
    """
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45)
    plt.yticks(tick_marks, labels)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Confusion matrix saved to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_feature_importance(importance, save_path=None, show=False):
    """
    Plot feature importance from the trained model.
    
    Args:
        importance: Feature importance array
        save_path: Path to save the plot (optional)
    """
    # Reshape to (21 landmarks, 3 coordinates)
    importance_reshaped = importance.reshape(21, 3)
    
    # Average importance per landmark
    landmark_importance = importance_reshaped.mean(axis=1)
    
    landmark_names = [
        "Wrist", "Thumb_CMC", "Thumb_MCP", "Thumb_IP", "Thumb_Tip",
        "Index_MCP", "Index_PIP", "Index_DIP", "Index_Tip",
        "Middle_MCP", "Middle_PIP", "Middle_DIP", "Middle_Tip",
        "Ring_MCP", "Ring_PIP", "Ring_DIP", "Ring_Tip",
        "Pinky_MCP", "Pinky_PIP", "Pinky_DIP", "Pinky_Tip"
    ]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(21), landmark_importance)
    plt.xticks(range(21), landmark_names, rotation=45, ha='right')
    plt.xlabel('Landmark')
    plt.ylabel('Average Importance')
    plt.title('Feature Importance by Landmark')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Feature importance plot saved to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def main():
    """Main training function."""
    print("="*60)
    print("ASL Classifier Training")
    print("="*60)

    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--scale-norm",
        action="store_true",
        help="Apply scale normalization before training (must also be enabled at inference)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show matplotlib windows (can block the terminal until closed)",
    )
    args = parser.parse_args()
    
    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Load data
    print("\n1. Loading training data...")
    X, y = load_data()

    if args.scale_norm:
        print("Applying scale normalization to training data...")
        X = apply_scale_normalization(X)
    
    # Initialize and train classifier
    print("\n2. Training classifier...")
    classifier = ASLClassifier()
    results = classifier.train(X, y)
    
    # Save the model
    print("\n3. Saving model...")
    classifier.save_model(MODEL_PATH)
    
    # Plot confusion matrix
    print("\n4. Generating evaluation plots...")
    unique_labels = np.unique(y)
    plot_confusion_matrix(
        results['confusion_matrix'], 
        unique_labels,
        save_path=os.path.join(MODEL_DIR, "confusion_matrix.png"),
        show=args.show,
    )
    
    # Plot feature importance
    importance = classifier.get_feature_importance()
    plot_feature_importance(
        importance,
        save_path=os.path.join(MODEL_DIR, "feature_importance.png"),
        show=args.show,
    )
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Test Accuracy: {results['test_accuracy']:.2%}")
    print(f"Cross-Validation: {results['cv_mean']:.2%} (+/- {results['cv_std']*2:.2%})")
    print("\nYou can now run main.py for real-time recognition.")


if __name__ == "__main__":
    main()
