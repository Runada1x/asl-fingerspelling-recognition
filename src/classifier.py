"""
ASL Letter Classifier Module

This module provides the machine learning classifier for recognizing
ASL fingerspelling letters from hand landmark data.

The classifier uses a Random Forest model trained on normalized
hand landmark features extracted by the HandDetector.
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix


class ASLClassifier:
    """
    Classifier for ASL fingerspelling recognition.
    
    Uses a Random Forest classifier trained on hand landmark data
    to predict ASL alphabet letters (A-Z).
    
    Attributes:
        model: The trained sklearn classifier
        labels: List of class labels (A-Z)
        is_trained: Whether the model has been trained
    """
    
    # ASL Alphabet labels (excluding J and Z which require motion)
    LABELS = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # 24 static letters
    
    def __init__(self, model_path=None):
        """
        Initialize the classifier.
        
        Args:
            model_path: Path to a pre-trained model file (optional)
        """
        self.model = None
        self.is_trained = False
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Train the classifier on landmark data.
        
        Args:
            X: Feature array of shape (n_samples, 63)
            y: Label array of shape (n_samples,)
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            dict: Training results including accuracy and classification report
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Initialize Random Forest classifier
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1  # Use all CPU cores
        )
        
        # Train the model
        print("Training classifier...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        train_accuracy = self.model.score(X_train, y_train)
        test_accuracy = self.model.score(X_test, y_test)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y, cv=5)
        
        # Predictions for detailed report
        y_pred = self.model.predict(X_test)
        
        results = {
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "classification_report": classification_report(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred)
        }
        
        print(f"\nTraining Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Cross-Validation: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        print(f"\nClassification Report:\n{results['classification_report']}")
        
        return results
    
    def predict(self, landmarks):
        """
        Predict the ASL letter from hand landmarks.
        
        Args:
            landmarks: Normalized landmark array of shape (63,)
            
        Returns:
            str: Predicted letter
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained. Call train() or load_model() first.")
        
        # Reshape for single prediction
        landmarks = np.array(landmarks).reshape(1, -1)
        
        prediction = self.model.predict(landmarks)
        return prediction[0]
    
    def predict_proba(self, landmarks):
        """
        Get prediction probabilities for all classes.
        
        Args:
            landmarks: Normalized landmark array of shape (63,)
            
        Returns:
            tuple: (predicted_letter, confidence, all_probabilities)
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained. Call train() or load_model() first.")
        
        landmarks = np.array(landmarks).reshape(1, -1)
        
        probabilities = self.model.predict_proba(landmarks)[0]
        predicted_idx = np.argmax(probabilities)
        confidence = probabilities[predicted_idx]
        predicted_letter = self.model.classes_[predicted_idx]
        
        return predicted_letter, confidence, probabilities
    
    def save_model(self, path):
        """
        Save the trained model to a file.
        
        Args:
            path: File path to save the model
        """
        if not self.is_trained:
            raise ValueError("No trained model to save.")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """
        Load a trained model from a file.
        
        Args:
            path: File path to load the model from
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        self.model = joblib.load(path)
        self.is_trained = True
        print(f"Model loaded from {path}")
    
    def get_feature_importance(self):
        """
        Get feature importance scores from the trained model.
        
        Returns:
            numpy.ndarray: Feature importance scores
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained.")
        
        return self.model.feature_importances_
