"""
Data Collection Tool for ASL Training Data

This script provides an interactive tool for collecting hand landmark
data for training the ASL classifier. It captures webcam frames,
detects hand landmarks, and saves them with corresponding labels.

Usage:
    python data_collection.py
    
Follow the on-screen prompts to record gestures for each letter.
"""

import os
import cv2
import numpy as np
import time
from hand_detector import HandDetector


# Configuration
DATA_DIR = "../data/landmarks"
SAMPLES_PER_LETTER = 100  # Number of samples to collect per letter
CAPTURE_DELAY = 0.1  # Delay between captures in seconds

# Letters to collect (excluding J and Z which require motion)
LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")


def create_data_directory():
    """Create the data directory if it doesn't exist."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created data directory: {DATA_DIR}")


def collect_data_for_letter(letter, detector, cap):
    """
    Collect landmark data for a single letter.
    
    Args:
        letter: The letter to collect data for
        detector: HandDetector instance
        cap: OpenCV VideoCapture object
        
    Returns:
        list: Collected landmark arrays
    """
    samples = []
    print(f"\n{'='*50}")
    print(f"Collecting data for letter: {letter}")
    print(f"{'='*50}")
    print(f"Show the ASL sign for '{letter}' to the camera.")
    print("Press 's' to start recording, 'q' to skip this letter.")
    
    # Wait for user to be ready
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)  # Mirror the frame
        frame, hands = detector.find_hands(frame)
        
        # Display instructions
        cv2.putText(frame, f"Letter: {letter}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press 's' to start, 'q' to skip", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if hands:
            cv2.putText(frame, "Hand detected!", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Data Collection", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            break
        elif key == ord('q'):
            print(f"Skipping letter {letter}")
            return samples
    
    # Start collecting samples
    print(f"Recording {SAMPLES_PER_LETTER} samples for '{letter}'...")
    print("Keep your hand steady in the gesture position.")
    
    collected = 0
    last_capture_time = 0
    
    while collected < SAMPLES_PER_LETTER:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        frame, hands = detector.find_hands(frame)
        
        current_time = time.time()
        
        if hands and (current_time - last_capture_time) >= CAPTURE_DELAY:
            # Get normalized landmarks
            landmarks = detector.normalize_landmarks(hands[0])
            samples.append(landmarks)
            collected += 1
            last_capture_time = current_time
        
        # Display progress
        progress = int((collected / SAMPLES_PER_LETTER) * 100)
        cv2.putText(frame, f"Letter: {letter}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Progress: {collected}/{SAMPLES_PER_LETTER} ({progress}%)", 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Progress bar
        bar_width = 300
        bar_height = 20
        filled = int((collected / SAMPLES_PER_LETTER) * bar_width)
        cv2.rectangle(frame, (10, 90), (10 + bar_width, 90 + bar_height), (100, 100, 100), -1)
        cv2.rectangle(frame, (10, 90), (10 + filled, 90 + bar_height), (0, 255, 0), -1)
        
        if not hands:
            cv2.putText(frame, "No hand detected!", (10, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Data Collection", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Collection interrupted.")
            break
    
    print(f"Collected {len(samples)} samples for '{letter}'")
    return samples


def save_data(all_data, all_labels):
    """
    Save collected data to numpy files.
    
    Args:
        all_data: List of landmark arrays
        all_labels: List of corresponding labels
    """
    X = np.array(all_data)
    y = np.array(all_labels)
    
    np.save(os.path.join(DATA_DIR, "X_landmarks.npy"), X)
    np.save(os.path.join(DATA_DIR, "y_labels.npy"), y)
    
    print(f"\nData saved to {DATA_DIR}")
    print(f"Total samples: {len(X)}")
    print(f"Feature shape: {X.shape}")
    print(f"Unique labels: {np.unique(y)}")


def main():
    """Main data collection loop."""
    print("="*60)
    print("ASL Fingerspelling Data Collection Tool")
    print("="*60)
    print("\nThis tool will help you collect training data for ASL letters.")
    print("You will be asked to show each letter sign to the camera.")
    print(f"Collecting {SAMPLES_PER_LETTER} samples per letter.")
    print("\nPress 'q' at any time to quit.\n")
    
    create_data_directory()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize hand detector
    detector = HandDetector(max_hands=1, detection_confidence=0.7)
    
    all_data = []
    all_labels = []
    
    try:
        for letter in LETTERS:
            samples = collect_data_for_letter(letter, detector, cap)
            
            if samples:
                all_data.extend(samples)
                all_labels.extend([letter] * len(samples))
            
            # Brief pause between letters
            print("\nMoving to next letter in 2 seconds...")
            time.sleep(2)
        
        if all_data:
            save_data(all_data, all_labels)
        else:
            print("No data collected.")
            
    except KeyboardInterrupt:
        print("\n\nCollection interrupted by user.")
        if all_data:
            save_response = input("Save collected data? (y/n): ")
            if save_response.lower() == 'y':
                save_data(all_data, all_labels)
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.release()
        print("\nData collection complete.")


if __name__ == "__main__":
    main()
