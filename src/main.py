"""
Real-Time ASL Sign Language Recognition

Main application that provides real-time ASL fingerspelling recognition
using webcam input. The system detects hand landmarks and classifies
them into ASL alphabet letters.

Usage:
    python main.py

Controls:
    q - Quit the application
    c - Clear the current word
    space - Add a space (start new word)
    backspace - Delete last letter
"""

import os
import cv2
import time
import argparse
import numpy as np
from hand_detector import HandDetector
from classifier import ASLClassifier


# Configuration (paths relative to this file)
_HERE = os.path.dirname(os.path.abspath(__file__))
# Prefer C: drive model (larger, up-to-date) if it exists, fall back to repo models/
_MODEL_C = "C:/Users/oi22542/Documents/asl_classifier.pkl"
_MODEL_REPO = os.path.normpath(os.path.join(_HERE, "..", "models", "asl_classifier.pkl"))
MODEL_PATH = _MODEL_C if os.path.exists(_MODEL_C) else _MODEL_REPO
CONFIDENCE_THRESHOLD = 0.4  # Minimum confidence to accept prediction
PREDICTION_BUFFER_SIZE = 3  # Number of frames to buffer for smoothing
DWELL_TIME_SECONDS = 1.5  # Hold time required to commit a letter
RELEASE_CONFIDENCE_THRESHOLD = 0.45  # Confidence below which we consider the gesture "released"
RELEASE_BUFFER_FRAMES = 4  # Frames that must indicate release before re-arming
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720


# ----------------------------
# Camera helpers (module level)
# ----------------------------

_CLI_CAMERA_INDEX = -1


def _try_open_camera(index, backend):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    # Some Windows backends report opened but fail on read.
    ret, _ = cap.read()
    if not ret:
        cap.release()
        return None
    return cap


def _open_camera():
    backends = [
        getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        cv2.CAP_ANY,
    ]

    if _CLI_CAMERA_INDEX is not None and _CLI_CAMERA_INDEX >= 0:
        for backend in backends:
            cap = _try_open_camera(_CLI_CAMERA_INDEX, backend)
            if cap is not None:
                return cap
        return None

    for index in (0, 1, 2):
        for backend in backends:
            cap = _try_open_camera(index, backend)
            if cap is not None:
                return cap
    return None


class SignLanguageRecognizer:
    """
    Main application class for real-time ASL recognition.
    
    Integrates hand detection, classification, and display
    for a complete sign language recognition system.
    """
    
    def __init__(
        self,
        dwell_time_seconds=DWELL_TIME_SECONDS,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        debug=False,
        scale_normalize=False,
        mirror=True,
        detector_detection_conf=0.5,
        detector_presence_conf=0.4,
        detector_tracking_conf=0.4,
        adaptive_threshold=True,
    ):
        """Initialize the recognizer components."""
        print("Initializing Sign Language Recognizer...")
        
        # Initialize hand detector
        self.detector = HandDetector(
            max_hands=1,
            detection_confidence=float(detector_detection_conf),
            presence_confidence=float(detector_presence_conf),
            tracking_confidence=float(detector_tracking_conf),
        )
        
        # Initialize classifier
        self.classifier = ASLClassifier(MODEL_PATH)
        
        # State variables
        self.current_word = ""
        self.all_text = ""
        self.prediction_buffer = []

        # Commit (typing) state: require a stable prediction held for a dwell time.
        # After committing, wait for a "release" (gesture changes / disappears) to
        # avoid spamming the same letter.
        self.stable_letter = None
        self.stable_start_time = 0.0
        self.stable_confidence = 0.0
        self.waiting_for_release = False
        self.last_committed_letter = ""
        self.last_committed_time = 0.0
        self.release_counter = 0
        self.last_dwell_progress = 0.0
        self.last_raw = (None, 0.0)
        self.debug = bool(debug)
        self.scale_normalize = bool(scale_normalize)
        self.mirror = bool(mirror)
        self.adaptive_threshold = bool(adaptive_threshold)
        self._last_debug_print = 0.0
        self.dwell_time_seconds = float(dwell_time_seconds)
        self.confidence_threshold = float(confidence_threshold)

        self.last_hand_scale = 0.0
        self.last_effective_threshold = float(confidence_threshold)

        # FPS calculation
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.fps = 0

        print("Initialization complete!")

    def get_features(self, hand_landmarks, w, h):
        """Convert raw landmarks into the feature vector expected by the classifier."""
        feats = self.detector.normalize_landmarks(hand_landmarks, w, h)

        # Track an approximate scale (used for adaptive thresholding / debugging)
        lms = np.array(hand_landmarks, dtype=np.float32)
        wrist = lms[0]
        middle_mcp = lms[9]
        scale = float(np.linalg.norm(middle_mcp - wrist))
        self.last_hand_scale = scale

        return feats

    def get_effective_threshold(self):
        """Lower the commit threshold slightly when the hand is small/far."""
        base = float(self.confidence_threshold)
        if not self.adaptive_threshold:
            self.last_effective_threshold = base
            return base

        # Heuristic: when the detected hand is small, landmarks are noisier and
        # confidence drops. Relax threshold by up to 0.12.
        scale = float(getattr(self, "last_hand_scale", 0.0))
        target = 0.22  # typical mid-range scale in normalized coords
        if scale <= 1e-6:
            self.last_effective_threshold = base
            return base

        if scale >= target:
            eff = base
        else:
            frac = min(1.0, max(0.0, (target - scale) / target))
            eff = max(0.25, base - 0.12 * frac)

        self.last_effective_threshold = eff
        return eff
    
    def get_smoothed_prediction(self, letter, confidence):
        """
        Smooth predictions using a buffer to reduce noise.
        
        Args:
            letter: Predicted letter
            confidence: Prediction confidence
            
        Returns:
            tuple: (smoothed_letter, average_confidence) or (None, 0)
        """
        self.prediction_buffer.append((letter, confidence))
        
        # Keep buffer at fixed size
        if len(self.prediction_buffer) > PREDICTION_BUFFER_SIZE:
            self.prediction_buffer.pop(0)
        
        # Need full buffer for smoothing
        if len(self.prediction_buffer) < PREDICTION_BUFFER_SIZE:
            return None, 0
        
        # Count occurrences of each letter
        letter_counts = {}
        letter_confidences = {}
        
        for l, c in self.prediction_buffer:
            letter_counts[l] = letter_counts.get(l, 0) + 1
            if l not in letter_confidences:
                letter_confidences[l] = []
            letter_confidences[l].append(c)
        
        # Find most common letter
        most_common = max(letter_counts, key=letter_counts.get)
        count = letter_counts[most_common]
        
        # Require majority agreement
        if count >= PREDICTION_BUFFER_SIZE * 0.6:
            avg_confidence = np.mean(letter_confidences[most_common])
            return most_common, avg_confidence
        
        return None, 0
    
    def update_commit_state(self, letter, confidence, hand_detected):
        """Update dwell/release state and commit a letter when appropriate.

        Returns:
            tuple: (committed: bool, dwell_progress: float)
        """
        now = time.time()

        if not hand_detected:
            # No hand => fully reset and re-arm.
            self.stable_letter = None
            self.stable_start_time = 0.0
            self.stable_confidence = 0.0
            self.waiting_for_release = False
            self.release_counter = 0
            self.last_dwell_progress = 0.0
            self.prediction_buffer.clear()
            return False, 0.0

        if not letter:
            # Hand present but no stable prediction yet: reset dwell timer, but keep
            # the smoothing buffer so it can stabilize.
            self.stable_letter = None
            self.stable_start_time = 0.0
            self.stable_confidence = 0.0
            self.last_dwell_progress = 0.0
            return False, 0.0

        # If we've just committed a letter, wait until the gesture changes/disappears.
        if self.waiting_for_release:
            released_this_frame = (
                (confidence < RELEASE_CONFIDENCE_THRESHOLD)
                or (letter != self.last_committed_letter)
            )
            self.release_counter = self.release_counter + 1 if released_this_frame else 0

            if self.release_counter >= RELEASE_BUFFER_FRAMES:
                self.waiting_for_release = False
                self.release_counter = 0
                self.stable_letter = None
                self.stable_start_time = 0.0
                self.stable_confidence = 0.0
                self.last_dwell_progress = 0.0

            return False, 0.0

        # Start / update stability timer.
        if letter != self.stable_letter:
            self.stable_letter = letter
            self.stable_start_time = now
            self.stable_confidence = confidence
            self.last_dwell_progress = 0.0
            return False, 0.0

        # Same stable letter: update confidence and progress toward dwell commit.
        self.stable_confidence = float(confidence)
        dwell_progress = min(1.0, max(0.0, (now - self.stable_start_time) / self.dwell_time_seconds))
        self.last_dwell_progress = dwell_progress

        if dwell_progress >= 1.0 and confidence >= self.confidence_threshold:
            self.current_word += letter
            self.last_committed_letter = letter
            self.waiting_for_release = True
            self.last_committed_time = now
            self.release_counter = 0
            self.prediction_buffer.clear()
            return True, 1.0

        return False, dwell_progress
    
    def draw_ui(self, frame, prediction=None, confidence=0, hand_detected=False):
        """
        Draw the user interface overlay on the frame.
        
        Args:
            frame: Video frame to draw on
            prediction: Current predicted letter
            confidence: Prediction confidence
            hand_detected: Whether a hand is detected
        """
        height, width = frame.shape[:2]
        
        # Semi-transparent overlay for text area
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Title
        cv2.putText(frame, "ASL Fingerspelling Recognition", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (width - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Current prediction (always show if available; commit uses threshold)
        if prediction:
            meets = confidence >= self.confidence_threshold
            if meets:
                color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255)
                label = f"Letter: {prediction} ({confidence:.0%})"
            else:
                color = (0, 165, 255)  # orange-ish
                label = f"Top: {prediction} ({confidence:.0%})  <  thr {self.last_effective_threshold:.0%}"

            cv2.putText(frame, label, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Dwell progress ring
            if hand_detected:
                center = (int(width / 2), 60)
                radius = 30
                cv2.circle(frame, center, radius, (100, 100, 100), 2)
                angle = int(360 * float(getattr(self, "last_dwell_progress", 0.0)))
                cv2.ellipse(frame, center, (radius, radius), 0, 0, angle, color, 4)
                
        elif hand_detected:
            cv2.putText(frame, "Analyzing...", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        else:
            cv2.putText(frame, "Show hand sign", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
        
        # Current word and text
        display_text = self.all_text + self.current_word + "_"
        cv2.putText(frame, f"Text: {display_text}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Bottom instructions
        instructions = "Q:Quit | C:Clear | Space:New Word | Backspace:Delete"
        cv2.putText(frame, instructions, (10, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Hand detection indicator
        indicator_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.circle(frame, (width - 30, 70), 15, indicator_color, -1)
        cv2.putText(frame, "Hand", (width - 80, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Debug overlay (optional)
        if getattr(self, "debug", False):
            raw_letter, raw_conf = getattr(self, "last_raw", (None, 0.0))
            status = "ARMED" if not self.waiting_for_release else f"WAIT_RELEASE({self.release_counter}/{RELEASE_BUFFER_FRAMES})"
            cv2.putText(frame, f"Raw: {raw_letter} ({raw_conf:.0%})", (10, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
            cv2.putText(frame, f"State: {status} | Dwell: {self.last_dwell_progress:.2f} | Scale: {self.last_hand_scale:.3f}", (10, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
    
    def update_fps(self):
        """Calculate and update FPS."""
        self.fps_frame_count += 1
        elapsed = time.time() - self.fps_start_time
        
        if elapsed >= 1.0:
            self.fps = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_start_time = time.time()
    
    def run(self):
        """Main application loop."""
        print("\n" + "="*50)
        print("Starting Real-Time Recognition")
        print("="*50)
        print("\nControls:")
        print("  q - Quit")
        print("  c - Clear all text")
        print("  space - Add space (new word)")
        print("  backspace - Delete last letter")
        print("\nShow ASL fingerspelling signs to the camera!")
        print("-"*50 + "\n")
        
        # Initialize camera (robust on Windows: try backends / indices)
        cap = _open_camera()
        if cap is None:
            print("Error: Could not open camera.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to read frame.")
                    break

                # Optionally mirror the frame BEFORE detection.
                # Note: mirroring changes landmark x-coordinates and must match training.
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                frame, hands = self.detector.find_hands(frame)
                
                prediction = None
                confidence = 0
                hand_detected = len(hands) > 0
                
                if hand_detected:
                    h, w = frame.shape[:2]
                    # Get feature vector
                    landmarks = self.get_features(hands[0], w, h)
                    
                    # Get prediction with confidence
                    letter, conf, _ = self.classifier.predict_proba(landmarks)
                    self.last_raw = (letter, float(conf))
                    
                    # Apply smoothing
                    smooth_letter, smooth_conf = self.get_smoothed_prediction(letter, conf)

                    if self.debug:
                        now = time.time()
                        if now - self._last_debug_print >= 0.5:
                            mag = float(np.mean(np.abs(landmarks)))
                            print(
                                f"raw={letter}:{conf:.2f} smooth={smooth_letter}:{smooth_conf:.2f} "
                                f"state={'WAIT' if self.waiting_for_release else 'ARM'} dwell={self.last_dwell_progress:.2f} "
                                f"feat|meanabs={mag:.3f}"
                            )
                            self._last_debug_print = now
                    
                    if smooth_letter:
                        prediction = smooth_letter
                        confidence = smooth_conf

                        effective_threshold = self.get_effective_threshold()
                        if smooth_conf >= effective_threshold:
                            committed, _ = self.update_commit_state(prediction, confidence, hand_detected)
                            if committed:
                                print(f"Added: {prediction} (confidence: {confidence:.0%})")
                        else:
                            # Stable prediction but not confident enough to commit.
                            self.update_commit_state(None, 0.0, hand_detected)
                    else:
                        # No stable prediction yet.
                        self.update_commit_state(None, 0.0, hand_detected)
                else:
                    self.update_commit_state(None, 0.0, hand_detected)
                
                # Draw UI
                self.draw_ui(frame, prediction, confidence, hand_detected)
                
                # Update FPS
                self.update_fps()
                
                # Display frame
                cv2.imshow("ASL Recognition", frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    self.current_word = ""
                    self.all_text = ""
                    print("Text cleared.")
                elif key == ord(' '):
                    self.all_text += self.current_word + " "
                    self.current_word = ""
                    print("Space added.")
                elif key == 8:  # Backspace
                    if self.current_word:
                        self.current_word = self.current_word[:-1]
                    elif self.all_text:
                        self.all_text = self.all_text.rstrip()
                        if ' ' in self.all_text:
                            self.all_text, self.current_word = self.all_text.rsplit(' ', 1)
                            self.all_text += ' '
                        else:
                            self.current_word = self.all_text
                            self.all_text = ""
                    print(f"Deleted. Current: {self.all_text + self.current_word}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.detector.release()
            print("\nApplication closed.")
            print(f"Final text: {self.all_text + self.current_word}")


def check_model_exists():
    """Check if the trained model exists."""
    if not os.path.exists(MODEL_PATH):
        print("="*50)
        print("ERROR: Trained model not found!")
        print("="*50)
        print(f"\nLooking for: {MODEL_PATH}")
        print("\nPlease run the following steps first:")
        print("1. python data_collection.py  (collect training data)")
        print("2. python train_model.py      (train the model)")
        print("\nThen run this script again.")
        return False
    return True


def main():
    """Main entry point."""
    print("\n" + "="*60)
    print("   Real-Time ASL Sign Language Recognition System")
    print("="*60 + "\n")

    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--dwell",
        type=float,
        default=DWELL_TIME_SECONDS,
        help=f"Seconds to hold a stable sign before committing (default: {DWELL_TIME_SECONDS})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Minimum confidence to accept a prediction (default: {CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument("--detect", type=float, default=0.5, help="Hand detection confidence (lower helps far hands)")
    parser.add_argument("--presence", type=float, default=0.4, help="Hand presence confidence (lower helps far hands)")
    parser.add_argument("--track", type=float, default=0.4, help="Hand tracking confidence")
    parser.add_argument(
        "--adaptive-threshold",
        type=int,
        default=1,
        help="1=relax threshold slightly when hand is small/far (default), 0=off",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=-1,
        help="Camera index to use (default: auto-try 0/1/2)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show debug overlay (raw prediction + state)",
    )
    parser.add_argument(
        "--scale-norm",
        action="store_true",
        help="Experiment: scale-normalize landmarks before classification (may require retraining for best accuracy)",
    )
    parser.add_argument(
        "--mirror",
        type=int,
        default=1,
        help="1=mirror frame before detection (default), 0=no mirror",
    )
    args = parser.parse_args()

    global _CLI_CAMERA_INDEX
    _CLI_CAMERA_INDEX = args.camera
    
    # Check for trained model
    if not check_model_exists():
        return
    
    # Create and run the recognizer
    recognizer = SignLanguageRecognizer(
        dwell_time_seconds=args.dwell,
        confidence_threshold=args.threshold,
        debug=args.debug,
        scale_normalize=args.scale_norm,
        mirror=bool(args.mirror),
        detector_detection_conf=args.detect,
        detector_presence_conf=args.presence,
        detector_tracking_conf=args.track,
        adaptive_threshold=bool(args.adaptive_threshold),
    )
    recognizer.run()


if __name__ == "__main__":
    main()
