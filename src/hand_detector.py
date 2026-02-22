﻿"""
Hand Detection Module using MediaPipe Tasks API

Compatible with mediapipe >= 0.10.30 (new Tasks API - mp.solutions removed).

References:
    https://developers.google.com/mediapipe/solutions/vision/hand_landmarker
"""

import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarksConnections
import numpy as np

# ------------------------------------------------------------------
# Locate / auto-download the model file
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL_CANDIDATES = [
    os.path.join(_HERE, "hand_landmarker.task"),
    os.path.join(os.path.dirname(_HERE), "hand_landmarker.task"),
    os.path.join(os.path.expanduser("~"), "Documents", "hand_landmarker.task"),
]
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

def _find_or_download_model():
    for path in _MODEL_CANDIDATES:
        if os.path.exists(path):
            return path
    dest = _MODEL_CANDIDATES[2]
    print(f"[HandDetector] Downloading hand_landmarker.task -> {dest}")
    urllib.request.urlretrieve(_MODEL_URL, dest)
    print("[HandDetector] Download complete.")
    return dest

_MODEL_PATH = _find_or_download_model()
_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS


class HandDetector:
    """
    MediaPipe hand detector (Tasks API).

    Detects hands in video frames / static images and returns 21 landmarks
    (x, y, z) per hand - identical interface to the original solutions-based
    version so all other project files remain unchanged.

    Attributes:
        max_hands (int): Maximum hands to detect.
        detection_confidence (float): Minimum detection confidence.
        tracking_confidence (float): Minimum tracking confidence.
    """

    def __init__(
        self,
        max_hands=1,
        detection_confidence=0.7,
        presence_confidence=0.5,
        tracking_confidence=0.5,
        static_image_mode=False,
    ):
        """
        Initialise the hand detector.

        Args:
            max_hands: Maximum hands to detect (default 1).
            detection_confidence: Detection confidence threshold (default 0.7).
            tracking_confidence: Tracking confidence threshold (default 0.5).
            static_image_mode: IMAGE mode for static images; VIDEO mode for
                               live streams (default False = VIDEO).
        """
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.presence_confidence = presence_confidence
        self.tracking_confidence = tracking_confidence
        self.static_image_mode = static_image_mode
        self._start_ms = int(time.monotonic() * 1000)

        running_mode = (vision.RunningMode.IMAGE
                        if static_image_mode
                        else vision.RunningMode.VIDEO)

        base_options = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def find_hands(self, frame, draw=True):
        """
        Detect hands in a frame and optionally draw landmarks.

        Args:
            frame: BGR image frame from OpenCV.
            draw: Whether to draw landmarks on the frame (default True).

        Returns:
            tuple: (processed_frame, list_of_hand_landmarks)
                   Each element in the list is a list of 21 [x, y, z] values.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.static_image_mode:
            result = self._landmarker.detect(mp_img)
        else:
            ts_ms = int(time.monotonic() * 1000) - self._start_ms
            result = self._landmarker.detect_for_video(mp_img, ts_ms)

        h, w = frame.shape[:2]
        all_hands = []

        for hand_lms in result.hand_landmarks:
            landmarks = [[lm.x, lm.y, lm.z] for lm in hand_lms]
            all_hands.append(landmarks)

            if draw:
                # Draw connections
                for conn in _CONNECTIONS:
                    p1 = hand_lms[conn.start]
                    p2 = hand_lms[conn.end]
                    cv2.line(frame,
                             (int(p1.x * w), int(p1.y * h)),
                             (int(p2.x * w), int(p2.y * h)),
                             (0, 200, 0), 2)
                # Draw landmark dots
                for lm in hand_lms:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)
                    cv2.circle(frame, (cx, cy), 5, (0, 150, 0), 1)

        return frame, all_hands

    def get_landmark_array(self, hand_landmarks):
        """
        Convert hand landmarks to a flat numpy array for classification.

        The 21 landmarks are flattened into a 1D array of 63 values
        (21 landmarks x 3 coordinates).

        Args:
            hand_landmarks: List of [x, y, z] coordinates for 21 landmarks.

        Returns:
            numpy.ndarray: Flattened array of shape (63,)
        """
        return np.array(hand_landmarks).flatten()

    def normalize_landmarks(self, hand_landmarks, image_width=1.0, image_height=1.0):
        """
        Normalize landmarks relative to the wrist position and scale.

        Makes features position-invariant and scale-invariant for better classification.

        Args:
            hand_landmarks: List of [x, y, z] coordinates for 21 landmarks.
            image_width: Width of the image (default 1.0).
            image_height: Height of the image (default 1.0).

        Returns:
            numpy.ndarray: Normalized and flattened landmark array (63,)
        """
        landmarks = np.array(hand_landmarks, dtype=np.float32)
        
        # Convert to aspect-ratio corrected coordinates
        landmarks[:, 0] *= image_width
        landmarks[:, 1] *= image_height
        landmarks[:, 2] *= image_width  # z is roughly same scale as x
        
        # Position invariant: subtract wrist
        wrist = landmarks[0]
        normalized = landmarks - wrist
        
        # Scale invariant: divide by maximum distance from wrist
        max_dist = np.max(np.linalg.norm(normalized, axis=1))
        if max_dist > 1e-6:
            normalized /= max_dist
            
        return normalized.flatten()

    def release(self):
        """Release MediaPipe resources."""
        self._landmarker.close()


# Landmark indices for reference
LANDMARK_NAMES = {
    0: "WRIST",
    1: "THUMB_CMC",
    2: "THUMB_MCP",
    3: "THUMB_IP",
    4: "THUMB_TIP",
    5: "INDEX_FINGER_MCP",
    6: "INDEX_FINGER_PIP",
    7: "INDEX_FINGER_DIP",
    8: "INDEX_FINGER_TIP",
    9: "MIDDLE_FINGER_MCP",
    10: "MIDDLE_FINGER_PIP",
    11: "MIDDLE_FINGER_DIP",
    12: "MIDDLE_FINGER_TIP",
    13: "RING_FINGER_MCP",
    14: "RING_FINGER_PIP",
    15: "RING_FINGER_DIP",
    16: "RING_FINGER_TIP",
    17: "PINKY_MCP",
    18: "PINKY_PIP",
    19: "PINKY_DIP",
    20: "PINKY_TIP",
}
