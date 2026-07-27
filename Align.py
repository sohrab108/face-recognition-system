# Align.py  –  face alignment using ArcFace's alignCrop
import cv2
import numpy as np


class FaceAligner:
    """
    Wraps cv2.FaceRecognizerSF.alignCrop.

    YuNet landmark layout  (face[4:14]):
        [0,1]  right_eye
        [2,3]  left_eye
        [4,5]  nose
        [6,7]  right_mouth
        [8,9]  left_mouth

    alignCrop expects the full 15-element row:
        [x, y, w, h,
         re_x, re_y,  le_x, le_y,
         nose_x, nose_y,
         rm_x, rm_y,  lm_x, lm_y,
         score]
    """

    def __init__(self, recognizer_model):
        self.recognizer_model = recognizer_model

    def align(self, frame: np.ndarray, bbox: tuple, landmarks: list, score: float):
        """
        bbox      : (x, y, w, h)
        landmarks : 10 ints  [re_x,re_y, le_x,le_y, nose_x,nose_y, rm_x,rm_y, lm_x,lm_y]
        score     : detection confidence
        Returns aligned 112×112 face crop, or None on failure.
        """
        x, y, w, h = map(float, bbox)

        # build the 15-element row alignCrop expects
        face_row = [x, y, w, h] + [float(v) for v in landmarks] + [float(score)]
        face_arr = np.array([face_row], dtype=np.float32)

        try:
            aligned = self.recognizer_model.recognizer.alignCrop(frame, face_arr)
        except Exception as e:
            print(f"[FaceAligner] alignCrop error: {e}")
            return None

        if aligned is None or aligned.size == 0:
            return None
        return aligned
