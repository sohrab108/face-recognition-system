# tracker.py  –  lightweight DeepSORT-style tracker
import numpy as np
from scipy.optimize import linear_sum_assignment


class Track:
    def __init__(self, track_id: int, bbox: tuple, embedding: np.ndarray):
        self.track_id         = track_id
        self.bbox             = bbox        # (x, y, w, h)
        self.embedding        = embedding
        self.age              = 1
        self.time_since_update = 0
        self.hits             = 1


class DeepSort:
    """
    Combines IoU and embedding cosine similarity for assignment.

    bbox convention throughout: (x, y, w, h)
    """

    def __init__(self, max_age: int = 30, iou_threshold: float = 0.3):
        self.tracks       = []
        self.next_id      = 0
        self.max_age      = max_age
        self.iou_threshold = iou_threshold

    # ------------------------------------------------------------------
    def update(self, detections: list, embeddings: list) -> list:
        """
        detections : list of (x, y, w, h)  ints/floats
        embeddings : list of np.ndarray (same length as detections)
        Returns active Track objects.
        """
        if len(detections) == 0:
            for t in self.tracks:
                t.time_since_update += 1
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
            return self.tracks

        if len(self.tracks) == 0:
            for bbox, emb in zip(detections, embeddings):
                self.tracks.append(Track(self.next_id, bbox, emb))
                self.next_id += 1
            return self.tracks

        # ---- cost matrix (IoU + cosine) --------------------------------
        cost = np.zeros((len(self.tracks), len(detections)), dtype=np.float32)
        for r, t in enumerate(self.tracks):
            for c, (det, emb) in enumerate(zip(detections, embeddings)):
                iou  = self._iou(t.bbox, det)
                cos  = self._cosine(t.embedding, emb)
                cost[r, c] = 1.0 - (0.5 * iou + 0.5 * cos)

        row_ind, col_ind = linear_sum_assignment(cost)

        assigned_tracks = set()
        assigned_dets   = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 0.7:
                t = self.tracks[r]
                t.bbox              = detections[c]
                t.embedding         = embeddings[c]
                t.age              += 1
                t.hits             += 1
                t.time_since_update = 0
                assigned_tracks.add(r)
                assigned_dets.add(c)

        # ---- age unmatched tracks --------------------------------------
        for i, t in enumerate(self.tracks):
            if i not in assigned_tracks:
                t.time_since_update += 1

        # ---- prune stale tracks ----------------------------------------
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # ---- create new tracks -----------------------------------------
        for c, (bbox, emb) in enumerate(zip(detections, embeddings)):
            if c not in assigned_dets:
                self.tracks.append(Track(self.next_id, bbox, emb))
                self.next_id += 1

        return self.tracks

    # ------------------------------------------------------------------
    @staticmethod
    def _iou(b1: tuple, b2: tuple) -> float:
        """Both boxes in (x, y, w, h) format."""
        ax1, ay1 = b1[0], b1[1]
        ax2, ay2 = b1[0] + b1[2], b1[1] + b1[3]
        bx1, by1 = b2[0], b2[1]
        bx2, by2 = b2[0] + b2[2], b2[1] + b2[3]

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter    = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union    = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / (union + 1e-6)

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
        return float(np.dot(a, b) / denom)
