import cv2
import numpy as np

from Detect import FaceDetector as FaceDetector3
from Align import FaceAligner
from Recognition import Facereconizer
from Similarity import Similarity
from tracker import DeepSort


class FacePipeline:

    def __init__(self,
                 detector_type="yunet",
                 recognizer_type="facenet",
                 tracker_max_age=30,
                 tracker_iou_thresh=0.3):

        # detector
        self.detector = FaceDetector3(detector_type)

        # aligner — needs arcface cv2 backend for alignCrop
        arc_model = Facereconizer(model_type="arcface")
        self.aligner = FaceAligner(recognizer_model=arc_model)

        # recognizer
        self.recognizer = Facereconizer(recognizer_type)

        # similarity search
        self.searcher = Similarity()

        # normalizer
        import Normalization
        self.normalizer = Normalization.L2Normalizer()

        # tracker
        self.tracker = DeepSort(
            max_age=tracker_max_age,
            iou_threshold=tracker_iou_thresh
        )

    def process(self, frame):

        # Step 1: detect faces
        faces, _ = self.detector.detect(frame)
        if not faces:
            return []

        detections = []
        embeddings = []
        face_results = []

        # Step 2: iterate detected faces
        for f in faces:

            bbox = f["bbox"]
            landmarks = f["landmarks"]
            score = f["score"]

            # Step 3: align face
            aligned = self.aligner.align(frame, bbox, landmarks, score)
            if aligned is None:
                continue

            # Step 4: embed + normalize
            emb = self.recognizer.embedder(aligned)
            if emb is None:
                continue
            emb = self.normalizer.normalize(emb)

            detections.append(bbox)
            embeddings.append(emb)
            face_results.append({"bbox": bbox, "landmarks": landmarks, "score": score})

        if not detections:
            return []

        # Step 5: update tracker with all detections at once
        tracks = self.tracker.update(detections, embeddings)

        results = []
        for t in tracks:
            if t.time_since_update > 0:
                continue
            name, conf = self.searcher.search(t.embedding)
            results.append({
                "name": name,
                "confidence": conf,
                "bbox": t.bbox,
                "track_id": t.track_id,
            })

        return results
