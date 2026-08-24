# database.py  –  build / rebuild the FAISS face database
import os
import cv2
import numpy as np

from Detect import FaceDetector3
from Recognition import Facereconizer
from Align import FaceAligner
from Similarity import Similarity


def build_face_database(
    root_path: str,
    detector_type: str  = "yunet",
    recognition_type: str = "arcface",
    verbose: bool = True,
):
    """
    Walk root_path/<person_name>/<image files> and build the FAISS index.

    Uses:
        - FaceDetector       for detection
        - Facereconizer(arcface) for alignment (alignCrop needs cv2 backend)
        - Facereconizer(recognition_type) for embedding
    """
    detector   = FaceDetector3(model_type=detector_type)
    arc_model  = Facereconizer(model_type="arcface")   # needed for alignCrop
    recognizer = Facereconizer(model_type=recognition_type)
    aligner    = FaceAligner(recognizer_model=arc_model)
    searcher   = Similarity()

    ok = skip = 0

    for person_name in sorted(os.listdir(root_path)):
        person_dir = os.path.join(root_path, person_name)
        if not os.path.isdir(person_dir):
            continue

        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            frame    = cv2.imread(img_path)
            if frame is None:
                skip += 1
                continue

            results, _ = detector.detect(frame)
            if not results:
                if verbose:
                    print(f"  [SKIP] no face: {img_path}")
                skip += 1
                continue

            face    = results[0]
            aligned = aligner.align(frame, face["bbox"], face["landmarks"], face["score"])
            if aligned is None:
                skip += 1
                continue

            emb  = recognizer.embedder(aligned)
            if emb is None:
                skip += 1
                continue

            # Similarity.add_embeddings normalizes internally — pass raw embedding
            searcher.add_embeddings(emb.reshape(1, -1), [person_name])
            ok += 1

        if verbose:
            print(f"[DB] {person_name}  ok={ok}  skip={skip}")

    print(f"\n[DB] Done – {ok} embeddings saved, {skip} images skipped.")



if __name__ == "__main__":
    build_face_database(
        r"D:\sohrab\AI\AI_Code\rec_face\face_reconition\databases\employees_data",
        detector_type="yunet",
        recognition_type="facenet"
    )
