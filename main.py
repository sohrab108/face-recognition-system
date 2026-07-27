# main.py  –  real-time multi-camera face recognition
"""
Entry point for the face recognition system.

Configuration:
    Edit the CONFIG block below to set models, thresholds, and feature flags.
    Camera sources are configured in cap.py (SOURCES list).

Pipeline per frame:
    1. Blur / quality check (Laplacian variance)
    2. Face detection  (YuNet or SCRFD)
    3. Face alignment  (cv2.FaceRecognizerSF.alignCrop)
    4. Embedding       (FaceNet / ArcFace / ArcFace-ONNX)
    5. L2 normalisation
    6. FAISS cosine search
    7. Optional: DeepSORT tracking (run detection every N frames)
    8. Optional: mask detection
    9. Optional: anti-spoof check
    10. Optional: age/gender via InsightFace
    11. Draw results on frame
"""

import cv2
import torch
import numpy as np

from cap import queues
import Detect
import Align
import Recognition
import Normalization
from Similarity import Similarity
from tracker import DeepSort
import pic_cheker
import maskD
import unti_spoofing
from age_gender import AgeGenderDetector
import database

# ── CONFIG ────────────────────────────────────────────────────────────────────
CONFIG = {
    # Detection model: "yunet" (fast, CPU/GPU) | "scrfd" (more accurate, needs ONNX)
    "detection_model":   "yunet",

    # Alignment model (must be "arcface" — uses cv2 alignCrop)
    "align_model":       "arcface",

    # Recognition model: "facenet" | "arcface" | "arcface_onnx"
    "recognition_model": "facenet",

    # Similarity threshold: higher = stricter (fewer false positives)
    # Typical range: arcface 0.40–0.55 | facenet 0.55–0.70
    "similarity_threshold": 0.60,

    # Blur rejection threshold (Laplacian variance).
    # Frames below this value are skipped.
    "blur_threshold":    80.0,

    # DeepSORT tracker — run face detection every N frames
    "use_tracker":       True,
    "detect_interval":   15,      # frames between full detections

    # Optional modules (set to False to skip and save compute)
    "use_mask_detection":  False,
    "use_anti_spoofing":   False,
    "use_age_gender":      False,

    # Dataset path — only needed if you want to rebuild the DB on startup
    "dataset_path":      r"c:\sohrab\AI\AI_requirements\data\employee",
    "rebuild_db":        False,   # set True once to rebuild the FAISS index
}
# ─────────────────────────────────────────────────────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[main] Device: {DEVICE}")


def build_pipeline():
    """Instantiate all pipeline objects according to CONFIG."""
    det_type = CONFIG["detection_model"]
    aln_type = CONFIG["align_model"]
    rec_type = CONFIG["recognition_model"]

    detector   = Detect.FaceDetector3(model_type=det_type)
    arc_model  = Recognition.Facereconizer(model_type="arcface")   # for alignCrop
    aligner    = Align.FaceAligner(recognizer_model=arc_model)
    recognizer = Recognition.Facereconizer(model_type=rec_type)
    normalizer = Normalization.L2Normalizer()
    searcher   = Similarity()

    # Optional
    mask_det   = maskD.MaskDetector()             if CONFIG["use_mask_detection"] else None
    spoofer    = unti_spoofing.AntiSpoofing()     if CONFIG["use_anti_spoofing"]  else None
    age_gender = AgeGenderDetector(use_gpu=(DEVICE == "cuda")) if CONFIG["use_age_gender"] else None

    return detector, aligner, recognizer, normalizer, searcher, mask_det, spoofer, age_gender


def draw_face(image, bbox, name, confidence, track_id=None,
              age=None, gender=None, mask_label=None, spoof_real=None, color=(0, 255, 0)):
    """Draw bounding box and info label on frame."""
    x, y, w, h = bbox
    x2, y2     = x + w, y + h

    cv2.rectangle(image, (x, y), (x2, y2), color, 2)

    # Build label string
    parts = [f"{name} ({confidence:.2f})"]
    if track_id is not None:
        parts.append(f"ID:{track_id}")
    if age is not None:
        parts.append(f"Age:{age}")
    if gender is not None:
        parts.append(gender)
    if mask_label is not None:
        parts.append(mask_label)
    if spoof_real is not None:
        parts.append("Real" if spoof_real else "SPOOF!")

    label = "  ".join(parts)
    cv2.putText(image, label, (x, max(y - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def draw_landmarks(image, landmarks, thickness=2):
    """Draw the 5 YuNet facial landmarks."""
    # landmarks: [le_x,le_y, re_x,re_y, nose_x,nose_y, lm_x,lm_y, rm_x,rm_y]
    pts = [(landmarks[i], landmarks[i+1]) for i in range(0, 10, 2)]
    colors = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255)]
    for pt, col in zip(pts, colors):
        cv2.circle(image, pt, 3, col, thickness)


def run():
    # ── Optionally rebuild FAISS database ────────────────────────────────────
    if CONFIG["rebuild_db"]:
        print("[main] Rebuilding face database…")
        database.build_face_database(CONFIG["dataset_path"])

    # ── Build pipeline ────────────────────────────────────────────────────────
    (detector, aligner, recognizer, normalizer,
     searcher, mask_det, spoofer, age_gender) = build_pipeline()

    trackers     = [DeepSort(max_age=30, iou_threshold=0.3) for _ in queues]
    frame_counts = [0] * len(queues)
    threshold    = CONFIG["similarity_threshold"]
    blur_thresh  = CONFIG["blur_threshold"]
    use_tracker  = CONFIG["use_tracker"]
    det_interval = CONFIG["detect_interval"]

    tm      = cv2.TickMeter()
    running = True

    print("[main] Starting capture loop. Press 'q' to quit.")

    while running:
        for idx, q in enumerate(queues):
            if q.empty():
                continue

            image   = q.get()
            tracker = trackers[idx]

            # ── Quality gate ─────────────────────────────────────────────────
            sharp, blur_score = pic_cheker.is_sharp(image, threshold=blur_thresh)
            if not sharp:
                cv2.putText(image, f"Blurry ({blur_score:.0f})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow(f"Cam {idx}", image)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    running = False
                break

            # ── Decide whether to run detection this frame ────────────────────
            frame_counts[idx] += 1
            run_detect = (not use_tracker) or (frame_counts[idx] % det_interval == 0)

            tm.reset()
            tm.start()

            detections = []   # list of (x,y,w,h)
            embeddings = []   # list of np.ndarray (512,)
            face_meta  = []   # list of dicts with landmarks etc.

            if run_detect:
                faces, _ = detector.detect(image)

                for face_data in (faces or []):
                    bbox      = face_data["bbox"]
                    landmarks = face_data["landmarks"]
                    score     = face_data["score"]

                    # Alignment
                    aligned = aligner.align(image, bbox, landmarks, score)
                    if aligned is None:
                        continue

                    # Anti-spoofing
                    if spoofer:
                        is_real, spoof_score = spoofer.predict(aligned)
                        if not is_real:
                            # Draw spoof warning and skip recognition
                            x, y, w, h = bbox
                            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 0, 255), 3)
                            cv2.putText(image, f"SPOOF ({spoof_score:.2f})",
                                        (x, max(y - 10, 15)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            continue

                    # Embedding + normalisation
                    emb = recognizer.embedder(aligned)
                    if emb is None:
                        continue
                    emb = normalizer.normalize(emb)

                    detections.append(bbox)
                    embeddings.append(emb)
                    face_meta.append({
                        "landmarks": landmarks,
                        "aligned":   aligned,
                        "score":     score,
                    })

            # ── Tracking ──────────────────────────────────────────────────────
            if use_tracker:
                tracks = tracker.update(detections, embeddings)

                for t in tracks:
                    if t.time_since_update > 0:
                        continue   # only draw fresh tracks

                    name, conf = searcher.search(t.embedding, threshold=threshold)
                    color      = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

                    # Optional age/gender — run on the original frame region
                    age = gender = None
                    if age_gender:
                        x, y, w, h = [int(v) for v in t.bbox]
                        roi = image[max(0,y):y+h, max(0,x):x+w]
                        if roi.size > 0:
                            age, gender = age_gender.detect_from_frame(roi)

                    draw_face(image, [int(v) for v in t.bbox],
                              name, conf, track_id=t.track_id,
                              age=age, gender=gender, color=color)

            else:
                # No tracker — draw each detection directly
                for i, (bbox, emb, meta) in enumerate(
                        zip(detections, embeddings, face_meta)):
                    name, conf = searcher.search(emb, threshold=threshold)
                    color      = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

                    # Optional mask detection
                    mask_label = None
                    if mask_det:
                        ml, mc = mask_det.predict(meta["aligned"])
                        mask_label = f"{ml}({mc:.2f})"

                    # Optional age/gender
                    age = gender = None
                    if age_gender:
                        x, y, w, h = bbox
                        roi = image[max(0,y):y+h, max(0,x):x+w]
                        if roi.size > 0:
                            age, gender = age_gender.detect_from_frame(roi)

                    draw_face(image, bbox, name, conf,
                              age=age, gender=gender,
                              mask_label=mask_label, color=color)
                    draw_landmarks(image, meta["landmarks"])

            tm.stop()

            # ── FPS overlay ───────────────────────────────────────────────────
            fps = tm.getFPS()
            cv2.putText(image, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.imshow(f"Cam {idx}", image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False

    cv2.destroyAllWindows()
    print("[main] Done.")


if __name__ == "__main__":
    run()
