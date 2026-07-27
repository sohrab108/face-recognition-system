# quality.py  –  offline evaluation harness
"""
Evaluates the face recognition pipeline on a labeled dataset.

Folder structure expected:
    dataset_path/
        person_a/
            img1.jpg
            img2.jpg
        person_b/
            ...

Usage:
    python quality.py --dataset <path>  [--detection yunet|scrfd]
                                        [--recognition facenet|arcface|arcface_onnx]
                                        [--threshold 0.6]
"""

import os
import argparse
import itertools
import numpy as np
import cv2
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report
)

import Detect
import Align
import Recognition
import Normalization
from Similarity import Similarity


# ──────────────────────────────────────────────────────────────────────────────
def load_pipeline(detection: str = "yunet",
                  recognition: str = "facenet"):
    """Instantiate all pipeline components and return them."""
    detector   = Detect.FaceDetector3(model_type=detection)
    arc_model  = Recognition.Facereconizer(model_type="arcface")   # for alignCrop
    aligner    = Align.FaceAligner(recognizer_model=arc_model)
    recognizer = Recognition.Facereconizer(model_type=recognition)
    normalizer = Normalization.L2Normalizer()
    searcher   = Similarity()
    return detector, aligner, recognizer, normalizer, searcher


def predict_image(img_path: str,
                  detector, aligner, recognizer,
                  normalizer, searcher,
                  threshold: float = 0.6) -> str:
    """
    Run the full pipeline on a single image.
    Returns the predicted name, or "Unknown".
    """
    frame = cv2.imread(img_path)
    if frame is None:
        return "read_error"

    faces, _ = detector.detect(frame)
    if not faces:
        return "no_face"

    face     = faces[0]   # use the highest-confidence face
    aligned  = aligner.align(frame, face["bbox"], face["landmarks"], face["score"])
    if aligned is None:
        return "align_error"

    emb = recognizer.embedder(aligned)
    if emb is None:
        return "embed_error"

    norm_emb = normalizer.normalize(emb)
    name, _  = searcher.search(norm_emb, threshold=threshold)
    return name


def evaluate(dataset_path: str,
             detection: str    = "yunet",
             recognition: str  = "facenet",
             threshold: float  = 0.6,
             verbose: bool      = True) -> dict:
    """
    Walk dataset_path/<person>/<images> and compute recognition metrics.

    Returns a dict with accuracy, precision, recall, f1, and per-class report.
    """
    detector, aligner, recognizer, normalizer, searcher = load_pipeline(
        detection, recognition
    )

    y_true, y_pred = [], []
    errors = {"read_error": 0, "no_face": 0, "align_error": 0, "embed_error": 0}

    for person in sorted(os.listdir(dataset_path)):
        person_dir = os.path.join(dataset_path, person)
        if not os.path.isdir(person_dir):
            continue

        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            pred = predict_image(
                img_path, detector, aligner, recognizer,
                normalizer, searcher, threshold
            )

            if pred in errors:
                errors[pred] += 1
                if verbose:
                    print(f"  [{pred.upper()}] {img_path}")
                continue

            y_true.append(person)
            y_pred.append(pred)

    if not y_true:
        print("[quality] No valid predictions — check dataset path and DB.")
        return {}

    labels = sorted(set(y_true) | set(y_pred) - {"Unknown"})

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, labels=labels,
                           average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, labels=labels,
                        average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, labels=labels,
                    average="macro", zero_division=0)

    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)

    results = {
        "detection":   detection,
        "recognition": recognition,
        "threshold":   threshold,
        "accuracy":    round(acc,  4),
        "precision":   round(prec, 4),
        "recall":      round(rec,  4),
        "f1":          round(f1,   4),
        "n_samples":   len(y_true),
        "errors":      errors,
    }

    if verbose:
        print("\n" + "=" * 60)
        print(f"Detection:   {detection}")
        print(f"Recognition: {recognition}")
        print(f"Threshold:   {threshold}")
        print(f"Samples:     {len(y_true)}")
        print(f"Accuracy:    {acc:.4f}")
        print(f"Precision:   {prec:.4f}  (macro)")
        print(f"Recall:      {rec:.4f}  (macro)")
        print(f"F1:          {f1:.4f}  (macro)")
        print(f"Errors:      {errors}")
        print("\nPer-class report:")
        print(report)

    return results


def grid_search(dataset_path: str,
                detection_models: list  = None,
                recognition_models: list = None,
                thresholds: list         = None) -> list:
    """
    Run evaluate() over all combinations and return ranked results.
    """
    detection_models   = detection_models   or ["yunet"]
    recognition_models = recognition_models or ["facenet", "arcface"]
    thresholds         = thresholds         or [0.5, 0.6, 0.7]

    combos  = list(itertools.product(detection_models, recognition_models, thresholds))
    results = []

    for det, rec, thr in combos:
        print(f"\n>>> {det} + {rec} @ threshold={thr}")
        try:
            r = evaluate(dataset_path, det, rec, thr, verbose=False)
            results.append(r)
        except Exception as e:
            print(f"  ERROR: {e}")

    results.sort(key=lambda x: x.get("f1", 0), reverse=True)
    print("\n\n=== Grid search results (ranked by F1) ===")
    for r in results:
        print(f"  {r['detection']:8s} | {r['recognition']:12s} | "
              f"thr={r['threshold']} | "
              f"acc={r['accuracy']:.4f} | "
              f"f1={r['f1']:.4f}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face recognition pipeline evaluation")
    parser.add_argument("--dataset",     default=r"C:\sohrab\AI\AI_requirements\data\employee")
    parser.add_argument("--detection",   default="yunet",   choices=["yunet", "scrfd"])
    parser.add_argument("--recognition", default="facenet", choices=["facenet", "arcface", "arcface_onnx"])
    parser.add_argument("--threshold",   default=0.6,       type=float)
    parser.add_argument("--grid",        action="store_true",
                        help="Run grid search over all model + threshold combinations")
    args = parser.parse_args()

    if args.grid:
        grid_search(args.dataset)
    else:
        evaluate(args.dataset, args.detection, args.recognition, args.threshold)
