import sys
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import faiss
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import Detect
import Align
import Recognition
import Normalization


# ============================================================
# PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

# تغییر بده اگر مسیر دیتاستت جای دیگری است
DATASET_DIR = PROJECT_DIR / "databases"

EMPLOYEES_DATA = DATASET_DIR / "employees_data"
EMPLOYEES_TEST = DATASET_DIR / "employees_test"

RESULT_DIR = PROJECT_DIR / "evaluation_results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIG
# ============================================================

RECOGNITION_MODEL = "facenet"
DETECTION_MODEL = "yunet"
ALIGN_MODEL = "arcface"

# Threshold اصلی
DEFAULT_THRESHOLD = 0.60

# برای تست threshold
THRESHOLDS = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# UTILS
# ============================================================

def get_images(folder: Path):
    """
    تمام تصاویر یک پوشه را به صورت recursive پیدا می‌کند.
    """
    return sorted(
        [
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


def l2_normalize(embedding):
    embedding = np.asarray(
        embedding,
        dtype=np.float32
    )

    norm = np.linalg.norm(embedding)

    if norm < 1e-12:
        return None

    return embedding / norm


# ============================================================
# FACE EMBEDDING PIPELINE
# ============================================================

class FaceEmbeddingPipeline:

    def __init__(
        self,
        detection_model=DETECTION_MODEL,
        align_model=ALIGN_MODEL,
        recognition_model=RECOGNITION_MODEL,
    ):

        print("\n" + "=" * 70)
        print("INITIALIZING FACE PIPELINE")
        print("=" * 70)

        print("Detection   :", detection_model)
        print("Alignment   :", align_model)
        print("Recognition :", recognition_model)

        self.detector = Detect.FaceDetector3(
            detection_model
        )

        self.recognizer = Recognition.Facereconizer(
            model_type=recognition_model
        )

        self.align_recognizer = Recognition.Facereconizer(
            model_type=align_model
        )

        self.aligner = Align.FaceAligner(
            recognizer_model=self.align_recognizer
        )

        self.normalizer = Normalization.L2Normalizer()

        print("Pipeline initialized successfully.")

    def extract_faces(self, image):

        detected_faces, _ = self.detector.detect(
            frame=image
        )

        if not detected_faces:
            return []

        results = []

        for face_data in detected_faces:

            bbox = face_data["bbox"]
            landmarks = face_data["landmarks"]
            score = face_data["score"]

            aligned = self.aligner.align(
                frame=image,
                bbox=bbox,
                landmarks=landmarks,
                score=score,
            )

            if aligned is None:
                continue

            embedding = self.recognizer.embedder(
                aligned
            )

            if embedding is None:
                continue

            embedding = self.normalizer.normalize(
                embedding
            )

            embedding = l2_normalize(
                embedding
            )

            if embedding is None:
                continue

            results.append(
                {
                    "embedding": embedding,
                    "bbox": bbox,
                    "det_score": score,
                }
            )

        return results


# ============================================================
# BUILD ENROLLMENT DATABASE
# ============================================================

def build_enrollment_database(
    pipeline: FaceEmbeddingPipeline
):

    print("\n" + "=" * 70)
    print("BUILDING ENROLLMENT DATABASE")
    print("=" * 70)

    if not EMPLOYEES_DATA.exists():
        raise FileNotFoundError(
            f"Enrollment folder not found:\n{EMPLOYEES_DATA}"
        )

    embeddings = []
    labels = []

    stats = defaultdict(
        lambda: {
            "images": 0,
            "successful": 0,
            "failed": 0,
        }
    )

    person_dirs = sorted(
        [
            p
            for p in EMPLOYEES_DATA.iterdir()
            if p.is_dir()
        ]
    )

    print(
        f"Persons found: {len(person_dirs)}"
    )

    for person_dir in person_dirs:

        person_name = person_dir.name

        images = get_images(person_dir)

        print(
            f"\n[{person_name}] "
            f"{len(images)} images"
        )

        for image_path in images:

            stats[person_name]["images"] += 1

            image = cv2.imread(
                str(image_path)
            )

            if image is None:

                stats[person_name]["failed"] += 1

                print(
                    f"  ❌ Cannot read: {image_path.name}"
                )

                continue

            faces = pipeline.extract_faces(
                image
            )

            if len(faces) == 0:

                stats[person_name]["failed"] += 1

                print(
                    f"  ❌ No valid face: "
                    f"{image_path.name}"
                )

                continue

            # اگر چند چهره وجود داشت،
            # بزرگ‌ترین چهره را انتخاب می‌کنیم.
            face = max(
                faces,
                key=lambda x:
                x["bbox"][2] * x["bbox"][3]
            )

            embeddings.append(
                face["embedding"]
            )

            labels.append(
                person_name
            )

            stats[person_name]["successful"] += 1

    if not embeddings:
        raise RuntimeError(
            "No valid embeddings were generated."
        )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    # Inner Product + L2 normalized
    # = Cosine Similarity
    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        embeddings
    )

    print("\n" + "-" * 70)
    print("ENROLLMENT DATABASE READY")
    print("-" * 70)

    print(
        f"Persons    : {len(person_dirs)}"
    )

    print(
        f"Embeddings : {len(embeddings)}"
    )

    print(
        f"Dimension  : {dimension}"
    )

    for person, stat in stats.items():

        print(
            f"{person:20s} "
            f"{stat['successful']:3d}/"
            f"{stat['images']:3d}"
        )

    return index, labels, stats


# ============================================================
# SEARCH
# ============================================================

def search_embedding(
    index,
    labels,
    embedding,
    threshold=DEFAULT_THRESHOLD,
):

    query = np.asarray(
        embedding,
        dtype=np.float32
    ).reshape(1, -1)

    distances, indices = index.search(
        query,
        1
    )

    score = float(
        distances[0][0]
    )

    index_id = int(
        indices[0][0]
    )

    if score >= threshold:

        prediction = labels[index_id]

    else:

        prediction = "Unknown"

    return prediction, score


# ============================================================
# TEST DATASET
# ============================================================

def evaluate_dataset(
    pipeline,
    index,
    labels,
    threshold=DEFAULT_THRESHOLD,
):

    print("\n" + "=" * 70)
    print(
        f"EVALUATING TEST DATASET | "
        f"THRESHOLD = {threshold:.2f}"
    )
    print("=" * 70)

    if not EMPLOYEES_TEST.exists():
        raise FileNotFoundError(
            f"Test folder not found:\n{EMPLOYEES_TEST}"
        )

    rows = []

    total_images = 0
    successful = 0
    detection_failed = 0
    embedding_failed = 0

    persons = sorted(
        [
            p
            for p in EMPLOYEES_TEST.iterdir()
            if p.is_dir()
        ]
    )

    for person_dir in persons:

        ground_truth = person_dir.name

        images = get_images(
            person_dir
        )

        print(
            f"\n[{ground_truth}] "
            f"{len(images)} images"
        )

        for image_path in images:

            total_images += 1

            image = cv2.imread(
                str(image_path)
            )

            if image is None:

                detection_failed += 1

                rows.append(
                    {
                        "image": str(image_path),
                        "ground_truth": ground_truth,
                        "prediction": "READ_ERROR",
                        "similarity": np.nan,
                        "correct": False,
                        "status": "read_error",
                    }
                )

                continue

            faces = pipeline.extract_faces(
                image
            )

            if len(faces) == 0:

                detection_failed += 1

                rows.append(
                    {
                        "image": str(image_path),
                        "ground_truth": ground_truth,
                        "prediction": "NO_FACE",
                        "similarity": np.nan,
                        "correct": False,
                        "status": "no_face",
                    }
                )

                print(
                    f"  ❌ {image_path.name}"
                    f" -> NO FACE"
                )

                continue

            # بزرگ‌ترین چهره
            face = max(
                faces,
                key=lambda x:
                x["bbox"][2] * x["bbox"][3]
            )

            embedding = face["embedding"]

            if embedding is None:

                embedding_failed += 1

                rows.append(
                    {
                        "image": str(image_path),
                        "ground_truth": ground_truth,
                        "prediction": "EMBEDDING_ERROR",
                        "similarity": np.nan,
                        "correct": False,
                        "status": "embedding_error",
                    }
                )

                continue

            prediction, score = search_embedding(
                index,
                labels,
                embedding,
                threshold,
            )

            correct = (
                prediction == ground_truth
            )

            if correct:
                symbol = "✓"
            else:
                symbol = "✗"

            print(
                f"  {symbol} "
                f"{image_path.name:25s} "
                f"GT={ground_truth:18s} "
                f"PRED={prediction:18s} "
                f"SIM={score:.4f}"
            )

            rows.append(
                {
                    "image": str(image_path),
                    "ground_truth": ground_truth,
                    "prediction": prediction,
                    "similarity": score,
                    "correct": correct,
                    "status": "ok",
                }
            )

            successful += 1

    df = pd.DataFrame(rows)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    valid = df[
        df["status"] == "ok"
    ]

    if len(valid) > 0:

        accuracy = (
            valid["correct"].mean()
            * 100
        )

        avg_similarity = (
            valid["similarity"].mean()
        )

        min_similarity = (
            valid["similarity"].min()
        )

        max_similarity = (
            valid["similarity"].max()
        )

    else:

        accuracy = 0
        avg_similarity = 0
        min_similarity = 0
        max_similarity = 0

    # --------------------------------------------------------
    # UNKNOWN / FALSE RECOGNITION
    # --------------------------------------------------------

    unknown_count = (
        (valid["prediction"] == "Unknown")
        .sum()
    )

    false_recognition = (
        (
            (valid["prediction"] != "Unknown")
            &
            (~valid["correct"])
        )
        .sum()
    )

    # --------------------------------------------------------
    # PER PERSON
    # --------------------------------------------------------

    person_metrics = []

    for person in sorted(
        df["ground_truth"].dropna().unique()
    ):

        person_df = df[
            (df["ground_truth"] == person)
            &
            (df["status"] == "ok")
        ]

        if len(person_df) == 0:
            continue

        person_accuracy = (
            person_df["correct"].mean()
            * 100
        )

        person_avg_similarity = (
            person_df["similarity"].mean()
        )

        person_metrics.append(
            {
                "person": person,
                "samples": len(person_df),
                "accuracy": person_accuracy,
                "avg_similarity":
                    person_avg_similarity,
            }
        )

    person_df = pd.DataFrame(
        person_metrics
    )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    csv_path = (
        RESULT_DIR
        / f"results_threshold_{threshold:.2f}.csv"
    )

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    person_csv = (
        RESULT_DIR
        / f"per_person_{threshold:.2f}.csv"
    )

    person_df.to_csv(
        person_csv,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    create_confusion_matrix(
        valid,
        threshold
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("FINAL EVALUATION")
    print("=" * 70)

    print(
        f"Threshold              : {threshold:.2f}"
    )

    print(
        f"Total test images      : {total_images}"
    )

    print(
        f"Successful recognition : {successful}"
    )

    print(
        f"Detection failures     : {detection_failed}"
    )

    print(
        f"Embedding failures     : {embedding_failed}"
    )

    print(
        f"Unknown                : {unknown_count}"
    )

    print(
        f"False recognition      : {false_recognition}"
    )

    print(
        f"Accuracy               : {accuracy:.2f}%"
    )

    print(
        f"Average similarity     : {avg_similarity:.4f}"
    )

    print(
        f"Min similarity         : {min_similarity:.4f}"
    )

    print(
        f"Max similarity         : {max_similarity:.4f}"
    )

    print(
        "-" * 70
    )

    print(
        "PER PERSON ACCURACY"
    )

    for _, row in person_df.iterrows():

        print(
            f"{row['person']:20s} "
            f"{row['accuracy']:7.2f}% "
            f"(n={int(row['samples'])}, "
            f"sim={row['avg_similarity']:.4f})"
        )

    print(
        "-" * 70
    )

    print(
        f"Results saved to:\n"
        f"{RESULT_DIR}"
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "avg_similarity": avg_similarity,
        "unknown": int(unknown_count),
        "false_recognition":
            int(false_recognition),
        "detection_failures":
            int(detection_failed),
        "embedding_failures":
            int(embedding_failed),
        "total": total_images,
    }


# ============================================================
# CONFUSION MATRIX
# ============================================================

def create_confusion_matrix(
    df,
    threshold
):

    if len(df) == 0:
        return

    actual = sorted(
        df["ground_truth"].unique()
    )

    predictions = sorted(
        set(df["prediction"].unique())
    )

    labels = sorted(
        set(actual) | set(predictions)
    )

    matrix = np.zeros(
        (len(labels), len(labels)),
        dtype=int
    )

    label_to_idx = {
        label: i
        for i, label in enumerate(labels)
    }

    for _, row in df.iterrows():

        gt = row["ground_truth"]
        pred = row["prediction"]

        if (
            gt in label_to_idx
            and pred in label_to_idx
        ):

            matrix[
                label_to_idx[gt],
                label_to_idx[pred]
            ] += 1

    fig_size = max(
        8,
        len(labels) * 0.7
    )

    plt.figure(
        figsize=(fig_size, fig_size)
    )

    plt.imshow(
        matrix,
        interpolation="nearest"
    )

    plt.title(
        f"Confusion Matrix "
        f"(Threshold={threshold:.2f})"
    )

    plt.colorbar()

    plt.xticks(
        range(len(labels)),
        labels,
        rotation=90
    )

    plt.yticks(
        range(len(labels)),
        labels
    )

    for i in range(
        len(labels)
    ):

        for j in range(
            len(labels)
        ):

            if matrix[i, j] != 0:

                plt.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center"
                )

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Ground Truth"
    )

    plt.tight_layout()

    path = (
        RESULT_DIR
        / f"confusion_matrix_{threshold:.2f}.png"
    )

    plt.savefig(
        path,
        dpi=200
    )

    plt.close()


# ============================================================
# THRESHOLD EVALUATION
# ============================================================

def evaluate_thresholds(
    pipeline,
    index,
    labels,
):

    print("\n" + "=" * 70)
    print("THRESHOLD SEARCH")
    print("=" * 70)

    results = []

    for threshold in THRESHOLDS:

        result = evaluate_dataset(
            pipeline,
            index,
            labels,
            threshold
        )

        results.append(
            result
        )

    df = pd.DataFrame(
        results
    )

    path = (
        RESULT_DIR
        / "threshold_comparison.csv"
    )

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # BEST THRESHOLD
    # --------------------------------------------------------

    best = df.loc[
        df["accuracy"].idxmax()
    ]

    print("\n")
    print("=" * 70)
    print("BEST THRESHOLD")
    print("=" * 70)

    print(
        f"Threshold : "
        f"{best['threshold']:.2f}"
    )

    print(
        f"Accuracy  : "
        f"{best['accuracy']:.2f}%"
    )

    print(
        f"Unknown   : "
        f"{int(best['unknown'])}"
    )

    print(
        f"False ID  : "
        f"{int(best['false_recognition'])}"
    )

    print(
        f"\nSaved: {path}"
    )

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("#" * 70)
    print("# FACE RECOGNITION EVALUATION")
    print("#" * 70)

    print(
        f"\nEnrollment dataset:\n"
        f"{EMPLOYEES_DATA}"
    )

    print(
        f"\nTest dataset:\n"
        f"{EMPLOYEES_TEST}"
    )

    # --------------------------------------------------------
    # PIPELINE
    # --------------------------------------------------------

    pipeline = FaceEmbeddingPipeline()

    # --------------------------------------------------------
    # BUILD TEMP DATABASE
    # --------------------------------------------------------

    index, labels, enrollment_stats = (
        build_enrollment_database(
            pipeline
        )
    )

    # --------------------------------------------------------
    # MAIN TEST
    # --------------------------------------------------------

    evaluate_dataset(
        pipeline,
        index,
        labels,
        threshold=DEFAULT_THRESHOLD
    )

    # --------------------------------------------------------
    # TEST ALL THRESHOLDS
    # --------------------------------------------------------

    evaluate_thresholds(
        pipeline,
        index,
        labels
    )

    print("\n")
    print("#" * 70)
    print("# EVALUATION FINISHED")
    print("#" * 70)

    print(
        f"\nAll results are here:\n"
        f"{RESULT_DIR}"
    )


if __name__ == "__main__":
    main()