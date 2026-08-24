#  micro-batch embedding.py  –  micro-batch embedding worker for GPU throughput
import time
import numpy as np
import cv2
import torch
import Normalization

L2Normalizer = Normalization.L2Normalizer()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MicroBatchEmbeddingWorker:
    """
    Accumulates face crops and flushes them as a single GPU batch once
    the batch is full OR the wait deadline has passed.

    Usage:
        worker = MicroBatchEmbeddingWorker(model=recognizer)
        # Add faces one-by-one
        worker.add(face_crop, meta=bbox)
        # When ready to flush:
        if worker.should_flush():
            embeddings, metas = worker.flush()
    """

    def __init__(
        self,
        model,
        max_batch: int = 32,
        max_wait: float = 0.03,   # seconds
    ):
        self.model      = model
        self.max_batch  = max_batch
        self.max_wait   = max_wait

        self._buffer: list = []   # list of (face_bgr, meta)
        self._start_time: float = None

    # ------------------------------------------------------------------
    def add(self, face_bgr: np.ndarray, meta=None):
        """Buffer a single aligned face crop."""
        if self._start_time is None:
            self._start_time = time.time()
        self._buffer.append((face_bgr, meta))

    def should_flush(self) -> bool:
        """True when the batch is ready to be processed."""
        if not self._buffer:
            return False
        if len(self._buffer) >= self.max_batch:
            return True
        if time.time() - self._start_time >= self.max_wait:
            return True
        return False

    def flush(self) -> tuple:
        """
        Process all buffered faces in one GPU forward pass.

        Returns:
            embeddings : np.ndarray  shape (N, 512)  — L2-normalised
            metas      : list        — one entry per face, same order
        """
        if not self._buffer:
            return np.empty((0, 512), dtype=np.float32), []

        faces, metas = zip(*self._buffer)
        self._buffer = []
        self._start_time = None

        embeddings = self.embed_batch(list(faces))
        return embeddings, list(metas)

    # ------------------------------------------------------------------
    def embed_batch(self, faces: list) -> np.ndarray:
        """
        Run recognition model on a list of BGR face crops.

        Returns np.ndarray of shape (N, 512), L2-normalised.
        """
        batch = self._preprocess(faces)          # (N, 3, H, W) float32 tensor

        with torch.no_grad():
            # FaceNet / arcface_onnx models expect different inputs:
            # - FaceNet: torch tensor on device  → returns tensor
            # - arcface_onnx: numpy              → returns numpy
            model_type = getattr(self.model, "model_type", "unknown")

            if model_type == "facenet":
                out = self.model.recognizer(batch)           # (N, 512) tensor
                embs = out.cpu().numpy().astype("float32")
            else:
                # Fall back: process one-by-one for ONNX/cv2 backends
                embs = []
                for i in range(batch.shape[0]):
                    # Convert back to HWC BGR numpy for embedder()
                    face_np = batch[i].permute(1, 2, 0).cpu().numpy()
                    face_np = (face_np * 255).astype(np.uint8)
                    face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)
                    embs.append(self.model.embedder(face_bgr))
                embs = np.stack(embs, axis=0).astype("float32")

        return L2Normalizer.normalize_batch(embs)

    # ------------------------------------------------------------------
    def _preprocess(self, faces: list) -> torch.Tensor:
        """Convert list of BGR face crops → float32 NCHW tensor on device."""
        tensors = []
        for face in faces:
            rgb  = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            t    = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            tensors.append(t)
        return torch.stack(tensors).to(DEVICE)
