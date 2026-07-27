import numpy as np

class L2Normalizer:
    """
    Simple L2 Normalization for embeddings

    Methods:
        - normalize: normalize a single embedding (vector)
        - normalize_batch: normalize a batch of embeddings (matrix)
    """

    def __init__(self, eps: float = 1e-10):
        """
        eps: small value to avoid division by zero
        """
        self.eps = eps

    def normalize(self,embedding: np.ndarray) -> np.ndarray:
        """
        Normalize a single embedding (1D array)

        embedding: shape (512,) or (1, 512)
        return: shape (512,)
        """
        emb=embedding.reshape(-1)  # ensure 1D
        norm = np.linalg.norm(emb)
        if norm < self.eps:
            raise ValueError("Zero-norm embedding")
        return emb / norm

    def normalize_batch(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Normalize a batch of embeddings (2D array)

        embeddings: shape (N, 512)
        return: shape (N, 512)
        """
        emb = embeddings.astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.clip(norms, self.eps, None)
        return emb / norms
