"""
📊 NORMALISATION EN LIGNE — Running Mean/Variance Normalization
Normalisation incrémentale sans stocker tout l'historique.
"""
import numpy as np


class RunningNormalization:
    """
    Normalisation en ligne (Welford) avec clipping.
    Thread-safe pour un seul thread (pas de verrou).
    """

    def __init__(self, shape, clip: float = 5.0):
        self.mean  = np.zeros(shape, dtype=np.float32)
        self.var   = np.ones(shape,  dtype=np.float32)
        self.count = 0
        self.clip  = clip

    def update_and_normalize(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        self.count += 1
        alpha    = 1.0 / self.count
        old_mean = self.mean.copy()
        self.mean = (1.0 - alpha) * self.mean + alpha * x
        self.var  = (1.0 - alpha) * self.var  + alpha * (x - old_mean) * (x - self.mean)
        normed = (x - self.mean) / (np.sqrt(self.var) + 1e-8)
        return np.clip(normed, -self.clip, self.clip)

    def normalize_only(self, x: np.ndarray) -> np.ndarray:
        """Normalise sans mettre à jour les stats (pour l'inférence)."""
        x = np.asarray(x, dtype=np.float32)
        normed = (x - self.mean) / (np.sqrt(self.var) + 1e-8)
        return np.clip(normed, -self.clip, self.clip)
