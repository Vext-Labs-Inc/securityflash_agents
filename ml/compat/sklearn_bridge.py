"""
VEXT Brain — Scikit-learn Compatibility Bridge

Provides unified API for ML operations that works with sklearn
when available, falling back to numpy implementations otherwise.

Usage:
    from ml.compat.sklearn_bridge import get_pca, get_standard_scaler

    pca = get_pca(n_components=50)
    pca.fit(states)
    reduced = pca.transform(states)
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_SKLEARN_AVAILABLE = False
try:
    import sklearn
    _SKLEARN_AVAILABLE = True
except ImportError:
    pass

_IMBLEARN_AVAILABLE = False
try:
    import imblearn
    _IMBLEARN_AVAILABLE = True
except ImportError:
    pass


def has_sklearn() -> bool:
    return _SKLEARN_AVAILABLE


def has_imblearn() -> bool:
    return _IMBLEARN_AVAILABLE


# ── PCA ──────────────────────────────────────────────────────────────────────

class _NumpyPCA:
    """Numpy-based PCA fallback (SVD implementation)."""

    def __init__(self, n_components: int = 50):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X: np.ndarray) -> "_NumpyPCA":
        self.mean_ = X.mean(axis=0)
        centered = X - self.mean_
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        total_var = np.sum(S ** 2) / (X.shape[0] - 1)
        self.components_ = Vt[:self.n_components]
        self.explained_variance_ratio_ = (S[:self.n_components] ** 2) / (X.shape[0] - 1) / total_var
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)


def get_pca(n_components: int = 50):
    """Get PCA implementation (sklearn preferred, numpy fallback)."""
    if _SKLEARN_AVAILABLE:
        from sklearn.decomposition import PCA
        return PCA(n_components=n_components)
    return _NumpyPCA(n_components=n_components)


# ── StandardScaler ───────────────────────────────────────────────────────────

class _NumpyScaler:
    """Numpy-based StandardScaler fallback."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X: np.ndarray) -> "_NumpyScaler":
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-10] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return X * self.scale_ + self.mean_


def get_standard_scaler():
    """Get StandardScaler (sklearn preferred, numpy fallback)."""
    if _SKLEARN_AVAILABLE:
        from sklearn.preprocessing import StandardScaler
        return StandardScaler()
    return _NumpyScaler()


# ── KMeans ───────────────────────────────────────────────────────────────────

class _NumpyKMeans:
    """Numpy-based KMeans fallback (Lloyd's algorithm)."""

    def __init__(self, n_clusters: int = 8, max_iter: int = 100, seed: int = 42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.cluster_centers_ = None
        self.labels_ = None
        self._rng = np.random.RandomState(seed)

    def fit(self, X: np.ndarray) -> "_NumpyKMeans":
        n = len(X)
        # Initialize centroids (k-means++)
        idx = [self._rng.randint(0, n)]
        for _ in range(1, self.n_clusters):
            dists = np.min([np.linalg.norm(X - X[i], axis=1) ** 2 for i in idx], axis=0)
            probs = dists / dists.sum()
            idx.append(self._rng.choice(n, p=probs))

        centroids = X[idx].copy()

        for _ in range(self.max_iter):
            dists = np.array([np.linalg.norm(X - c, axis=1) for c in centroids])
            labels = dists.argmin(axis=0)
            new_centroids = np.array([
                X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
                for k in range(self.n_clusters)
            ])
            if np.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids

        self.cluster_centers_ = centroids
        self.labels_ = labels
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists = np.array([np.linalg.norm(X - c, axis=1) for c in self.cluster_centers_])
        return dists.argmin(axis=0)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels_


def get_kmeans(n_clusters: int = 8):
    """Get KMeans (sklearn preferred, numpy fallback)."""
    if _SKLEARN_AVAILABLE:
        from sklearn.cluster import KMeans
        return KMeans(n_clusters=n_clusters, n_init=10)
    return _NumpyKMeans(n_clusters=n_clusters)


# ── SMOTE ────────────────────────────────────────────────────────────────────

def get_smote(k_neighbors: int = 5):
    """Get SMOTE (imblearn preferred, None fallback — use ClassBalancer instead)."""
    if _IMBLEARN_AVAILABLE:
        from imblearn.over_sampling import SMOTE
        return SMOTE(k_neighbors=k_neighbors)
    logger.debug("imblearn not available — use ClassBalancer.rebalance_smote() instead")
    return None
