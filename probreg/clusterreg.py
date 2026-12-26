"""ClusterReg non-rigid registration (Zhao et al., CVPR 2024).

Correspondence-Free Non-Rigid Point Set Registration Using Unsupervised
Clustering Analysis, sections 4.3 and 4.4. https://arxiv.org/abs/2406.18817
"""

import numpy as np
import open3d as o3
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .transformation import Transformation


def _normalize(cloud):
    if isinstance(cloud, o3.geometry.PointCloud):
        cloud = cloud.points
    points = np.asarray(cloud, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or not points.size or not np.isfinite(points).all():
        raise ValueError("Expected a nonempty, finite (N, 2) or (N, 3) point array")
    center = points.mean(axis=0)
    centered = points - center
    radius = np.sqrt(np.sum(centered**2) / len(points))
    if not np.isfinite(radius) or radius == 0:
        raise ValueError("Each cloud must have a nonzero, finite RMS radius")
    return centered / radius, (center, radius)


def _kernel(points, centers, gamma):
    return np.exp(-gamma * cdist(points, centers, metric="cityblock"))


class ClusterRegTransformation(Transformation):
    """Laplacian displacement field mapping source coordinates to target units."""

    def __init__(self, source_frame, target_frame, centers, gamma, coefficients):
        super().__init__()
        self.source_frame = source_frame
        self.target_frame = target_frame
        self.centers = centers
        self.gamma = gamma
        self.coefficients = coefficients

    def _transform(self, points):
        origin, scale = self.source_frame
        offset, radius = self.target_frame
        if points.shape[1] != origin.size:
            raise ValueError("Point dimension must match the fitted source")
        local = (points - origin) / scale
        displacement = _kernel(local, self.centers, self.gamma) @ self.coefficients
        return offset + radius * (local + displacement)


def _statistics(target, warped, prior, temperature, batch_size):
    """Accumulate membership sums, first moments and distortion in target blocks."""
    mass = np.zeros(len(warped))
    moments = np.zeros_like(warped)
    error = 0.0
    log_prior = np.log(np.maximum(prior, np.finfo(float).tiny))
    for start in range(0, len(target), batch_size):
        block = target[start : start + batch_size]
        dist = cdist(block, warped, metric="sqeuclidean")
        logits = log_prior - dist / temperature
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        mass += logits.sum(axis=0)
        moments += logits.T @ block
        error += np.einsum("ij,ij->", logits, dist)
    return mass, moments, error / target.size


def registration_clusterreg(
    source,
    target,
    maxiter=50,
    tol=1e-5,
    callbacks=(),
    *,
    gamma=2.0,
    beta=0.5,
    lmd=0.1,
    n_landmarks=None,
    batch_size=512,
    random_state=0,
) -> ClusterRegTransformation:
    """Register two point clouds without known correspondences.

    Args:
        source: Source (N, 2) or (N, 3) array or Open3D PointCloud.
        target: Target (M, 2) or (M, 3) array or Open3D PointCloud.
        maxiter: Maximum number of alternating updates.
        tol: Stop when RMS movement in normalized coordinates falls below this value.
        callbacks: Functions accepting the current transformation after each update.
        gamma: Decay rate of the L1 Laplacian kernel.
        beta: Entropy weight for fuzzy memberships.
        lmd: Tikhonov regularization strength.
        n_landmarks: Number of k-means centers, defaulting to 30% of the source size.
        batch_size: Maximum number of target points in a membership block.
        random_state: Seed for the k-means initialization.

    Returns:
        A transformation that can also be applied to unseen source points.
    """
    y, source_frame = _normalize(source)
    x, target_frame = _normalize(target)
    if x.shape[1] != y.shape[1]:
        raise ValueError("Source and target dimensions must match")
    if n_landmarks is None:
        n_landmarks = int(np.ceil(0.3 * len(y)))
    for count in (n_landmarks, maxiter, batch_size):
        if not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("n_landmarks, maxiter and batch_size must be positive integers")
    if n_landmarks > len(y):
        raise ValueError("n_landmarks cannot exceed the source size")
    if not np.isfinite([gamma, beta, lmd, tol]).all() or min(gamma, beta, lmd) <= 0 or tol < 0:
        raise ValueError("Require finite gamma, beta, lmd > 0 and tol >= 0")

    if n_landmarks == len(y):
        centers = y
    else:
        centers = KMeans(n_clusters=n_landmarks, n_init=1, random_state=random_state).fit(y).cluster_centers_
    centers = np.unique(centers, axis=0)
    basis = _kernel(y, centers, gamma)
    gram = _kernel(centers, centers, gamma)
    prior = np.full(len(y), 1.0 / len(y))
    # Both centered clouds have unit RMS radius.
    variance = 2.0 / y.shape[1]
    warped = y
    for _ in range(maxiter):
        mass, moments, new_variance = _statistics(x, warped, prior, beta * variance, batch_size)
        prior = mass / len(x)
        # Substitute the Nystrom approximation (10) in (9) and solve directly
        # for the landmark coefficients. No inverse or dense membership matrix.
        system = basis.T @ (mass[:, None] * basis) + (lmd * variance) * gram
        rhs = basis.T @ (moments - mass[:, None] * y)
        coefficients = solve(system, rhs, assume_a="pos")
        transform = ClusterRegTransformation(source_frame, target_frame, centers, gamma, coefficients)
        updated = y + basis @ coefficients
        for callback in callbacks:
            callback(transform)
        if new_variance < 1e-8 or np.linalg.norm(updated - warped) <= tol * np.sqrt(len(y)):
            break
        warped, variance = updated, new_variance
    return transform
