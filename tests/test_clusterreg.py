import unittest

import numpy as np
import open3d as o3
from scipy.spatial.distance import cdist

from probreg import clusterreg
from probreg.transformation import Transformation


class ClusterRegTest(unittest.TestCase):
    def setUp(self):
        self.source = np.random.RandomState(42).uniform(-1, 1, (60, 2))
        self.target = self.source.copy()
        self.target[:, 1] += 0.12 * np.sin(3 * self.source[:, 0])

    def test_nonrigid(self):
        source = self.source.copy()
        target = self.target[::-1].copy()
        fit = clusterreg.registration_clusterreg(source, target)
        self.assertIsInstance(fit, Transformation)
        before = np.linalg.norm(self.source - self.target)
        self.assertLess(np.linalg.norm(fit.transform(source) - self.target), 0.5 * before)
        np.testing.assert_array_equal(source, self.source)
        np.testing.assert_array_equal(target, self.target[::-1])
        np.testing.assert_allclose(fit.transform(source[::3]), fit.transform(source)[::3])

    def test_full_rank_first_update(self):
        # Compare against the original full Gram system in Eq. (9).
        def normalize(points):
            centered = points - points.mean(axis=0)
            return centered / np.sqrt(np.mean(np.sum(centered**2, axis=1)))

        y = normalize(self.source[:10])
        x = normalize(self.target[:13])
        membership = np.exp(-cdist(x, y, "sqeuclidean") / 0.5)
        membership /= membership.sum(axis=1, keepdims=True)
        mass = membership.sum(axis=0)
        kernel = np.exp(-2 * cdist(y, y, "cityblock"))
        rhs = (membership.T @ x) / mass[:, None] - y
        weights = np.linalg.solve(kernel + np.diag(0.1 / mass), rhs)
        fit = clusterreg.registration_clusterreg(y, x, maxiter=1, n_landmarks=len(y))
        np.testing.assert_allclose(fit.transform(y), y + kernel @ weights, atol=1e-10)

    def test_batching_and_callbacks(self):
        history = []
        target = self.target[::2]
        fit = clusterreg.registration_clusterreg(
            self.source, target, batch_size=7, maxiter=3, callbacks=[history.append]
        )
        self.assertEqual(len(history), 3)
        self.assertIs(history[-1], fit)
        reference = clusterreg.registration_clusterreg(self.source, target, maxiter=3)
        np.testing.assert_allclose(fit.transform(self.source), reference.transform(self.source), atol=1e-10)

    def test_open3d(self):
        xyz = np.column_stack((self.source, self.source[:, 0] ** 2))
        target = 2.5 * xyz + [1, 3, 5]
        cloud = o3.geometry.PointCloud(o3.utility.Vector3dVector(xyz))
        other = o3.geometry.PointCloud(o3.utility.Vector3dVector(target))
        fit = clusterreg.registration_clusterreg(cloud, other)
        result = fit.transform(cloud.points)
        self.assertIsInstance(result, o3.utility.Vector3dVector)
        np.testing.assert_allclose(np.asarray(result), target, atol=1e-4)
        np.testing.assert_array_equal(np.asarray(cloud.points), xyz)

    def test_invalid_input(self):
        for source in (np.empty((0, 2)), np.ones((5, 2)), np.full((4, 2), np.nan), np.eye(3)):
            with self.assertRaises(ValueError):
                clusterreg.registration_clusterreg(source, self.target)
        for options in (dict(beta=0), dict(n_landmarks=61), dict(batch_size=0), dict(maxiter=0)):
            with self.assertRaises(ValueError):
                clusterreg.registration_clusterreg(self.source, self.target, **options)
