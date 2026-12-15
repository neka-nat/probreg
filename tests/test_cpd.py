import unittest
import numpy as np
import transforms3d as t3d
import open3d as o3
from probreg import cpd
from probreg import transformation as tf


class CPDTest(unittest.TestCase):
    def setUp(self):
        pcd = o3.io.read_point_cloud('data/horse.ply')
        pcd = pcd.voxel_down_sample(voxel_size=0.01)
        self._source = np.asarray(pcd.points)
        rot = t3d.euler.euler2mat(*np.random.uniform(0.0, np.pi / 4, 3))
        self._tf = tf.RigidTransformation(rot, np.zeros(3))
        self._target = self._tf.transform(self._source)

    def test_cpd_registration(self):
        res = cpd.registration_cpd(self._source, self._target)
        self.assertTrue(np.allclose(t3d.euler.mat2euler(res.transformation.rot),
                                    t3d.euler.mat2euler(self._tf.rot), atol=1.0e-2, rtol=1.0e-2))
        self.assertTrue(np.allclose(res.transformation.t, self._tf.t, atol=1.0e-4, rtol=1.0e-4))

    def test_fixed_scale_sigma2_matches_direct_residual(self):
        source = np.array([
            [0.2, -0.1, 0.4],
            [1.0, 0.3, -0.2],
            [-0.5, 1.2, 0.7],
            [0.8, -0.9, 1.1],
            [-1.0, -0.4, 0.2],
        ])
        target = np.array([
            [0.3, -0.7, 1.0],
            [-0.6, 0.2, 0.5],
            [1.1, 0.8, -0.4],
            [0.1, 1.3, 0.9],
        ])
        pmat = np.array([
            [0.70, 0.10, 0.10, 0.10],
            [0.10, 0.60, 0.20, 0.10],
            [0.20, 0.10, 0.50, 0.20],
            [0.05, 0.15, 0.20, 0.60],
            [0.30, 0.20, 0.10, 0.40],
        ])
        estep_res = cpd.EstepResult(
            pmat.sum(axis=0), pmat.sum(axis=1), np.dot(pmat, target), pmat.sum()
        )

        res = cpd.RigidCPD._maximization_step(source, target, estep_res, update_scale=False)

        transformed = res.transformation.transform(source)
        residual = target[None, :, :] - transformed[:, None, :]
        expected = np.sum(pmat[:, :, None] * residual ** 2) / (3.0 * pmat.sum())
        self.assertAlmostEqual(res.sigma2, expected, places=12)

    def test_fixed_scale_zero_noise_convergence(self):
        source = np.random.RandomState(42).uniform(-1.0, 1.0, (30, 3))
        rot = t3d.euler.euler2mat(0.3, -0.2, 0.1)
        expected_tf = tf.RigidTransformation(rot, np.array([0.4, -0.2, 0.3]))
        target = expected_tf.transform(source)

        res = cpd.registration_cpd(
            source, target, update_scale=False, maxiter=100, tol=1.0e-8
        )

        self.assertTrue(np.allclose(res.transformation.rot, rot, atol=1.0e-5, rtol=1.0e-5))
        self.assertTrue(np.allclose(res.transformation.t, expected_tf.t, atol=1.0e-5, rtol=1.0e-5))

if __name__ == "__main__":
    unittest.main()
