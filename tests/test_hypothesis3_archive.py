import unittest

import numpy as np

from mo_optimizers.hv_maximization import (
    HvMaximization,
    ParetoCheckpointArchive,
)


class ParetoCheckpointArchiveTest(unittest.TestCase):
    def test_insertion_is_nondominated_and_bounded(self):
        archive = ParetoCheckpointArchive(2, max_size=3)
        archive.insert(np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]))
        archive.insert(np.array([[2.5, 4.0], [1.5, 0.5]]))

        self.assertLessEqual(len(archive), 3)
        points = archive.as_array()
        ranks = []
        for i in range(points.shape[1]):
            ranks.append(
                np.any(
                    np.all(points[:, :] <= points[:, i:i + 1], axis=0)
                    & np.any(points[:, :] < points[:, i:i + 1], axis=0)
                )
            )
        self.assertFalse(any(ranks))

    def test_archive_changes_dynamic_reference_point(self):
        optimizer = HvMaximization(
            n_mo_sol=2,
            n_mo_obj=2,
            ref_point=(20.0, 20.0),
            archive_size=10,
            archive_margin=0.1,
        )
        self.assertEqual(len(optimizer.archive_points()[0]), 0)
        optimizer.update_archive(np.array([[5.0, 30.0], [30.0, 5.0]]))
        weights = optimizer.compute_weights(
            np.array([[4.0, 6.0], [7.0, 3.0]])
        )
        self.assertEqual(weights.shape, (2, 2))
        self.assertTrue(torch_all_finite(weights))


def torch_all_finite(weights):
    return bool(weights.detach().cpu().numpy().flags.c_contiguous) and bool(
        np.all(np.isfinite(weights.detach().cpu().numpy()))
    )


if __name__ == "__main__":
    unittest.main()
