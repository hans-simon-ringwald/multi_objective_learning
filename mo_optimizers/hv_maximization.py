"""
The class HvMaximization is based on the algorithm described by
Wang, Hao, et al.
"Hypervolume indicator gradient ascent multi-objective optimization."
International conference on evolutionary multi-criterion optimization. Springer, Cham, 2017.
"""

import numpy as np
import torch

from .functions_evaluation import fastNonDominatedSort
from .functions_hv_grad_3d import grad_multi_sweep_with_duplicate_handling


class ParetoCheckpointArchive(object):
    """A bounded archive of mutually non-dominated objective checkpoints."""

    def __init__(self, n_mo_obj, max_size=50):
        if max_size is None or max_size < 0:
            raise ValueError("max_size must be a non-negative integer")
        self.n_mo_obj = int(n_mo_obj)
        self.max_size = int(max_size)
        self.points = np.empty((self.n_mo_obj, 0), dtype=float)

    def __len__(self):
        return self.points.shape[1]

    def as_array(self):
        return self.points.copy()

    def insert(self, mo_obj_val):
        if self.max_size == 0:
            return self.points.copy()
        points = np.asarray(mo_obj_val, dtype=float)
        if points.ndim == 1:
            points = points.reshape(self.n_mo_obj, -1)
        if points.shape[0] != self.n_mo_obj:
            raise ValueError(
                "archive points must have shape (n_mo_obj, n_mo_sol), got {}".format(
                    points.shape
                )
            )
        combined = np.concatenate((self.points, points), axis=1)
        combined = np.unique(combined.T, axis=0).T
        combined = combined[:, self._pareto_indices(combined)]
        if combined.shape[1] > self.max_size:
            keep = self._crowding_keep(combined, self.max_size)
            combined = combined[:, keep]
        self.points = combined
        return self.points.copy()

    add = insert
    update = insert

    def _pareto_indices(self, points):
        n_points = points.shape[1]
        keep = np.ones(n_points, dtype=bool)
        for i in range(n_points):
            dominated = np.all(points <= points[:, i][:, None], axis=0) & \
                        np.any(points < points[:, i][:, None], axis=0)
            dominated[i] = False
            if np.any(dominated):
                keep[i] = False
        return np.where(keep)[0]

    def _crowding_keep(self, points, keep_size):
        n_points = points.shape[1]
        if keep_size >= n_points:
            return np.arange(n_points)
        keep = np.arange(n_points)
        distances = np.zeros(n_points, dtype=float)
        for objective in range(self.n_mo_obj):
            order = np.argsort(points[objective])
            distances[order[0]] = np.inf
            distances[order[-1]] = np.inf
            spread = points[objective, order[-1]] - points[objective, order[0]]
            if spread > 0:
                for position in range(1, n_points - 1):
                    left = points[objective, order[position - 1]]
                    right = points[objective, order[position + 1]]
                    distances[order[position]] += (right - left) / spread
        order = np.argsort(-distances)
        return keep[order[:keep_size]]


ParetoArchive = ParetoCheckpointArchive
CheckpointArchive = ParetoCheckpointArchive


class HvMaximization(object):
    """
    Mo optimizer for calculating dynamic weights using higamo style hv maximization
    based on Hao Wang et al.'s HIGA-MO
    uses non-dominated sorting to create multiple fronts, and maximize hypervolume of each
    """
    def __init__(self, n_mo_sol, n_mo_obj, ref_point, obj_space_normalize=True,
                 archive_size=0, archive_margin=0.1):
        super(HvMaximization, self).__init__()
        self.name = 'hv_maximization'
        self.ref_point = np.array(ref_point)
        self.n_mo_sol = n_mo_sol
        self.n_mo_obj = n_mo_obj
        self.obj_space_normalize = obj_space_normalize
        self.archive_margin = float(archive_margin)
        self.archive = ParetoCheckpointArchive(n_mo_obj, archive_size)

    def update_archive(self, mo_obj_val):
        return self.archive.insert(mo_obj_val)

    def archive_points(self):
        return self.archive.as_array()


    def compute_weights(self, mo_obj_val):
        n_mo_obj = self.n_mo_obj
        n_mo_sol = self.n_mo_sol

        # non-dom sorting to create multiple fronts
        hv_subfront_indices = fastNonDominatedSort(mo_obj_val)
        reference_values = mo_obj_val
        if len(self.archive) > 0:
            reference_values = np.concatenate(
                (mo_obj_val, self.archive.points), axis=1
            )
        dyn_ref_point = (1.0 + self.archive_margin) * np.max(
            reference_values, axis=1
        )
        for i_obj in range(0,n_mo_obj):
            dyn_ref_point[i_obj] = np.maximum(self.ref_point[i_obj],dyn_ref_point[i_obj])
        number_of_fronts = np.max(hv_subfront_indices) + 1 # +1 because of 0 indexing
        
        obj_space_multifront_hv_gradient = np.zeros((n_mo_obj,n_mo_sol))
        for i_fronts in range(0,number_of_fronts):
            # compute HV gradients for current front
            temp_grad_array = grad_multi_sweep_with_duplicate_handling(mo_obj_val[:, (hv_subfront_indices == i_fronts) ],dyn_ref_point)
            obj_space_multifront_hv_gradient[:, (hv_subfront_indices == i_fronts) ] = temp_grad_array

        # normalize the hv_gradient in obj space (||dHV/dY|| == 1)
        normalized_obj_space_multifront_hv_gradient = np.zeros((n_mo_obj,n_mo_sol))
        for i_mo_sol in range(0,n_mo_sol):
            w = np.sqrt(np.sum(obj_space_multifront_hv_gradient[:,i_mo_sol]**2.0))
            if np.isclose(w,0):
                w = 1
            if self.obj_space_normalize:
                normalized_obj_space_multifront_hv_gradient[:,i_mo_sol] = obj_space_multifront_hv_gradient[:,i_mo_sol]/w
            else:
                normalized_obj_space_multifront_hv_gradient[:,i_mo_sol] = obj_space_multifront_hv_gradient[:,i_mo_sol]

        dynamic_weights = torch.tensor(normalized_obj_space_multifront_hv_gradient, dtype=torch.float)
        return(dynamic_weights)
