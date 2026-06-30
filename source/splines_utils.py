import numpy as _np
from math import factorial as _factorial

class Bernstein0:

    def __init__(self, segments, grid=None):
        
        self.segments = [
            _np.array(control_points, dtype=float, copy=True)
            for control_points in segments
        ]

        if grid is None:
            grid = range(len(segments) + 1)

        self.grid = _np.array(list(grid), dtype=float)
        self.degrees = [len(control_points) - 1 for control_points in self.segments]
        self.binomials = [
            _np.array([self._comb(deg, i) for i in range(deg + 1)], dtype=float)
            for deg in self.degrees
        ]

    def evaluate(self, t):

        t_arr = _np.asarray(t, dtype=float)
        scalar_input = t_arr.ndim == 0
        t_flat = t_arr.reshape(-1)

        # Find segment index for each t
        idx = _np.searchsorted(self.grid, t_flat, side="right") - 1

        # Exact final endpoint belongs to the last segment
        idx[t_flat == self.grid[-1]] = len(self.grid) - 2

        # Output shape: number of t values x point dimension
        point_dim = self.segments[0].shape[1]
        out = _np.empty((len(t_flat), point_dim), dtype=float)

        for seg_idx in _np.unique(idx):
            mask = idx == seg_idx

            t0 = self.grid[seg_idx]
            t1 = self.grid[seg_idx + 1]

            u = (t_flat[mask] - t0) / (t1 - t0)

            control_points = self.segments[seg_idx]
            degree = self.degrees[seg_idx]
            binomials = self.binomials[seg_idx]

            powers = _np.arange(degree + 1)

            basis = (
                binomials[None, :]
                * u[:, None] ** powers[None, :]
                * (1.0 - u[:, None]) ** (degree - powers)[None, :]
            )

            out[mask] = basis @ control_points

        if scalar_input:
            return out[0]

        return out.reshape(t_arr.shape + (point_dim,))

    @staticmethod
    def _comb(n, k):
        return _factorial(n) // _factorial(k) // _factorial(n - k)