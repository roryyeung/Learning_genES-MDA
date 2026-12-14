"""The pixel parameterisation: one log10 resistivity per block of a regular grid, with a Gaussian-random-field prior.

The survey area (length_m x depth_m) is cut into nz rows by nx columns of equal blocks. Block
(iz, ix) is entry iz * nx + ix of the parameter vector (row 0 is the top). Every mesh cell
takes the value of the block that contains its centre; cells in the padding take the nearest
block. The default 25 x 100 blocks of 0.5 m cover the 50 m x 12.5 m interactive survey.
"""
import warnings

import numpy as np

from ert import mesh


class GridMap:
    """AI GENERATED FUNCTION - Maps a block grid (nz, nx) onto mesh cells.

    cell_x, cell_z: (n,) cell centres of the mesh (m, z negative down). length_m, depth_m: size of
    the survey area covered by the blocks (m, depth positive). to_mesh then gives one value per cell.
    On SMALL_SURVEY the electrodes span x = 0 to 42 m, so blocks at x > 42 m and the deepest blocks
    are constrained by the prior only.
    """

    def __init__(self, nz, nx, cell_x, cell_z, length_m, depth_m):
        """AI GENERATED FUNCTION - Store the pixel grid and map each mesh cell to its pixel."""
        self.nz, self.nx = nz, nx
        self.dx, self.dz = length_m / nx, depth_m / nz
        column = np.clip(np.floor(np.asarray(cell_x) / self.dx), 0, nx - 1).astype(int)
        row = np.clip(np.floor(-np.asarray(cell_z) / self.dz), 0, nz - 1).astype(int)
        self.block_of_cell = row * nx + column

    def to_mesh(self, log10_rho_blocks):
        """AI GENERATED FUNCTION - (nz*nx,) block values -> (n,) value per mesh cell."""
        if not np.all(np.isfinite(log10_rho_blocks)):
            raise ValueError("block values must be finite")
        return np.asarray(log10_rho_blocks)[self.block_of_cell]

    def render_forward_model(self, background, log10_rho_blocks):
        """AI GENERATED FUNCTION - The blocks drawn on the mesh: forward-model table (DataFrame), resistivity 10**value."""
        return mesh.with_resistivity(background, 10.0 ** self.to_mesh(log10_rho_blocks))


def block_positions(grid):
    """AI GENERATED FUNCTION - (nz*nx, 2) block centres (x m, z m negative down), in parameter order. Used for localisation.

    Blocks at x > 42 m (beyond the last electrode) and the deepest blocks are constrained by the prior only.
    """
    x = (np.arange(grid.nx) + 0.5) * grid.dx
    z = -(np.arange(grid.nz) + 0.5) * grid.dz
    x_grid, z_grid = np.meshgrid(x, z)                      # shape (nz, nx): row = depth
    return np.column_stack([x_grid.ravel(), z_grid.ravel()])


def grf_prior(nz, nx, dx, dz, corr_len_x=8.0, corr_len_z=2.0, mean_log10=2.0, std_log10=0.4,
              N_e=100, rng=None):
    """AI GENERATED FUNCTION - (nz*nx, N_e) samples of a Gaussian random field, one column per member.

    The covariance between two blocks a distance (hx, hz) apart is the exponential
        std**2 * exp(-sqrt((hx / corr_len_x)**2 + (hz / corr_len_z)**2)).
    Sampled by FFT circulant embedding: the grid is embedded in a periodic grid 2 times larger
    (4 times if that is not enough), where the covariance is circulant, so its eigenvalues are the
    FFT of one row of the covariance. If any are still negative they are clipped to 0 and a warning
    reports the fraction clipped; otherwise the field covariance is exactly the target.
    """
    rng = np.random.default_rng() if rng is None else rng
    for factor in (2, 4):
        n_z, n_x = factor * nz, factor * nx
        lag_z = np.minimum(np.arange(n_z), n_z - np.arange(n_z)) * dz          # periodic distance
        lag_x = np.minimum(np.arange(n_x), n_x - np.arange(n_x)) * dx
        correlation = np.exp(-np.sqrt((lag_x[None, :] / corr_len_x) ** 2 + (lag_z[:, None] / corr_len_z) ** 2))
        eigenvalues = np.fft.fft2(correlation).real
        if eigenvalues.min() >= -1e-10 * eigenvalues.max():
            break
    clipped = np.mean(eigenvalues < -1e-10 * eigenvalues.max())
    if clipped > 0:
        warnings.warn(f"grf_prior: clipped {100 * clipped:.2f}% of negative circulant eigenvalues; "
                      "the field covariance is only approximately the target")
    amplitude = np.sqrt(np.maximum(eigenvalues, 0) / eigenvalues.size)
    samples = np.empty((nz * nx, N_e))
    for j in range(0, N_e, 2):                               # one complex FFT gives two independent fields
        noise = rng.standard_normal(eigenvalues.shape) + 1j * rng.standard_normal(eigenvalues.shape)
        field = np.fft.fft2(amplitude * noise)
        samples[:, j] = field.real[:nz, :nx].ravel()
        if j + 1 < N_e:
            samples[:, j + 1] = field.imag[:nz, :nx].ravel()
    return mean_log10 + std_log10 * samples
