"""Small plotting helpers of notebook 05: models as images, box and lens outlines, pseudosections.

They only reshape arrays for matplotlib; the notebook does the plotting.
"""
import numpy as np

from ert import box


def cell_image(cell_x, cell_z, values, x_lim, z_lim, cell_m):
    """AI GENERATED FUNCTION - Mesh-cell values inside a window as an image for imshow, and its extent.

    cell_x, cell_z, values: (n,) cell centres (m, z negative down) and one value per cell.
    x_lim = (x0, x1), z_lim = (z_top, z_bottom), e.g. (0, -25): the window, filled by cells of
    size cell_m (the uniform survey part of the mesh). Returns (image (rows, columns), extent).
    """
    cell_x, cell_z, values = (np.asarray(a, dtype=float) for a in (cell_x, cell_z, values))
    n_columns = int(round((x_lim[1] - x_lim[0]) / cell_m))
    n_rows = int(round((z_lim[0] - z_lim[1]) / cell_m))
    column = np.floor((cell_x - x_lim[0]) / cell_m).astype(int)
    row = np.floor((z_lim[0] - cell_z) / cell_m).astype(int)
    inside = (column >= 0) & (column < n_columns) & (row >= 0) & (row < n_rows)
    image = np.full((n_rows, n_columns), np.nan)
    image[row[inside], column[inside]] = values[inside]
    return image, [x_lim[0], x_lim[1], z_lim[1], z_lim[0]]


def box_outline(u, **survey_and_prior):
    """AI GENERATED FUNCTION - (x, z) corners of the closed outline of the box with unit parameters u (5,), in m."""
    geometry = box.unit_to_box(np.reshape(u, (5, 1)), **survey_and_prior)
    x0, x1 = geometry["x_start"][0], geometry["x_end"][0]
    z0, z1 = geometry["z_start"][0], geometry["z_end"][0]
    return np.array([x0, x1, x1, x0, x0]), np.array([z0, z0, z1, z1, z0])


def lens_outline(params, n_points=200):
    """AI GENERATED FUNCTION - (x, z) points of the outline of a lens (params in the order of lens.PARAMETER_NAMES), in m.

    The superellipse |x'/(L/2)|^p + |z'/(T/2)|^p = 1, rotated by the dip as in lens.render.
    """
    xc, zc, length, thickness, roundness, dip_deg = np.asarray(params, dtype=float)[:6]
    t = np.linspace(0, 2 * np.pi, n_points)
    along = length / 2 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / roundness)
    across = thickness / 2 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / roundness)
    dip = np.radians(dip_deg)
    return xc + along * np.cos(dip) - across * np.sin(dip), zc + along * np.sin(dip) + across * np.cos(dip)


def pseudosection_grid(d, mask):
    """AI GENERATED FUNCTION - The data vector d (1034,) back on the folded (45, 44) pseudosection grid, NaN elsewhere."""
    grid = np.full(mask.shape, np.nan)
    grid[mask] = d
    return grid
