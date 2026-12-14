"""The buried-box parameterisation of the surrogate's training data (Run 10 generator).

One member is five numbers u = (u_width, u_height, u_x, u_z, u_rho), each in (0, 1). They are
the uniform draws of the generator (R2_library/box_model.py lines 359-387):

    width   w = 1 + 19 u_width                       m
    height  h = 1 + 9 u_height                       m
    x_start   = u_x (200 - w),       x_end = x_start + w           m
    z_start   = -2 + u_z (-15 - h + 2),  z_end = z_start - h       m (negative down)
    log10_rho = log10(200) + u_rho (4 - log10(200))                log10(ohm.m)

So a uniform u gives exactly the training distribution of boxes. ES-MDA updates logit(u)
(box_transform), so every member stays inside these ranges, which keeps the surrogate inside
the domain it was trained on.
"""
import numpy as np

from esmda_lib import LogitBounded, PerRow
from ert.run12_config import PRIOR, SURVEY
from R2_library.box_model import create_buried_box

PARAMETER_NAMES = ["u_width", "u_height", "u_x", "u_z", "u_rho"]


def unit_to_box(u, prior=PRIOR, survey=SURVEY):
    """AI GENERATED FUNCTION - Box geometry from unit parameters, as the generator samples it.

    u: (5, N_e), each row in [0, 1], rows in the order of PARAMETER_NAMES.
    Returns a dict of (N_e,) arrays: x_start, x_end, z_start, z_end (m, z negative down)
    and log10_rho (log10 ohm.m). Raises ValueError if u is NaN, infinite or outside [0, 1]
    (beyond 1e-9 of rounding), which would otherwise draw a silently wrong box.
    """
    u = np.asarray(u, dtype=float)
    if not np.all(np.isfinite(u)) or u.min() < -1e-9 or u.max() > 1 + 1e-9:
        raise ValueError("box parameters u must be finite and in [0, 1]")
    u = np.clip(u, 0.0, 1.0)
    width = prior.width_m[0] + u[0] * (prior.width_m[1] - prior.width_m[0])
    height = prior.height_m[0] + u[1] * (prior.height_m[1] - prior.height_m[0])
    x_start = u[2] * (survey.length_m - width)
    z_start = prior.top_m[0] + u[3] * (prior.top_m[1] - height - prior.top_m[0])
    log10_rho = prior.log10_rho[0] + u[4] * (prior.log10_rho[1] - prior.log10_rho[0])
    return {"x_start": x_start, "x_end": x_start + width,
            "z_start": z_start, "z_end": z_start - height,
            "log10_rho": log10_rho}


def box_to_unit(box, prior=PRIOR, survey=SURVEY):
    """AI GENERATED FUNCTION - The inverse of unit_to_box: box dict (scalars or (N_e,) arrays) -> u (5, N_e)."""
    x_start, x_end = np.atleast_1d(box["x_start"]), np.atleast_1d(box["x_end"])
    z_start, z_end = np.atleast_1d(box["z_start"]), np.atleast_1d(box["z_end"])
    log10_rho = np.atleast_1d(box["log10_rho"])
    width = x_end - x_start
    height = z_start - z_end
    return np.array([
        (width - prior.width_m[0]) / (prior.width_m[1] - prior.width_m[0]),
        (height - prior.height_m[0]) / (prior.height_m[1] - prior.height_m[0]),
        x_start / (survey.length_m - width),
        (z_start - prior.top_m[0]) / (prior.top_m[1] - height - prior.top_m[0]),
        (log10_rho - prior.log10_rho[0]) / (prior.log10_rho[1] - prior.log10_rho[0]),
    ], dtype=float)


def box_transform():
    """AI GENERATED FUNCTION - ES-MDA transform for u: logit on each of the 5 rows, so u stays in (0, 1).

    Inflation is applied in physical space after transform.backward, so with this bounded transform
    and inflation > 1 a member can leave (0, 1).
    """
    return PerRow([LogitBounded(0.0, 1.0) for _ in PARAMETER_NAMES])


def render_box(background, u, survey=SURVEY):
    """AI GENERATED FUNCTION - The forward model of one member: its box drawn on the background.

    background: DataFrame of forward_model.dat (columns x, z, resis, log10(resis)), one row per
    mesh cell, all at survey.background_ohm_m. u: (5,) unit parameters of one member.
    Uses the generator's own create_buried_box (cells whose centre lies inside the box get
    the box resistivity 10**log10_rho). Returns a new DataFrame; background is not changed.
    """
    box = unit_to_box(np.reshape(u, (5, 1)), survey=survey)
    return create_buried_box(background.copy(),
                             float(box["x_start"][0]), float(box["x_end"][0]),
                             float(box["z_start"][0]), float(box["z_end"][0]),
                             10 ** float(box["log10_rho"][0]),
                             background_resistivity=survey.background_ohm_m)
