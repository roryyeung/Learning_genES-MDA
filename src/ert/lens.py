"""The clay-lens parameterisation: a superellipse of low resistivity in a uniform background.

One member is 8 numbers (LensPrior.PARAMETER_NAMES). A cell centre (x, z) is inside the lens when

    |x' / (L/2)|^p + |z' / (T/2)|^p <= 1,

where (x', z') are the cell's offsets from the lens centre (xc, zc), rotated by the dip.
p = 2 is an ellipse; a large p is nearly a rectangle. Inside the lens the resistivity is
10**log10_rho_lens, elsewhere 10**log10_rho_bg. The ranges are sized for the 50 m interactive
survey (run12_config.SMALL_SURVEY). ES-MDA updates the logit of each parameter (transform), so
members stay inside these bounds.
"""
from dataclasses import dataclass

import numpy as np

from esmda_lib import LogitBounded, PerRow
from ert import mesh

PARAMETER_NAMES = ["xc", "zc", "length", "thickness", "roundness", "dip_deg", "log10_rho_lens", "log10_rho_bg"]


@dataclass(frozen=True)
class LensPrior:
    """AI GENERATED FUNCTION - (low, high) bounds of the 8 lens parameters, in the order of PARAMETER_NAMES.

    Lengths in m (zc negative, down); dip in degrees; resistivities in log10(ohm.m)
    (lens 3-50 ohm.m: clay; background 50-316 ohm.m).

    Positive dip means the lens rises towards +x (x to the right, z up). Any part of a lens above
    z = 0 is cut off by the surface (an outcrop, not a bug). SMALL_SURVEY's inner electrodes span
    x = 0 to 42 m at 2 m spacing, so the fine mesh's last 8 m (x = 42 to 50 m) has no electrodes;
    xc and zc are bounded to keep the lens where the data are sensitive.
    """
    xc: tuple = (6.0, 40.0)
    zc: tuple = (-7.0, -1.5)
    length: tuple = (3.0, 20.0)
    thickness: tuple = (0.5, 4.0)
    roundness: tuple = (2.0, 10.0)
    dip_deg: tuple = (-30.0, 30.0)
    log10_rho_lens: tuple = (0.5, 1.7)
    log10_rho_bg: tuple = (1.7, 2.5)

    def bounds(self):
        """AI GENERATED FUNCTION - (8, 2) array of (low, high) per parameter."""
        return np.array([getattr(self, name) for name in PARAMETER_NAMES], dtype=float)

    def transform(self):
        """AI GENERATED FUNCTION - ES-MDA transform: a logit on each row keeps the parameter inside its bounds."""
        return PerRow([LogitBounded(lo, hi) for lo, hi in self.bounds()])

    def sample(self, N_e, rng):
        """AI GENERATED FUNCTION - (8, N_e) members, each parameter uniform between its bounds."""
        low, high = self.bounds().T
        return low[:, None] + rng.uniform(size=(len(low), N_e)) * (high - low)[:, None]


def render(params, cell_x, cell_z):
    """AI GENERATED FUNCTION - Resistivity (ohm.m) of each cell for one lens member.

    params: (8,) in the order of PARAMETER_NAMES. cell_x, cell_z: (n,) cell centres (m).
    Raises ValueError if a parameter is NaN or infinite, or length or thickness is not positive.
    """
    xc, zc, length, thickness, roundness, dip_deg, log10_rho_lens, log10_rho_bg = np.asarray(params, dtype=float)
    if not np.all(np.isfinite(params)) or length <= 0 or thickness <= 0 or roundness <= 0:
        raise ValueError(f"invalid lens parameters {params}")
    dip = np.radians(dip_deg)
    dx, dz = np.asarray(cell_x) - xc, np.asarray(cell_z) - zc
    x_along = dx * np.cos(dip) + dz * np.sin(dip)           # offsets along and across the dipping lens
    z_across = -dx * np.sin(dip) + dz * np.cos(dip)
    inside = np.abs(x_along / (length / 2)) ** roundness + np.abs(z_across / (thickness / 2)) ** roundness <= 1
    return np.where(inside, 10.0 ** log10_rho_lens, 10.0 ** log10_rho_bg)


def render_forward_model(background, params):
    """AI GENERATED FUNCTION - The lens drawn on the mesh: forward-model table (DataFrame) of one member."""
    return mesh.with_resistivity(background, render(params, background["x"], background["z"]))
