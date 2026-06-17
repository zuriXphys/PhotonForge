"""
mode_solver.py — Eigenmode field profiles for rectangular waveguides.

Computes the 2-D transverse intensity distribution of the (m, n) mode
by combining the 1-D slab solutions found by the EIM.

The approach:
  - Solve the vertical (height) and horizontal (width) slabs independently.
  - Build the 2-D field as the product of the two 1-D field profiles.
  - Each 1-D profile is the analytical TE/TM eigenfunction of the slab:
      core region   : E ∝ cos(kx * y + phase)
      cladding      : E ∝ exp(-gamma * |y - ±d/2|)

References
----------
Saleh, B. & Teich, M. (2019). Fundamentals of Photonics (3rd ed.). §8.2.
"""

from __future__ import annotations

import logging

import numpy as np

from solver.waveguide import (
    ModeType,
    _solve_slab,
    _validate_inputs,
)

logger = logging.getLogger(__name__)


def mode_field_2d(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
    mode: ModeType = "TE",
    mode_order_x: int = 0,
    mode_order_y: int = 0,
    nx: int = 256,
    ny: int = 256,
    window_factor: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the normalised 2-D transverse electric field amplitude |E(x,y)|.

    Parameters
    ----------
    width_nm, height_nm  : waveguide cross-section [nm]
    wavelength_nm        : free-space wavelength [nm]
    n_core, n_clad       : refractive indices
    mode                 : "TE" or "TM"
    mode_order_x/y       : lateral mode orders (0 = fundamental)
    nx, ny               : grid resolution
    window_factor        : plot window half-width as a multiple of waveguide dim

    Returns
    -------
    x  : 1-D array of x-coordinates [nm],  shape (nx,)
    y  : 1-D array of y-coordinates [nm],  shape (ny,)
    E2 : 2-D intensity array |E|²,          shape (ny, nx)  — normalised to peak=1
    """
    _validate_inputs(width_nm, height_nm, wavelength_nm, n_core, n_clad)

    # Solve each slab
    n_eff_y = _solve_slab(height_nm, wavelength_nm, n_core, n_clad, mode, mode_order_y)
    n_eff_x = _solve_slab(width_nm,  wavelength_nm,
                           max(n_eff_y, n_clad + 1e-8), n_clad, mode, mode_order_x)

    k0 = 2 * np.pi / (wavelength_nm * 1e-9)

    # 1-D field profile along a single axis
    def _field_1d(coord_nm: np.ndarray, thickness_nm: float, n_eff: float) -> np.ndarray:
        if n_eff <= n_clad:
            # Unguided — return flat (leaky) field
            return np.ones_like(coord_nm, dtype=float)

        d = thickness_nm * 1e-9
        coord = coord_nm * 1e-9
        kx    = k0 * np.sqrt(max(n_core**2 - n_eff**2, 0.0))
        gamma = k0 * np.sqrt(max(n_eff**2  - n_clad**2, 0.0))

        # Phase to enforce symmetry for the fundamental (even) mode:
        # cos(kx * y) in core, decaying exponential in cladding.
        E = np.zeros_like(coord, dtype=float)
        inside  = np.abs(coord) <= d / 2
        outside = ~inside

        E[inside]  = np.cos(kx * coord[inside])
        # Match boundary at ±d/2: E(d/2) = cos(kx * d/2)
        E_boundary = np.cos(kx * d / 2)
        # For higher orders the symmetry alternates — handle sign
        E[outside] = E_boundary * np.exp(-gamma * (np.abs(coord[outside]) - d / 2))

        # For odd modes (mode_order > 0) multiply core by sin-like pattern
        # We use the full series: the n-th mode has n half-sinusoids in the core
        # Replace cos with the correct parity
        if mode_order_y > 0 or mode_order_x > 0:
            # General: cos for even orders, sin for odd orders
            order = mode_order_y if thickness_nm == height_nm else mode_order_x
            if order % 2 == 1:
                E[inside] = np.sin(kx * coord[inside])
                E_boundary = np.sin(kx * d / 2)
                sign = np.sign(coord[outside])
                E[outside] = sign * E_boundary * np.exp(-gamma * (np.abs(coord[outside]) - d / 2))

        return E

    # Build coordinate axes (in nm)
    wx = window_factor * width_nm
    wy = window_factor * height_nm
    x_nm = np.linspace(-wx, wx, nx)
    y_nm = np.linspace(-wy, wy, ny)

    Ex = _field_1d(x_nm, width_nm,  n_eff_x)
    Ey = _field_1d(y_nm, height_nm, n_eff_y)

    # 2-D field: outer product of the two 1-D profiles
    E2 = np.outer(Ey**2, Ex**2)

    # Normalise to peak intensity = 1
    peak = E2.max()
    if peak > 0:
        E2 = E2 / peak

    return x_nm, y_nm, E2


def mode_field_widths(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
    mode: ModeType = "TE",
) -> dict[str, float]:
    """
    Return the 1/e² mode field widths (MFW) in x and y [nm],
    estimated from the slab eigenmode penetration depths.
    """
    _validate_inputs(width_nm, height_nm, wavelength_nm, n_core, n_clad)

    k0 = 2 * np.pi / (wavelength_nm * 1e-9)

    def _mfw(thickness_nm: float, n_eff: float, n_c: float) -> float:
        if n_eff <= n_c:
            return float("inf")
        gamma = k0 * np.sqrt(n_eff**2 - n_c**2)
        pen_depth_nm = (1.0 / gamma) * 1e9   # [nm]
        # MFW (1/e²) = core width + 2 × penetration depth on each side
        return thickness_nm + 2.0 * pen_depth_nm

    n_eff_y = _solve_slab(height_nm, wavelength_nm, n_core, n_clad, mode, 0)
    n_eff_x = _solve_slab(width_nm, wavelength_nm,
                           max(n_eff_y, n_clad + 1e-8), n_clad, mode, 0)

    return {
        "mfw_x_nm": _mfw(width_nm,  n_eff_x, n_clad),
        "mfw_y_nm": _mfw(height_nm, n_eff_y, n_clad),
    }
