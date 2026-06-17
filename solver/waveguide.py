"""
waveguide.py — Rectangular waveguide solver using the Effective Index Method (EIM).

The EIM decomposes a 2-D ridge waveguide into two 1-D slab problems:
  1. Vertical slab  → n_eff_y  (guided in height direction)
  2. Horizontal slab → n_eff_x  (guided in width direction, using n_eff_y as core)

For each slab the transverse resonance condition is solved numerically:

  TE:  k_x * d = m*pi - arctan(gamma_L/k_x) - arctan(gamma_R/k_x)
  TM:  k_x * d = m*pi - arctan((n_c/n_s)^2 * gamma_L/k_x)
                       - arctan((n_c/n_s)^2 * gamma_R/k_x)

where
  k_x   = sqrt(k0^2 * n_core^2 - beta^2)   transverse wave-vector in core
  gamma = sqrt(beta^2 - k0^2 * n_clad^2)    evanescent decay in cladding
  beta  = k0 * n_eff                         propagation constant

References
----------
Okamoto, K. (2006). Fundamentals of Optical Waveguides (2nd ed.). Academic Press.
Saleh, B. & Teich, M. (2019). Fundamentals of Photonics (3rd ed.). Wiley.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from scipy.optimize import brentq

logger = logging.getLogger(__name__)

ModeType = Literal["TE", "TM"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def effective_index(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
    mode: ModeType = "TE",
    mode_order: int = 0,
) -> float:
    """
    Compute the effective index of a rectangular waveguide via EIM.

    Parameters
    ----------
    width_nm     : waveguide width  [nm]
    height_nm    : waveguide height [nm]
    wavelength_nm: free-space wavelength [nm]
    n_core       : core refractive index
    n_clad       : cladding refractive index (symmetric cladding assumed)
    mode         : "TE" or "TM"
    mode_order   : 0 = fundamental, 1 = first-order, …

    Returns
    -------
    float : effective index (n_clad < n_eff < n_core), or n_clad if unguided.

    Raises
    ------
    ValueError : on physically invalid inputs.
    """
    _validate_inputs(width_nm, height_nm, wavelength_nm, n_core, n_clad)

    # Step 1 — solve vertical slab (height)
    n_eff_y = _solve_slab(
        thickness_nm=height_nm,
        wavelength_nm=wavelength_nm,
        n_core=n_core,
        n_clad=n_clad,
        mode=mode,
        mode_order=mode_order,
    )

    if n_eff_y <= n_clad:
        logger.debug("Waveguide is unguided in the vertical direction.")
        return float(n_clad)

    # Step 2 — solve horizontal slab (width), using n_eff_y as the effective core
    n_eff_x = _solve_slab(
        thickness_nm=width_nm,
        wavelength_nm=wavelength_nm,
        n_core=n_eff_y,
        n_clad=n_clad,
        mode=mode,
        mode_order=mode_order,
    )

    return float(n_eff_x)


def confinement_factor(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
    mode: ModeType = "TE",
    nx: int = 256,
    ny: int = 256,
) -> float:
    """
    Estimate the power confinement factor Γ = P_core / P_total.

    Uses the squared Gaussian-approximated mode field whose 1/e half-widths
    are estimated from the penetration depths of the solved slab eigenmodes.

    Returns
    -------
    float in [0, 1].
    """
    _validate_inputs(width_nm, height_nm, wavelength_nm, n_core, n_clad)

    k0 = 2 * np.pi / (wavelength_nm * 1e-9)

    # EIM chain: vertical slab first, then horizontal with n_eff_y as core
    n_eff_y = _solve_slab(height_nm, wavelength_nm, n_core, n_clad, "TE", 0)
    if n_eff_y <= n_clad:
        return 0.0  # unguided in height

    n_eff_x = _solve_slab(width_nm, wavelength_nm, n_eff_y, n_clad, "TE", 0)
    if n_eff_x <= n_clad:
        return 0.0  # unguided in width

    # evanescent decay lengths (penetration depth) in nm
    def _pen_depth(n_eff: float, n_c: float) -> float:
        gamma = k0 * np.sqrt(max(n_eff**2 - n_c**2, 1e-30))
        return (1.0 / gamma) * 1e9

    pen_y = _pen_depth(n_eff_y, n_clad)
    pen_x = _pen_depth(n_eff_x, n_clad)

    # Field extent sigma = half-dim + penetration depth
    sigma_x = width_nm / 2 + pen_x
    sigma_y = height_nm / 2 + pen_y

    # Build normalised 2-D Gaussian field on a window wide enough to capture tails
    x = np.linspace(-5 * sigma_x, 5 * sigma_x, nx)
    y = np.linspace(-5 * sigma_y, 5 * sigma_y, ny)
    X, Y = np.meshgrid(x, y)
    field2 = np.exp(-(X**2 / (2 * sigma_x**2) + Y**2 / (2 * sigma_y**2)))

    # Mask for core region
    core_mask = (np.abs(X) <= width_nm / 2) & (np.abs(Y) <= height_nm / 2)

    gamma = float(field2[core_mask].sum() / field2.sum())
    return float(np.clip(gamma, 0.0, 1.0))


def group_index(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
    mode: ModeType = "TE",
    dwl_nm: float = 0.5,
) -> float:
    """
    Numerical group index  n_g = n_eff - λ * dn_eff/dλ.

    Uses central finite difference with step dwl_nm.
    """
    _validate_inputs(width_nm, height_nm, wavelength_nm, n_core, n_clad)
    wl1 = wavelength_nm - dwl_nm
    wl2 = wavelength_nm + dwl_nm
    neff1 = effective_index(width_nm, height_nm, wl1, n_core, n_clad, mode)
    neff2 = effective_index(width_nm, height_nm, wl2, n_core, n_clad, mode)
    neff0 = effective_index(width_nm, height_nm, wavelength_nm, n_core, n_clad, mode)
    dn_dwl = (neff2 - neff1) / (2 * dwl_nm)
    return float(neff0 - wavelength_nm * dn_dwl)


def dispersion_ps_nm_km(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
    mode: ModeType = "TE",
    dwl_nm: float = 1.0,
) -> float:
    """
    Group-velocity dispersion D [ps/(nm·km)]  = -λ/c * d²n_eff/dλ²
    """
    _validate_inputs(width_nm, height_nm, wavelength_nm, n_core, n_clad)
    c_nm_ps = 2.998e17  # speed of light in nm/ps
    wl1 = wavelength_nm - dwl_nm
    wl2 = wavelength_nm + dwl_nm
    neff1 = effective_index(width_nm, height_nm, wl1, n_core, n_clad, mode)
    neff2 = effective_index(width_nm, height_nm, wl2, n_core, n_clad, mode)
    neff0 = effective_index(width_nm, height_nm, wavelength_nm, n_core, n_clad, mode)
    d2n_dwl2 = (neff1 - 2 * neff0 + neff2) / (dwl_nm**2)
    # D = -(λ/c) * d²n/dλ²  [ps/(nm·km)]
    D = -(wavelength_nm / c_nm_ps) * d2n_dwl2 * 1e12  # convert to ps/(nm·km)
    return float(D)


def single_mode_condition(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
) -> bool:
    """
    Return True if the waveguide supports only the fundamental TE mode.
    Checks that no first-order mode is guided in either dimension.
    """
    _validate_inputs(width_nm, height_nm, wavelength_nm, n_core, n_clad)
    # Step 1: Check vertical slab — is TM10 (1st order) guided?
    n_eff_0y = _solve_slab(height_nm, wavelength_nm, n_core, n_clad, "TE", 0)
    n_eff_1y = _solve_slab(height_nm, wavelength_nm, n_core, n_clad, "TE", 1)
    if n_eff_1y > n_clad:
        return False  # higher-order vertical mode exists

    # Step 2: Check horizontal slab using n_eff_0y as effective core
    if n_eff_0y <= n_clad:
        return False  # fundamental vertical mode not even guided
    n_eff_1x = _solve_slab(width_nm, wavelength_nm, n_eff_0y, n_clad, "TE", 1)
    return n_eff_1x <= n_clad


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_inputs(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
) -> None:
    if width_nm <= 0 or height_nm <= 0:
        raise ValueError(f"Width and height must be positive; got {width_nm}, {height_nm}.")
    if wavelength_nm <= 0:
        raise ValueError(f"Wavelength must be positive; got {wavelength_nm}.")
    if n_core <= n_clad:
        raise ValueError(
            f"n_core ({n_core}) must be greater than n_clad ({n_clad}) for a guided mode."
        )
    if n_clad < 1.0:
        raise ValueError(f"n_clad ({n_clad}) must be ≥ 1.0.")


def _solve_slab(
    thickness_nm: float,
    wavelength_nm: float,
    n_core: float,
    n_clad: float,
    mode: ModeType,
    mode_order: int,
) -> float:
    """
    Solve the eigenvalue equation for a symmetric slab waveguide.

    Returns n_eff ∈ (n_clad, n_core], or n_clad if no guided mode exists
    for the requested order.
    """
    k0 = 2 * np.pi / (wavelength_nm * 1e-9)       # free-space wave-vector [m⁻¹]
    d = thickness_nm * 1e-9                         # thickness [m]
    NA2 = n_core**2 - n_clad**2                     # NA² (always > 0 after validation)

    # V-number — total number of guided modes ~ V/π
    V = k0 * d / 2 * np.sqrt(NA2)

    # Residual function: transcendental equation for the m-th mode
    def _residual(n_eff: float) -> float:
        if n_eff <= n_clad or n_eff >= n_core:
            return 0.0
        kx = k0 * np.sqrt(n_core**2 - n_eff**2)    # transverse k in core
        gamma = k0 * np.sqrt(n_eff**2 - n_clad**2)  # decay in cladding

        if mode == "TE":
            phi_L = np.arctan(gamma / kx)
            phi_R = phi_L  # symmetric
        else:  # TM
            ratio = (n_core / n_clad) ** 2
            phi_L = np.arctan(ratio * gamma / kx)
            phi_R = phi_L

        return kx * d - mode_order * np.pi - phi_L - phi_R

    # Quick cutoff check
    # m-th mode cuts off when V < (m * π/2)
    if V < mode_order * np.pi / 2:
        return float(n_clad)  # mode does not exist

    # Bracket and solve
    eps = 1e-10
    lo = n_clad + eps
    hi = n_core - eps

    try:
        f_lo = _residual(lo)
        f_hi = _residual(hi)
        if f_lo * f_hi > 0:
            # No sign change — mode not guided at this order
            return float(n_clad)
        n_eff = brentq(_residual, lo, hi, xtol=1e-10, rtol=1e-10, maxiter=500)
        return float(n_eff)
    except ValueError:
        logger.debug("brentq failed to converge for slab solve.", exc_info=True)
        return float(n_clad)
