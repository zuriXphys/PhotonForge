"""
materials.py — Refractive index database using Sellmeier equations.

All wavelengths in nanometres (nm).

References
----------
Si:  Salzberg & Villa (1957), Green (2008)
SiO2: Malitson (1965)
SiN: Luke et al. (2015)
InP: Pettit & Turner (1965)
GaAs: Skauli et al. (2003)
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Sellmeier helper
# ---------------------------------------------------------------------------

def _sellmeier(wavelength_nm: float, coeffs: list[tuple[float, float]]) -> float:
    """
    n²(λ) = 1 + Σ  Bᵢ λ² / (λ² − Cᵢ)
    coeffs: list of (B, C) pairs, C in nm².
    """
    lam2 = wavelength_nm**2
    n2 = 1.0 + sum(B * lam2 / (lam2 - C) for B, C in coeffs)
    return float(np.sqrt(max(n2, 1.0)))


# ---------------------------------------------------------------------------
# Material definitions
# ---------------------------------------------------------------------------

class Material:
    """Callable material: n = mat(wavelength_nm)."""

    def __init__(self, name: str, sellmeier_coeffs: list[tuple[float, float]],
                 valid_range_nm: tuple[float, float]):
        self.name = name
        self._coeffs = sellmeier_coeffs
        self.valid_range_nm = valid_range_nm

    def __call__(self, wavelength_nm: float) -> float:
        lo, hi = self.valid_range_nm
        if not (lo <= wavelength_nm <= hi):
            raise ValueError(
                f"{self.name} Sellmeier model valid {lo}–{hi} nm; "
                f"got {wavelength_nm} nm."
            )
        return _sellmeier(wavelength_nm, self._coeffs)

    def __repr__(self) -> str:
        return f"Material('{self.name}', valid={self.valid_range_nm})"


# Crystalline silicon (Salzberg & Villa 1957, adapted — ~1.2–8 µm)
# Sellmeier: n²(λ) = 1 + Σ Bᵢλ²/(λ²−Cᵢ),  λ and √C in nm
Si = Material(
    name="Si",
    sellmeier_coeffs=[
        (10.6684293, 301.502**2),   # C in nm²
        (0.003043475, 35.3**2),
        (1.54133408, 10585.0**2),
    ],
    valid_range_nm=(1200, 8000),
)

# Silicon dioxide / silica (Malitson 1965, 0.21–6.7 µm)
SiO2 = Material(
    name="SiO2",
    sellmeier_coeffs=[
        (0.6961663, (0.0684043 * 1000)**2),
        (0.4079426, (0.1162414 * 1000)**2),
        (0.8974794, (9.896161 * 1000)**2),
    ],
    valid_range_nm=(210, 6700),
)

# Silicon nitride (Luke et al. 2015, 0.31–5.5 µm)
SiN = Material(
    name="SiN",
    sellmeier_coeffs=[
        (3.0249, (0.1353406 * 1000)**2),
        (40314.0, (1239.842 * 1000)**2),
    ],
    valid_range_nm=(310, 5500),
)

# Indium phosphide (Pettit & Turner 1965, 0.95–10 µm)
InP = Material(
    name="InP",
    sellmeier_coeffs=[
        (2.316, (0.6263 * 1000)**2),
        (2.765, (32.935 * 1000)**2),
    ],
    valid_range_nm=(950, 10000),
)

# Gallium arsenide (Skauli et al. 2003, 0.97–17 µm)
GaAs = Material(
    name="GaAs",
    sellmeier_coeffs=[
        (4.372514, (0.4431307 * 1000)**2),
        (9.440, (0.8746453 * 1000)**2),
        (2.35, (36.9166 * 1000)**2),
    ],
    valid_range_nm=(970, 17000),
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MATERIALS: dict[str, Material] = {
    "Si":   Si,
    "SiO2": SiO2,
    "SiN":  SiN,
    "InP":  InP,
    "GaAs": GaAs,
}

# Preset material stacks for common platforms
PLATFORMS: dict[str, dict[str, str]] = {
    "SOI (Si/SiO2)":   {"core": "Si",   "clad": "SiO2"},
    "SiN/SiO2":        {"core": "SiN",  "clad": "SiO2"},
    "InP/Air":         {"core": "InP",  "clad": "SiO2"},
    "GaAs/AlGaAs":     {"core": "GaAs", "clad": "SiO2"},  # SiO2 as approx.
    "Custom":          {"core": "",     "clad": ""},
}
