# PhotonForge v1

**AI-assisted rectangular waveguide analysis platform.**

Computes effective index, confinement factor, group index, and chromatic
dispersion for ridge waveguides using the **Effective Index Method (EIM)**
with real Sellmeier dispersion models. A neural surrogate model provides
fast approximate predictions after training.

---

## Architecture

```
PhotonForge/
├── solver/
│   ├── waveguide.py      # EIM solver — effective index, group index, dispersion
│   ├── mode_solver.py    # 2-D mode field profiles
│   └── materials.py      # Sellmeier dispersion database (Si, SiO2, SiN, InP, GaAs)
├── ml/
│   └── train.py          # Neural surrogate: data gen → normalise → train → save
├── app/
│   └── streamlit_app.py  # Interactive UI
├── tests/
│   └── test_waveguide.py # Physics-correct test suite (pytest)
├── config/
│   └── model/            # Saved model weights + scaler (auto-created by train.py)
└── requirements.txt
```

---

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Run the UI
streamlit run app/streamlit_app.py

# 3. (Optional) Train the ML surrogate
python -m ml.train --samples 8000 --epochs 500

# 4. Run tests
pytest tests/ -v
```

---

## Physics

### Effective Index Method (EIM)

The 2-D rectangular waveguide is decomposed into two 1-D slab problems:

1. **Vertical slab** (height direction) → intermediate effective index `n_eff_y`
2. **Horizontal slab** (width direction, using `n_eff_y` as core index) → final `n_eff`

Each slab eigenvalue is found by numerically solving the transcendental
dispersion equation with `scipy.optimize.brentq`:

```
TE:  kx·d = m·π − arctan(γ/kx) − arctan(γ/kx)
TM:  kx·d = m·π − arctan((nc/ns)²·γ/kx) − arctan((nc/ns)²·γ/kx)

kx  = k0 · sqrt(n_core² − n_eff²)   [transverse wave-vector in core]
γ   = k0 · sqrt(n_eff²  − n_clad²)  [evanescent decay in cladding]
```

### Material dispersion

Refractive indices are computed from Sellmeier equations:

| Material | Platform example | Valid range |
|---|---|---|
| Si | SOI core | 1200–8000 nm |
| SiO2 | SOI/SiN cladding | 210–6700 nm |
| SiN | SiN photonics | 310–5500 nm |
| InP | III-V photonics | 950–10 000 nm |
| GaAs | III-V photonics | 970–17 000 nm |

### Group index and dispersion

```
n_g(λ) = n_eff(λ) − λ · dn_eff/dλ          [central finite difference]
D(λ)   = −(λ/c) · d²n_eff/dλ²              [ps/(nm·km)]
```

---

## ML surrogate

`ml/train.py` generates training data by calling the EIM solver across the
parameter space, trains a 3-layer MLP with early stopping, and saves the
model and input scaler to `config/model/`.

Once trained, the app displays both the EIM result and the ML prediction
side-by-side so you can quantify the surrogate error.

```
python -m ml.train --samples 8000 --epochs 500 --output config/model
```

---

## References

- Okamoto, K. (2006). *Fundamentals of Optical Waveguides* (2nd ed.). Academic Press.
- Saleh, B. & Teich, M. (2019). *Fundamentals of Photonics* (3rd ed.). Wiley.
- Malitson, I. H. (1965). *JOSA* 55(10), 1205–1209. (SiO2 Sellmeier)
- Luke, K. et al. (2015). *Opt. Lett.* 40(21), 4823. (SiN Sellmeier)
- Green, M. A. (2008). *Solar Energy Materials* 92(11), 1305. (Si Sellmeier)
