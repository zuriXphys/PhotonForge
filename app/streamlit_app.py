"""
streamlit_app.py — PhotonForge v1 UI

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import os
# Make sure the project root is on the path regardless of working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import logging

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from solver.materials import MATERIALS, PLATFORMS
from solver.mode_solver import mode_field_2d, mode_field_widths
from solver.waveguide import (
    confinement_factor,
    dispersion_ps_nm_km,
    effective_index,
    group_index,
    single_mode_condition,
)

logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PhotonForge",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .metric-card {
      background: #1a1a2e;
      border: 1px solid #16213e;
      border-radius: 8px;
      padding: 12px 16px;
  }
  .stMetric label { font-size: 0.75rem; color: #8892b0; }
  .stMetric [data-testid="stMetricValue"] { font-size: 1.4rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar — Parameters
# ---------------------------------------------------------------------------

st.sidebar.title("🔬 PhotonForge")
st.sidebar.caption("Rectangular waveguide analysis")

# ── Material platform ───────────────────────────────────────────────────────
platform_name = st.sidebar.selectbox("Platform", list(PLATFORMS.keys()))
platform = PLATFORMS[platform_name]

if platform_name == "Custom":
    material_names = list(MATERIALS.keys())
    core_mat_name  = st.sidebar.selectbox("Core material",  material_names, index=0)
    clad_mat_name  = st.sidebar.selectbox("Clad material",  material_names, index=1)
else:
    core_mat_name = platform["core"]
    clad_mat_name = platform["clad"]
    st.sidebar.info(f"Core: **{core_mat_name}**  |  Clad: **{clad_mat_name}**")

# ── Geometry ────────────────────────────────────────────────────────────────
st.sidebar.subheader("Geometry")
width_nm  = st.sidebar.slider("Width  (nm)",  100, 2000, 500, step=10)
height_nm = st.sidebar.slider("Height (nm)",  100, 1000, 220, step=5)
wl_nm     = st.sidebar.slider("Wavelength (nm)", 1200, 1700, 1550, step=5)

# ── Mode ────────────────────────────────────────────────────────────────────
st.sidebar.subheader("Mode")
mode_sel = st.sidebar.radio("Polarisation", ["TE", "TM"], horizontal=True)

# ── ML surrogate ────────────────────────────────────────────────────────────
st.sidebar.divider()
use_ml = st.sidebar.toggle("⚡ Use ML surrogate (fast mode)", value=False)

# ── Dispersion sweep ────────────────────────────────────────────────────────
st.sidebar.subheader("Dispersion sweep")
wl_start = st.sidebar.number_input("λ start (nm)", 1200, 1600, 1300)
wl_stop  = st.sidebar.number_input("λ stop  (nm)", 1300, 1700, 1650)
wl_pts   = st.sidebar.slider("Points", 20, 200, 80)

# ---------------------------------------------------------------------------
# Resolve refractive indices
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_indices(core_name: str, clad_name: str, wavelength_nm: float):
    try:
        n_core = MATERIALS[core_name](wavelength_nm)
        n_clad = MATERIALS[clad_name](wavelength_nm)
        return n_core, n_clad, None
    except (ValueError, KeyError) as exc:
        return None, None, str(exc)

n_core, n_clad, mat_err = get_indices(core_mat_name, clad_mat_name, wl_nm)

if mat_err:
    st.error(f"Material error: {mat_err}")
    st.stop()

# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def compute_all(w, h, wl, nc, ns, mode, _use_ml):
    results = {}

    # ML fast mode
    if _use_ml:
        try:
            from ml.train import predict
            ml_pred = predict(w, h, wl)
            results["ml_neff"] = ml_pred
        except Exception:
            results["ml_neff"] = None

    try:
        results["neff"]     = effective_index(w, h, wl, nc, ns, mode)
        results["gamma"]    = confinement_factor(w, h, wl, nc, ns, mode)
        results["ng"]       = group_index(w, h, wl, nc, ns, mode)
        results["D"]        = dispersion_ps_nm_km(w, h, wl, nc, ns, mode)
        results["smc"]      = single_mode_condition(w, h, wl, nc, ns)
        results["mfw"]      = mode_field_widths(w, h, wl, nc, ns, mode)
        results["error"]    = None
    except Exception as exc:
        results["error"] = str(exc)

    return results

res = compute_all(width_nm, height_nm, wl_nm, n_core, n_clad, mode_sel, use_ml)

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

st.title("PhotonForge — Waveguide Analyser")

if res["error"]:
    st.error(f"Solver error: {res['error']}")
    st.stop()

# ── Key metrics ─────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Effective Index n_eff", f"{res['neff']:.5f}")
with col2:
    st.metric("Confinement Γ", f"{res['gamma']:.4f}")
with col3:
    st.metric("Group Index n_g", f"{res['ng']:.5f}")
with col4:
    st.metric("Dispersion D", f"{res['D']:.2f} ps/nm·km")
with col5:
    smc_label = "✅ Single-mode" if res["smc"] else "⚠️ Multi-mode"
    st.metric("Mode condition", smc_label)

if use_ml and res.get("ml_neff") is not None:
    st.info(
        f"⚡ ML surrogate n_eff = **{res['ml_neff']:.5f}**  "
        f"(EIM = {res['neff']:.5f},  Δ = {abs(res['ml_neff'] - res['neff']):.5f})"
    )
elif use_ml:
    st.warning("ML model not found. Run `python -m ml.train` first.")

mfw = res["mfw"]
st.caption(
    f"Mode field widths (1/e²):  "
    f"MFW-x = {mfw['mfw_x_nm']:.1f} nm  |  MFW-y = {mfw['mfw_y_nm']:.1f} nm  |  "
    f"n_core = {n_core:.4f}  |  n_clad = {n_clad:.4f}"
)

st.divider()

# ── Two-column layout: mode field + dispersion ───────────────────────────────
left, right = st.columns([1, 1])

# ── Mode field plot ──────────────────────────────────────────────────────────
with left:
    st.subheader("Mode field |E|²")

    @st.cache_data(show_spinner=False)
    def get_mode_field(w, h, wl, nc, ns, mode):
        try:
            return mode_field_2d(w, h, wl, nc, ns, mode, nx=200, ny=200)
        except Exception as e:
            return None, None, None

    x_nm, y_nm, E2 = get_mode_field(width_nm, height_nm, wl_nm, n_core, n_clad, mode_sel)

    if E2 is not None:
        fig_mode = go.Figure(go.Heatmap(
            x=x_nm, y=y_nm, z=E2,
            colorscale="Inferno",
            showscale=True,
            colorbar=dict(title="|E|²", tickfont=dict(size=10)),
        ))
        # Waveguide outline
        hw, hh = width_nm / 2, height_nm / 2
        fig_mode.add_shape(
            type="rect", x0=-hw, x1=hw, y0=-hh, y1=hh,
            line=dict(color="cyan", width=1.5, dash="dash"),
        )
        fig_mode.update_layout(
            xaxis_title="x (nm)", yaxis_title="y (nm)",
            margin=dict(l=0, r=0, t=10, b=0),
            height=380,
            plot_bgcolor="#0d1117",
            paper_bgcolor="#0d1117",
            font=dict(color="#c9d1d9"),
        )
        st.plotly_chart(fig_mode, use_container_width=True)
        st.caption("Dashed cyan = waveguide boundary")
    else:
        st.warning("Mode field could not be computed.")

# ── Dispersion curves ────────────────────────────────────────────────────────
with right:
    st.subheader("Dispersion sweep")

    @st.cache_data(show_spinner=False)
    def sweep_dispersion(w, h, wl_start, wl_stop, pts, nc_name, ns_name, mode):
        wls = np.linspace(wl_start, wl_stop, pts)
        neffs, ngs, Ds = [], [], []
        for wl in wls:
            nc, ns, err = get_indices(nc_name, ns_name, wl)
            if err or nc is None:
                neffs.append(None); ngs.append(None); Ds.append(None)
                continue
            try:
                neffs.append(effective_index(w, h, wl, nc, ns, mode))
                ngs.append(group_index(w, h, wl, nc, ns, mode))
                Ds.append(dispersion_ps_nm_km(w, h, wl, nc, ns, mode))
            except Exception:
                neffs.append(None); ngs.append(None); Ds.append(None)
        return wls, neffs, ngs, Ds

    wls, neffs, ngs, Ds = sweep_dispersion(
        width_nm, height_nm, wl_start, wl_stop, wl_pts,
        core_mat_name, clad_mat_name, mode_sel,
    )

    tab1, tab2, tab3 = st.tabs(["n_eff(λ)", "n_g(λ)", "D(λ)"])

    def _line_fig(wls, ys, ylabel, color, zeroline=False):
        valid = [(w, y) for w, y in zip(wls, ys) if y is not None]
        if not valid:
            return None
        xs, yvs = zip(*valid)
        fig = go.Figure(go.Scatter(
            x=xs, y=yvs, mode="lines",
            line=dict(color=color, width=2),
        ))
        fig.add_vline(x=wl_nm, line=dict(color="white", dash="dot", width=1))
        if zeroline:
            fig.add_hline(y=0, line=dict(color="red", dash="dash", width=1))
        fig.update_layout(
            xaxis_title="Wavelength (nm)", yaxis_title=ylabel,
            margin=dict(l=0, r=0, t=10, b=0), height=310,
            plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
            font=dict(color="#c9d1d9"),
        )
        return fig

    with tab1:
        f = _line_fig(wls, neffs, "n_eff", "#58a6ff")
        st.plotly_chart(f, use_container_width=True) if f else st.warning("No data.")

    with tab2:
        f = _line_fig(wls, ngs, "n_g", "#3fb950")
        st.plotly_chart(f, use_container_width=True) if f else st.warning("No data.")

    with tab3:
        f = _line_fig(wls, Ds, "D (ps/nm·km)", "#f78166", zeroline=True)
        if f:
            st.plotly_chart(f, use_container_width=True)
            st.caption("Red dashed = zero dispersion wavelength (ZDW)")
        else:
            st.warning("No data.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    "PhotonForge v1 · Effective Index Method (EIM) · "
    "Sellmeier dispersion · "
    "[GitHub](https://github.com) · Built with Streamlit"
)
