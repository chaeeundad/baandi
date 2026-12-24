#!/usr/bin/env python3
"""Generate an independent neutral-atom Wigner-Seitz ASA starting potential for BAANDI KKR.

Clean-room textbook implementation (pure Python stdlib, zero external dependencies):
1. Solves the Feynman-Metropolis-Teller (1949) neutral Wigner-Seitz Thomas-Fermi ODE
   in singularity-free coordinate `t = sqrt(r / b)`:
       d(chi)/dt = 2 * t * u,   du/dt = 2 * chi^(3/2),   chi(0) = 1, u(0) = c,
   bisecting `c` to enforce exact Wigner-Seitz neutrality `t_WS^2 * u(t_WS) - chi(t_WS) = 0`.
2. Constructs a smooth cusp-finite neutral electron density `n(r)` on a positive logarithmic
   radial grid `[r_min, R_WS]` (regularized smoothly inside `r_c = 0.05 / Z` so `n(0)` is
   finite and normalized to exact `Z` electrons inside `R_WS`).
3. Evaluates the exact spherical Hartree potential `V_H[n](r)` via spherical Poisson
   quadrature and the unpolarized Vosko-Wilk-Nusair (1980) VWN5 LDA XC potential
   `v_xc(n(r))` in Hartree atomic units:
       V_raw(r) = -Z / r + V_H(r) + v_xc(n(r)),
       V_eff(r) = V_raw(r) - V_raw(R_WS),   v_mtz_ha = 0.0 Ha.
4. Self-checks BAANDI `CommonMuffinTinPotential::from_csv_str` invariants (monotonic grid,
   exact `r[-1] == R_WS`, nuclear cusp `lim_{r->0+} r * V(r) == -Z` within `1e-3 Ha*Bohr`,
   `r * V == r_times_v` consistency, exact neutrality) BEFORE writing outputs and emits a
   SHA-256 provenance receipt explicitly tagged
   `independent_baandi_atomic_start`.

NEVER pads or extrapolates stock external `*_mt_v` files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROVENANCE_TAG = "independent_baandi_atomic_start"
MODEL_NAME = "neutral_ws_thomas_fermi_vwn5_spherical_asa"
SCHEMA_VERSION = 1

# Match BAANDI `crates/dft-physics/src/kkr/scattering.rs` & `vwn.rs` constants exactly.
DEFAULT_NUCLEAR_CUSP_TOL_HA_BOHR = 1e-3
R_MT_MATCH_TOL_BOHR = 1e-9
VWN5_A_HA = 0.0310907
VWN5_X0 = -0.10498
VWN5_B = 3.72744
VWN5_C = 12.9352
VWN_ZERO_DENSITY_CUTOFF = 1e-30

# Universal Thomas-Fermi length-scale constant: (1/4) * (9*pi^2 / 2)^(1/3) in Bohr.
TF_B_CONST = 0.25 * ((9.0 * math.pi * math.pi) / 2.0) ** (1.0 / 3.0)

ELEMENT_SYMBOLS: Tuple[str, ...] = (
    "",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def element_symbol_for_z(z_atom: float) -> str:
    z_int = int(round(z_atom))
    if abs(z_atom - z_int) > 1e-9 or z_int < 1 or z_int >= len(ELEMENT_SYMBOLS):
        raise ValueError(f"z_atom must be an integer in 1..{len(ELEMENT_SYMBOLS)-1}, got {z_atom}")
    return ELEMENT_SYMBOLS[z_int]


def _integrate_tf_rk4(
    c_slope: float, t_max: float, n_steps: int
) -> Tuple[int, List[float], List[float], List[float]]:
    """Integrate d(chi)/dt = 2*t*u, du/dt = 2*chi^(3/2) on [0, t_max].

    Returns (status, t_grid, chi_grid, u_grid):
      status == -1: chi dropped <= 0 before t_max (c_slope too negative)
      status == +1: chi blew up > 1e6 before t_max (c_slope too positive)
      status ==  0: integrated cleanly to t_max with finite 0 < chi <= 1e6
    """
    chi_cap = 1e6
    dt = t_max / float(n_steps)
    t_grid = [0.0] * (n_steps + 1)
    chi_grid = [0.0] * (n_steps + 1)
    u_grid = [0.0] * (n_steps + 1)
    t = 0.0
    chi = 1.0
    u = c_slope
    t_grid[0] = t
    chi_grid[0] = chi
    u_grid[0] = u

    for i in range(n_steps):
        if chi <= 0.0:
            return -1, [], [], []
        if chi > chi_cap or not math.isfinite(chi) or not math.isfinite(u):
            return 1, [], [], []
        k1_chi = 2.0 * t * u
        k1_u = 2.0 * (chi ** 1.5)

        t2 = t + 0.5 * dt
        chi2 = chi + 0.5 * dt * k1_chi
        u2 = u + 0.5 * dt * k1_u
        if chi2 <= 0.0:
            return -1, [], [], []
        if chi2 > chi_cap:
            return 1, [], [], []
        k2_chi = 2.0 * t2 * u2
        k2_u = 2.0 * (chi2 ** 1.5)

        chi3 = chi + 0.5 * dt * k2_chi
        u3 = u + 0.5 * dt * k2_u
        if chi3 <= 0.0:
            return -1, [], [], []
        if chi3 > chi_cap:
            return 1, [], [], []
        k3_chi = 2.0 * t2 * u3
        k3_u = 2.0 * (chi3 ** 1.5)

        t4 = t + dt
        chi4 = chi + dt * k3_chi
        u4 = u + dt * k3_u
        if chi4 <= 0.0:
            return -1, [], [], []
        if chi4 > chi_cap:
            return 1, [], [], []
        k4_chi = 2.0 * t4 * u4
        k4_u = 2.0 * (chi4 ** 1.5)

        t = t4
        chi += (dt / 6.0) * (k1_chi + 2.0 * k2_chi + 2.0 * k3_chi + k4_chi)
        u += (dt / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
        if chi <= 0.0:
            return -1, [], [], []
        if chi > chi_cap or not math.isfinite(chi) or not math.isfinite(u):
            return 1, [], [], []

        t_grid[i + 1] = t
        chi_grid[i + 1] = chi
        u_grid[i + 1] = u

    return 0, t_grid, chi_grid, u_grid


def solve_neutral_ws_thomas_fermi(
    z_atom: float, r_ws_bohr: float, n_ode_steps: int = 2000
) -> Tuple[float, float, float, float, List[float], List[float]]:
    """Solve the neutral Wigner-Seitz Thomas-Fermi ODE on [0, R_WS].

    Returns (b_scale, c_slope, chi_ws, neutrality_residual, t_grid, chi_grid).
    """
    b_scale = TF_B_CONST / (z_atom ** (1.0 / 3.0))
    x_ws = r_ws_bohr / b_scale
    t_ws = math.sqrt(x_ws)

    # Free-atom Baker slope is ~ -1.588071022611375; neutral WS sphere has c > c_free.
    # status == -1 (chi <= 0) => f < 0; status == +1 (blowup) => f > 0.
    c_lo = -1.60
    c_hi = 0.0
    while True:
        st_hi, _, chi_hi, u_hi = _integrate_tf_rk4(c_hi, t_ws, n_ode_steps)
        if st_hi == 1 or (st_hi == 0 and (t_ws * t_ws * u_hi[-1] - chi_hi[-1]) > 0.0):
            break
        c_hi += 1.0
        if c_hi > 1e4:
            raise RuntimeError("failed to bracket upper Thomas-Fermi slope")

    while True:
        st_lo, _, chi_lo, u_lo = _integrate_tf_rk4(c_lo, t_ws, n_ode_steps)
        if st_lo == -1 or (st_lo == 0 and (t_ws * t_ws * u_lo[-1] - chi_lo[-1]) < 0.0):
            break
        c_lo -= 1.0
        if c_lo < -1e4:
            raise RuntimeError("failed to bracket lower Thomas-Fermi slope")

    for _ in range(90):
        c_mid = 0.5 * (c_lo + c_hi)
        st_m, _, chi_m, u_m = _integrate_tf_rk4(c_mid, t_ws, n_ode_steps)
        if st_m == -1:
            c_lo = c_mid
        elif st_m == 1:
            c_hi = c_mid
        else:
            f_m = t_ws * t_ws * u_m[-1] - chi_m[-1]
            if f_m < 0.0:
                c_lo = c_mid
            else:
                c_hi = c_mid
        if abs(c_hi - c_lo) <= 1e-15 * (1.0 + abs(c_mid)):
            break

    c_star = 0.5 * (c_lo + c_hi)
    st_f, t_f, chi_f, u_f = _integrate_tf_rk4(c_star, t_ws, n_ode_steps)
    if st_f != 0:
        st_f, t_f, chi_f, u_f = _integrate_tf_rk4(c_hi, t_ws, n_ode_steps)
        c_star = c_hi
    if st_f != 0:
        raise RuntimeError("Thomas-Fermi neutral WS solution failed to converge cleanly")

    residual = abs(t_ws * t_ws * u_f[-1] - chi_f[-1])
    return b_scale, c_star, chi_f[-1], residual, t_f, chi_f


def _interp_uniform_grid(t_grid: List[float], y_grid: List[float], t_val: float) -> float:
    """Cubic/linear interpolation on uniform grid t_grid[0..N]."""
    n = len(t_grid) - 1
    if t_val <= t_grid[0]:
        return y_grid[0]
    if t_val >= t_grid[n]:
        return y_grid[n]
    dt = t_grid[n] / float(n)
    pos = t_val / dt
    idx = int(pos)
    if idx >= n:
        return y_grid[n]
    # 4-point Lagrange interpolation on uniform nodes {0, 1, 2, 3} for O(dt^4) smoothness.
    i0 = max(0, min(idx - 1, n - 3))
    s = (t_val - t_grid[i0]) / dt
    y0, y1, y2, y3 = y_grid[i0], y_grid[i0 + 1], y_grid[i0 + 2], y_grid[i0 + 3]
    w0 = (s - 1.0) * (s - 2.0) * (s - 3.0) / (-6.0)
    w1 = s * (s - 2.0) * (s - 3.0) / 2.0
    w2 = s * (s - 1.0) * (s - 3.0) / (-2.0)
    w3 = s * (s - 1.0) * (s - 2.0) / 6.0
    return w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3


def vwn5_v_xc_ha(n_bohr3: float) -> float:
    """Exact unpolarized Vosko-Wilk-Nusair (1980) VWN5 LDA XC potential in Hartree."""
    if n_bohr3 <= VWN_ZERO_DENSITY_CUTOFF:
        return 0.0
    # Slater exchange: v_x = -(3/pi * n)^(1/3)
    v_x = -((3.0 * n_bohr3 / math.pi) ** (1.0 / 3.0))

    r_s = (3.0 / (4.0 * math.pi * n_bohr3)) ** (1.0 / 3.0)
    x = math.sqrt(r_s)
    a = VWN5_A_HA
    x0 = VWN5_X0
    b = VWN5_B
    c = VWN5_C

    big_x = x * x + b * x + c
    big_x0 = x0 * x0 + b * x0 + c
    q = math.sqrt(4.0 * c - b * b)
    atan_term = math.atan(q / (2.0 * x + b))

    eps_c = a * (
        math.log((x * x) / big_x)
        + (2.0 * b / q) * atan_term
        - (b * x0 / big_x0)
        * (
            math.log(((x - x0) ** 2) / big_x)
            + (2.0 * (b + 2.0 * x0) / q) * atan_term
        )
    )
    v_c = eps_c - (a / 3.0) * (c * (x - x0) - b * x0 * x) / ((x - x0) * big_x)
    return v_x + v_c


def integrate_spherical_density_log_grid(r_bohr: List[float], n_r: List[float]) -> float:
    """Integrate int_0^{R_WS} 4 * pi * r^2 * n(r) dr on a positive log radial grid."""
    n = len(r_bohr)
    # Analytic origin tail assuming finite cusp-regular density n(0) ~ n(r_0):
    # int_0^{r_0} 4*pi*r^2*n(r) dr ~= (4*pi/3) * r_0^3 * n_0.
    total = (4.0 * math.pi / 3.0) * (r_bohr[0] ** 3) * n_r[0]
    # Transform r dr -> r^2 dx (x = ln r): int 4*pi*r^3*n(r) dx via trapezoid in x.
    for i in range(n - 1):
        dx = math.log(r_bohr[i + 1] / r_bohr[i])
        f0 = 4.0 * math.pi * (r_bohr[i] ** 3) * n_r[i]
        f1 = 4.0 * math.pi * (r_bohr[i + 1] ** 3) * n_r[i + 1]
        total += 0.5 * dx * (f0 + f1)
    return total


def compute_spherical_hartree_log_grid(r_bohr: List[float], n_r: List[float]) -> Tuple[List[float], float]:
    """Compute spherical Hartree potential V_H(r) = Q_in(r)/r + U_out(r) in Hartree."""
    n = len(r_bohr)
    q_in = [0.0] * n
    q_in[0] = (4.0 * math.pi / 3.0) * (r_bohr[0] ** 3) * n_r[0]
    for i in range(n - 1):
        dx = math.log(r_bohr[i + 1] / r_bohr[i])
        f0 = 4.0 * math.pi * (r_bohr[i] ** 3) * n_r[i]
        f1 = 4.0 * math.pi * (r_bohr[i + 1] ** 3) * n_r[i + 1]
        q_in[i + 1] = q_in[i] + 0.5 * dx * (f0 + f1)

    # U_out(r) = int_r^{R_WS} 4*pi*s*n(s) ds = int_{ln r}^{ln R_WS} 4*pi*s^2*n(s) dx.
    u_out = [0.0] * n
    for i in range(n - 2, -1, -1):
        dx = math.log(r_bohr[i + 1] / r_bohr[i])
        g0 = 4.0 * math.pi * (r_bohr[i] ** 2) * n_r[i]
        g1 = 4.0 * math.pi * (r_bohr[i + 1] ** 2) * n_r[i + 1]
        u_out[i] = u_out[i + 1] + 0.5 * dx * (g0 + g1)

    v_h = [q_in[i] / r_bohr[i] + u_out[i] for i in range(n)]
    return v_h, q_in[-1]


def build_log_radial_grid(r_min_bohr: float, r_ws_bohr: float, n_points: int) -> List[float]:
    if not (math.isfinite(r_min_bohr) and math.isfinite(r_ws_bohr)):
        raise ValueError("r_min_bohr and r_ws_bohr must be finite")
    if r_min_bohr <= 0.0 or r_ws_bohr <= r_min_bohr:
        raise ValueError(f"require 0 < r_min_bohr < r_ws_bohr, got [{r_min_bohr}, {r_ws_bohr}]")
    if n_points < 16:
        raise ValueError(f"n_points must be >= 16, got {n_points}")

    x_start = math.log(r_min_bohr)
    x_end = math.log(r_ws_bohr)
    h = (x_end - x_start) / float(n_points - 1)
    r_grid = [math.exp(x_start + i * h) for i in range(n_points)]
    r_grid[0] = r_min_bohr
    r_grid[-1] = r_ws_bohr
    return r_grid


def generate_atomic_start_potential(
    z_atom: float,
    r_ws_bohr: float,
    r_min_bohr: float = 1e-5,
    n_points: int = 501,
    core_electrons: Optional[float] = None,
) -> Tuple[str, Optional[str], Dict[str, object]]:
    """Generate BAANDI native `# unit=hartree` potential CSV, optional core seed CSV, and receipt."""
    symbol = element_symbol_for_z(z_atom)
    r_bohr = build_log_radial_grid(r_min_bohr, r_ws_bohr, n_points)

    b_scale, c_slope, chi_ws, tf_res, t_ode, chi_ode = solve_neutral_ws_thomas_fermi(
        z_atom, r_ws_bohr
    )

    # Smooth cusp-regularized TF density: r_reg = sqrt(r^2 + r_c^2), r_c = 0.05 / Z.
    # Keeps n(0) physically finite (eliminating unphysical r^(-3/2) XC singularity) while
    # preserving neutral Wigner-Seitz TF screening across the entire sphere.
    r_c = 0.05 / z_atom
    pref_tf = z_atom / (4.0 * math.pi * (b_scale ** 3))
    n_raw: List[float] = []
    for r in r_bohr:
        r_reg = math.hypot(r, r_c)
        x_reg = min(r_reg / b_scale, r_ws_bohr / b_scale)
        t_reg = math.sqrt(x_reg)
        chi_val = max(_interp_uniform_grid(t_ode, chi_ode, t_reg), 1e-30)
        n_raw.append(pref_tf * ((chi_val / x_reg) ** 1.5))

    q_raw = integrate_spherical_density_log_grid(r_bohr, n_raw)
    if not math.isfinite(q_raw) or q_raw <= 0.0:
        raise RuntimeError(f"invalid raw integrated electron count: {q_raw}")
    scale = z_atom / q_raw
    n_tot = [v * scale for v in n_raw]

    v_h, q_int = compute_spherical_hartree_log_grid(r_bohr, n_tot)
    neutrality_error = abs(q_int - z_atom)
    if neutrality_error > 1e-10 * (1.0 + z_atom):
        raise RuntimeError(f"neutrality self-check failed: |{q_int} - {z_atom}| = {neutrality_error}")

    v_raw = [-(z_atom / r_bohr[i]) + v_h[i] + vwn5_v_xc_ha(n_tot[i]) for i in range(n_points)]
    v_raw_r_ws = v_raw[-1]
    v_eff = [v - v_raw_r_ws for v in v_raw]
    # Exact 0.0 at R_WS boundary (ASA gauge v_mtz_ha = 0.0).
    v_eff[-1] = 0.0
    rv_eff = [r_bohr[i] * v_eff[i] for i in range(n_points)]

    # Self-check BAANDI `CommonMuffinTinPotential::from_csv_str` invariants fail-closed.
    for i in range(n_points):
        if i > 0 and r_bohr[i] <= r_bohr[i - 1]:
            raise RuntimeError(f"radial grid not strictly increasing at index {i}")
        if not (math.isfinite(v_eff[i]) and math.isfinite(rv_eff[i])):
            raise RuntimeError(f"non-finite potential at index {i}")
        if abs(r_bohr[i] * v_eff[i] - rv_eff[i]) > 1e-8 * (abs(rv_eff[i]) + 1.0):
            raise RuntimeError(f"r * V != r_times_v at index {i}")

    if abs(r_bohr[-1] - r_ws_bohr) > R_MT_MATCH_TOL_BOHR * max(1.0, r_ws_bohr):
        raise RuntimeError("outermost grid point does not match r_ws_bohr")

    f0 = r_bohr[0] * v_eff[0]
    f1 = r_bohr[1] * v_eff[1]
    measured_cusp = (r_bohr[1] * f0 - r_bohr[0] * f1) / (r_bohr[1] - r_bohr[0])
    cusp_error = abs(measured_cusp + z_atom)
    if cusp_error > DEFAULT_NUCLEAR_CUSP_TOL_HA_BOHR:
        raise RuntimeError(
            f"nuclear cusp check failed: measured={measured_cusp:.6f} vs -Z={-z_atom:.6f} "
            f"(err={cusp_error:.3e} > tol={DEFAULT_NUCLEAR_CUSP_TOL_HA_BOHR:.1e})"
        )

    pot_lines = [
        "# unit=hartree",
        f"# provenance={PROVENANCE_TAG}",
        f"# model={MODEL_NAME}",
        f"# symbol={symbol}",
        f"# z_atom={z_atom:.17e}",
        f"# r_mt_bohr={r_ws_bohr:.17e}",
        "# v_mtz_ha=0.00000000000000000e+00",
        "r_bohr,v_total_ha,r_times_v_ha",
    ]
    for i in range(n_points):
        pot_lines.append(f"{r_bohr[i]:.17e},{v_eff[i]:.17e},{rv_eff[i]:.17e}")
    pot_csv = "\n".join(pot_lines) + "\n"
    pot_sha256 = sha256_bytes(pot_csv.encode("utf-8"))

    core_csv: Optional[str] = None
    core_sha256: Optional[str] = None
    core_integrated: Optional[float] = None
    if core_electrons is not None:
        if not math.isfinite(core_electrons) or core_electrons < 0.0 or core_electrons > z_atom:
            raise ValueError(
                f"core_electrons must be finite in [0, Z={z_atom}], got {core_electrons}"
            )
        if core_electrons == 0.0:
            n_core = [0.0] * n_points
            core_integrated = 0.0
        else:
            # Compact smooth positive core density seed strictly inside R_WS (replaced on
            # iteration 1 when running BAANDI `core_mode = "dirac_live"`).
            decay_alpha = max(3.0, 12.0 / r_ws_bohr)
            raw_core = [
                n_tot[i] * math.exp(-decay_alpha * r_bohr[i]) * (1.0 - (r_bohr[i] / r_ws_bohr) ** 4)
                for i in range(n_points)
            ]
            raw_core[-1] = 0.0
            q_core_raw = integrate_spherical_density_log_grid(r_bohr, raw_core)
            if q_core_raw <= 0.0:
                raise RuntimeError("failed to normalize compact core density seed")
            c_scale = core_electrons / q_core_raw
            n_core = [max(0.0, v * c_scale) for v in raw_core]
            core_integrated = integrate_spherical_density_log_grid(r_bohr, n_core)

        core_lines = [
            f"# provenance={PROVENANCE_TAG}",
            f"# symbol={symbol}",
            f"# z_atom={z_atom:.17e}",
            f"# r_ws_bohr={r_ws_bohr:.17e}",
            f"# core_electrons_seed={core_electrons:.17e}",
            "# note=initial_seed_only_replaced_on_step_1_by_dirac_live",
            "r_bohr,n_core",
        ]
        for i in range(n_points):
            core_lines.append(f"{r_bohr[i]:.17e},{n_core[i]:.17e}")
        core_csv = "\n".join(core_lines) + "\n"
        core_sha256 = sha256_bytes(core_csv.encode("utf-8"))

    receipt: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "provenance_tag": PROVENANCE_TAG,
        "model": MODEL_NAME,
        "symbol": symbol,
        "z_atom": z_atom,
        "r_ws_bohr": r_ws_bohr,
        "r_min_bohr": r_min_bohr,
        "n_points": n_points,
        "v_mtz_ha": 0.0,
        "v_raw_r_ws_ha": v_raw_r_ws,
        "v_eff_r_ws_ha": v_eff[-1],
        "tf_length_scale_b_bohr": b_scale,
        "tf_initial_slope_c": c_slope,
        "tf_chi_r_ws": chi_ws,
        "tf_neutrality_residual": tf_res,
        "integrated_electrons": q_int,
        "neutrality_error": neutrality_error,
        "measured_cusp_ha_bohr": measured_cusp,
        "cusp_error_ha_bohr": cusp_error,
        "potential_csv_sha256": pot_sha256,
        "core_electrons_seed": core_electrons,
        "core_integrated_electrons": core_integrated,
        "core_density_csv_sha256": core_sha256,
        "common_muffin_tin_checks_passed": True,
    }
    return pot_csv, core_csv, receipt


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def r_ws_from_fcc_a_bohr(a_bohr: float) -> float:
    """Exact ASA Wigner-Seitz radius for primitive fcc (1 atom/cell, Omega = a^3 / 4)."""
    if not math.isfinite(a_bohr) or a_bohr <= 0.0:
        raise ValueError(f"fcc lattice parameter a_bohr must be finite and > 0, got {a_bohr}")
    omega = (a_bohr ** 3) / 4.0
    return ((3.0 * omega) / (4.0 * math.pi)) ** (1.0 / 3.0)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate independent neutral-WS Thomas-Fermi+VWN5 ASA starting potential CSV for BAANDI KKR."
    )
    p.add_argument("--z-atom", type=float, required=True, help="Atomic number Z (integer in 1..118).")
    rad = p.add_mutually_exclusive_group(required=True)
    rad.add_argument("--r-ws-bohr", type=float, default=None, help="Target ASA Wigner-Seitz radius R_WS in Bohr.")
    rad.add_argument("--fcc-a-bohr", type=float, default=None, help="Primitive fcc lattice constant a in Bohr (computes exact R_WS = (3*(a^3/4)/(4*pi))^(1/3)).")
    p.add_argument("--r-min-bohr", type=float, default=1e-5, help="Innermost positive radial grid point in Bohr (default 1e-5).")
    p.add_argument("--n-points", type=int, default=501, help="Number of positive log radial grid points (default 501).")
    p.add_argument("--output-csv", type=Path, required=True, help="Output path for BAANDI `# unit=hartree` potential CSV.")
    p.add_argument("--core-electrons", type=float, default=None, help="Optional core electron count for matching `r_bohr,n_core` seed CSV.")
    p.add_argument("--core-density-out", type=Path, default=None, help="Optional output path for matching `r_bohr,n_core` seed CSV.")
    p.add_argument("--receipt-out", type=Path, default=None, help="Optional output path for SHA-256 JSON provenance receipt.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if (args.core_electrons is None) != (args.core_density_out is None):
        print(
            "error: --core-electrons and --core-density-out must be supplied together",
            file=sys.stderr,
        )
        return 2

    try:
        r_ws_bohr = (
            r_ws_from_fcc_a_bohr(args.fcc_a_bohr)
            if args.fcc_a_bohr is not None
            else args.r_ws_bohr
        )
        pot_csv, core_csv, receipt = generate_atomic_start_potential(
            z_atom=args.z_atom,
            r_ws_bohr=r_ws_bohr,
            r_min_bohr=args.r_min_bohr,
            n_points=args.n_points,
            core_electrons=args.core_electrons,
        )
        if args.fcc_a_bohr is not None:
            receipt["fcc_a_bohr"] = args.fcc_a_bohr
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    atomic_write_text(args.output_csv, pot_csv)
    receipt["potential_csv_path"] = str(args.output_csv)
    if args.core_density_out is not None and core_csv is not None:
        atomic_write_text(args.core_density_out, core_csv)
        receipt["core_density_csv_path"] = str(args.core_density_out)

    receipt_json = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    if args.receipt_out is not None:
        atomic_write_text(args.receipt_out, receipt_json)
    else:
        sys.stdout.write(receipt_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
