//! Atomic-unit <-> SI/spectroscopic conversions and IUPAC atomic masses for
//! native molecular dynamics and lattice dynamics (phonons).
//!
//! Internal BAANDI dynamics and force-constant calculations use Hartree atomic
//! units (`Bohr`, `Hartree`, `m_e = 1`, `hbar = 1`):
//! - Energy: Hartree (`E_h`)
//! - Length: Bohr (`a_0`)
//! - Mass: electron mass (`m_e`), converted from unified atomic mass units (`u`)
//! - Time: `t_au = hbar / E_h`
//! - Velocity: `a_0 / t_au`
//! - Force: `E_h / a_0`
//! - Force constant: `E_h / a_0^2`
//! - Dynamical-matrix eigenvalue `lambda = omega^2`: `t_au^-2 = (E_h / hbar)^2`
//!
//! All physical constants follow CODATA 2018/2022 SI definitions consistent
//! with `BOHR_IN_ANGSTROM` and `HARTREE_IN_EV`.

use crate::{BOHR_IN_ANGSTROM, HARTREE_IN_EV};
use std::f64::consts::PI;

/// Exact SI speed of light in cm/s (2019 SI redefinition).
pub const SPEED_OF_LIGHT_CM_PER_S: f64 = 2.997_924_58e10;

/// Exact SI Planck constant `h` in J*s (2019 SI redefinition).
pub const PLANCK_H_J_S: f64 = 6.626_070_15e-34;

/// Exact SI reduced Planck constant `hbar = h / (2 pi)` in J*s.
pub const HBAR_J_S: f64 = PLANCK_H_J_S / (2.0 * PI);

/// Exact SI elementary charge `e` in C (2019 SI redefinition).
pub const ELEMENTARY_CHARGE_C: f64 = 1.602_176_634e-19;

/// Exact SI Boltzmann constant `k_B` in J/K (2019 SI redefinition).
pub const BOLTZMANN_J_PER_K: f64 = 1.380_649e-23;

/// Hartree energy in Joules, derived from `HARTREE_IN_EV` and exact `e`.
pub const HARTREE_IN_J: f64 = HARTREE_IN_EV * ELEMENTARY_CHARGE_C;

/// One Hartree atomic time unit `hbar / E_h` in seconds (~2.4188843265857e-17 s).
pub const ATOMIC_TIME_S: f64 = HBAR_J_S / HARTREE_IN_J;

/// One Hartree atomic time unit `hbar / E_h` in femtoseconds (~0.024188843265857 fs).
pub const ATOMIC_TIME_FS: f64 = ATOMIC_TIME_S * 1.0e15;

/// Unified atomic mass unit `u` (Da) in electron masses `m_e` (CODATA 2018/2022).
pub const AMU_IN_ELECTRON_MASS: f64 = 1_822.888_486_209;

/// Boltzmann constant in Hartree per Kelvin (`k_B / E_h`).
pub const KB_HA_PER_K: f64 = BOLTZMANN_J_PER_K / HARTREE_IN_J;

/// Angular frequency `1 a.u.` (`E_h / hbar`) expressed as ordinary frequency `nu = omega / (2 pi)` in THz.
pub const AU_ANGULAR_FREQ_IN_THZ: f64 = 1.0e-12 / (2.0 * PI * ATOMIC_TIME_S);

/// Angular frequency `1 a.u.` expressed as spectroscopic wavenumber `nu_tilde = nu / c` in cm^-1.
pub const AU_ANGULAR_FREQ_IN_CM_INV: f64 =
    1.0 / (2.0 * PI * ATOMIC_TIME_S * SPEED_OF_LIGHT_CM_PER_S);

/// Angular frequency `1 a.u.` expressed as quantum energy `hbar * omega` in meV.
pub const AU_ANGULAR_FREQ_IN_MEV: f64 = HARTREE_IN_EV * 1000.0;

/// Convert femtoseconds to Hartree atomic time units.
#[inline]
pub fn fs_to_au(fs: f64) -> f64 {
    fs / ATOMIC_TIME_FS
}

/// Convert Hartree atomic time units to femtoseconds.
#[inline]
pub fn au_to_fs(au: f64) -> f64 {
    au * ATOMIC_TIME_FS
}

/// Convert unified atomic mass units (`u` / amu) to electron masses (`m_e`).
#[inline]
pub fn amu_to_me(amu: f64) -> f64 {
    amu * AMU_IN_ELECTRON_MASS
}

/// Convert electron masses (`m_e`) to unified atomic mass units (`u` / amu).
#[inline]
pub fn me_to_amu(me: f64) -> f64 {
    me / AMU_IN_ELECTRON_MASS
}

/// Convert velocity from `Angstrom / fs` to `Bohr / a.u.`.
#[inline]
pub fn ang_per_fs_to_bohr_per_au(v: f64) -> f64 {
    v * (ATOMIC_TIME_FS / BOHR_IN_ANGSTROM)
}

/// Convert velocity from `Bohr / a.u.` to `Angstrom / fs`.
#[inline]
pub fn bohr_per_au_to_ang_per_fs(v: f64) -> f64 {
    v * (BOHR_IN_ANGSTROM / ATOMIC_TIME_FS)
}

/// Convert force from `Ha / Bohr` to `eV / Angstrom`.
#[inline]
pub fn ha_per_bohr_to_ev_per_ang(f: f64) -> f64 {
    f * (HARTREE_IN_EV / BOHR_IN_ANGSTROM)
}

/// Convert temperature in Kelvin to thermal energy `k_B T` in Hartree.
#[inline]
pub fn kelvin_to_ha(kelvin: f64) -> f64 {
    kelvin * KB_HA_PER_K
}

/// Convert thermal energy `k_B T` in Hartree to Kelvin.
#[inline]
pub fn ha_to_kelvin(ha: f64) -> f64 {
    ha / KB_HA_PER_K
}

/// Signed angular frequency in Hartree atomic units from a dynamical-matrix
/// eigenvalue `lambda = omega^2` (`a.u.^-2`).
///
/// Negative eigenvalues represent imaginary modes (`i |omega|`) and are
/// preserved faithfully as negative signed frequencies (`-sqrt(|lambda|)`),
/// never clamped to zero or flipped positive.
#[inline]
pub fn signed_omega_au(eigenvalue_au2: f64) -> f64 {
    if eigenvalue_au2 == 0.0 {
        0.0
    } else if eigenvalue_au2 > 0.0 {
        eigenvalue_au2.sqrt()
    } else {
        -(-eigenvalue_au2).sqrt()
    }
}

/// Convert signed angular frequency (`a.u.`) to signed ordinary frequency (`THz`).
#[inline]
pub fn omega_au_to_thz(omega_au: f64) -> f64 {
    omega_au * AU_ANGULAR_FREQ_IN_THZ
}

/// Convert signed angular frequency (`a.u.`) to signed wavenumber (`cm^-1`).
#[inline]
pub fn omega_au_to_cm_inv(omega_au: f64) -> f64 {
    omega_au * AU_ANGULAR_FREQ_IN_CM_INV
}

/// Convert signed angular frequency (`a.u.`) to signed phonon energy `hbar * omega` (`meV`).
#[inline]
pub fn omega_au_to_mev(omega_au: f64) -> f64 {
    omega_au * AU_ANGULAR_FREQ_IN_MEV
}

/// Standard IUPAC atomic weights (unified atomic mass units `u`) for elements
/// Z = 1..118. Synthetic / radioactive elements without a standard interval
/// use their longest-lived isotope mass number. Explicit user overrides always
/// take precedence at the input layer.
pub fn standard_atomic_mass_amu(symbol: &str) -> Option<f64> {
    let trimmed = symbol.trim();
    if trimmed.is_empty() || trimmed.len() > 2 {
        return None;
    }
    let mut chars = trimmed.chars();
    let first = chars.next()?.to_ascii_uppercase();
    let mut key = String::with_capacity(2);
    key.push(first);
    if let Some(second) = chars.next() {
        key.push(second.to_ascii_lowercase());
    }
    let mass = match key.as_str() {
        "H" => 1.008,
        "He" => 4.002_602,
        "Li" => 6.94,
        "Be" => 9.012_183_1,
        "B" => 10.81,
        "C" => 12.011,
        "N" => 14.007,
        "O" => 15.999,
        "F" => 18.998_403_163,
        "Ne" => 20.179_7,
        "Na" => 22.989_769_28,
        "Mg" => 24.305,
        "Al" => 26.981_538_5,
        "Si" => 28.085,
        "P" => 30.973_761_998,
        "S" => 32.06,
        "Cl" => 35.45,
        "Ar" => 39.948,
        "K" => 39.098_3,
        "Ca" => 40.078,
        "Sc" => 44.955_908,
        "Ti" => 47.867,
        "V" => 50.941_5,
        "Cr" => 51.996_1,
        "Mn" => 54.938_044,
        "Fe" => 55.845,
        "Co" => 58.933_194,
        "Ni" => 58.693_4,
        "Cu" => 63.546,
        "Zn" => 65.38,
        "Ga" => 69.723,
        "Ge" => 72.630,
        "As" => 74.921_595,
        "Se" => 78.971,
        "Br" => 79.904,
        "Kr" => 83.798,
        "Rb" => 85.467_8,
        "Sr" => 87.62,
        "Y" => 88.905_84,
        "Zr" => 91.224,
        "Nb" => 92.906_37,
        "Mo" => 95.95,
        "Tc" => 98.0,
        "Ru" => 101.07,
        "Rh" => 102.905_50,
        "Pd" => 106.42,
        "Ag" => 107.868_2,
        "Cd" => 112.414,
        "In" => 114.818,
        "Sn" => 118.710,
        "Sb" => 121.760,
        "Te" => 127.60,
        "I" => 126.904_47,
        "Xe" => 131.293,
        "Cs" => 132.905_451_96,
        "Ba" => 137.327,
        "La" => 138.905_47,
        "Ce" => 140.116,
        "Pr" => 140.907_66,
        "Nd" => 144.242,
        "Pm" => 145.0,
        "Sm" => 150.36,
        "Eu" => 151.964,
        "Gd" => 157.25,
        "Tb" => 158.925_35,
        "Dy" => 162.500,
        "Ho" => 164.930_33,
        "Er" => 167.259,
        "Tm" => 168.934_22,
        "Yb" => 173.045,
        "Lu" => 174.966_8,
        "Hf" => 178.49,
        "Ta" => 180.947_88,
        "W" => 183.84,
        "Re" => 186.207,
        "Os" => 190.23,
        "Ir" => 192.217,
        "Pt" => 195.084,
        "Au" => 196.966_569,
        "Hg" => 200.592,
        "Tl" => 204.38,
        "Pb" => 207.2,
        "Bi" => 208.980_40,
        "Po" => 209.0,
        "At" => 210.0,
        "Rn" => 222.0,
        "Fr" => 223.0,
        "Ra" => 226.0,
        "Ac" => 227.0,
        "Th" => 232.037_7,
        "Pa" => 231.035_88,
        "U" => 238.028_91,
        "Np" => 237.0,
        "Pu" => 244.0,
        "Am" => 243.0,
        "Cm" => 247.0,
        "Bk" => 247.0,
        "Cf" => 251.0,
        "Es" => 252.0,
        "Fm" => 257.0,
        "Md" => 258.0,
        "No" => 259.0,
        "Lr" => 266.0,
        "Rf" => 267.0,
        "Db" => 268.0,
        "Sg" => 269.0,
        "Bh" => 270.0,
        "Hs" => 277.0,
        "Mt" => 278.0,
        "Ds" => 281.0,
        "Rg" => 282.0,
        "Cn" => 285.0,
        "Nh" => 286.0,
        "Fl" => 289.0,
        "Mc" => 290.0,
        "Lv" => 293.0,
        "Ts" => 294.0,
        "Og" => 294.0,
        _ => return None,
    };
    Some(mass)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamics_unit_round_trips_and_codata_sanity() {
        assert!((ATOMIC_TIME_FS - 0.024_188_843_265_857).abs() < 1.0e-12);
        assert!((KB_HA_PER_K - 3.166_811_563_455_6e-6).abs() < 1.0e-14);
        assert!((AU_ANGULAR_FREQ_IN_THZ - 6_579.683_920_5).abs() < 1.0e-4);
        assert!((AU_ANGULAR_FREQ_IN_CM_INV - 219_474.631_363).abs() < 1.0e-3);
        assert!((AU_ANGULAR_FREQ_IN_MEV - 27_211.386_246).abs() < 1.0e-3);

        for x in [0.0, 0.5, 1.0, 42.125, -3.5] {
            assert!((au_to_fs(fs_to_au(x)) - x).abs() <= 1.0e-14 * x.abs().max(1.0));
            assert!((me_to_amu(amu_to_me(x)) - x).abs() <= 1.0e-14 * x.abs().max(1.0));
            assert!(
                (bohr_per_au_to_ang_per_fs(ang_per_fs_to_bohr_per_au(x)) - x).abs()
                    <= 1.0e-14 * x.abs().max(1.0)
            );
            assert!((ha_to_kelvin(kelvin_to_ha(x)) - x).abs() <= 1.0e-14 * x.abs().max(1.0));
        }

        // Cross-check THz <-> cm^-1 exact SI speed of light ratio.
        let cm_from_thz = omega_au_to_thz(1.0) * 1.0e12 / SPEED_OF_LIGHT_CM_PER_S;
        assert!((cm_from_thz - omega_au_to_cm_inv(1.0)).abs() < 1.0e-10);
    }

    #[test]
    fn signed_frequency_preserves_imaginary_modes() {
        assert_eq!(signed_omega_au(0.0), 0.0);
        assert!((signed_omega_au(4.0) - 2.0).abs() < 1.0e-15);
        assert!((signed_omega_au(-9.0) + 3.0).abs() < 1.0e-15);
        assert!(omega_au_to_cm_inv(signed_omega_au(-9.0)) < 0.0);
        assert!(omega_au_to_thz(signed_omega_au(-9.0)) < 0.0);
        assert!(omega_au_to_mev(signed_omega_au(-9.0)) < 0.0);
    }

    #[test]
    fn atomic_mass_lookup_handles_case_and_rejects_unknown() {
        assert_eq!(standard_atomic_mass_amu("Si"), Some(28.085));
        assert_eq!(standard_atomic_mass_amu("si"), Some(28.085));
        assert_eq!(standard_atomic_mass_amu(" H "), Some(1.008));
        assert_eq!(standard_atomic_mass_amu("Xx"), None);
        assert_eq!(standard_atomic_mass_amu(""), None);
    }
}
