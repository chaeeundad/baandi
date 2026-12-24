//! Explicit unit wrappers; internal lengths and energies use Bohr and Hartree.

pub mod dynamics;
pub mod expr;
pub use expr::{
    ExprError, ExprErrorKind, ResolvedExpression, eval_expr, eval_expr_integer,
    parse_quantity_expr, resolve_expr,
};

include!(concat!(env!("OUT_DIR"), "/factors.rs"));
/// Exact definition of the Rydberg energy unit.
pub const RYDBERG_PER_HARTREE: f64 = 2.0;
/// Exact SI 2019 elementary charge `e` (C).
pub const ELEMENTARY_CHARGE_C: f64 = 1.602_176_634e-19;
/// Exact SI 2019 Boltzmann constant `k_B` (J/K).
pub const BOLTZMANN_J_PER_K: f64 = 1.380_649e-23;
/// Exact SI 2019 Planck constant `h` (J*s).
pub const PLANCK_J_S: f64 = 6.626_070_15e-34;
/// Reduced Planck constant `hbar = h / (2*pi)` (J*s).
pub const HBAR_J_S: f64 = PLANCK_J_S / (2.0 * std::f64::consts::PI);
/// Boltzmann constant in Hartree per Kelvin (`k_B / E_h`).
pub const BOLTZMANN_HA_PER_K: f64 = BOLTZMANN_J_PER_K / HARTREE_IN_JOULE;
/// Boltzmann constant in eV per Kelvin (`k_B / e`).
pub const BOLTZMANN_EV_PER_K: f64 = BOLTZMANN_J_PER_K / ELEMENTARY_CHARGE_C;
/// Atomic unit of velocity `E_h * a_0 / hbar` in m/s.
pub const VELOCITY_AU_IN_M_PER_S: f64 = (HARTREE_IN_JOULE * BOHR_IN_METER) / HBAR_J_S;
/// Conversion factor from `L_0` in Hartree atomic units (`Bohr^-1 Ha`) to
/// `sigma / tau = e^2 L_0` in SI (`S / (m * s)`): `e^2 E_h / (hbar^2 a_0)`.
pub const SIGMA_OVER_TAU_AU_TO_SI: f64 =
    (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C * HARTREE_IN_JOULE)
        / (HBAR_J_S * HBAR_J_S * BOHR_IN_METER);
/// Conversion factor from `L_2 - L_1 L_0^-1 L_1` in Hartree atomic units
/// (`Bohr^-1 Ha^3`) to `T * kappa_e / tau` in SI (`W / (m * s)`):
/// `E_h^3 / (hbar^2 a_0)`. Divide by `T [K]` to obtain `kappa_e / tau` in
/// `W / (m * K * s)`.
pub const T_KAPPA_OVER_TAU_AU_TO_SI: f64 = (HARTREE_IN_JOULE * HARTREE_IN_JOULE * HARTREE_IN_JOULE)
    / (HBAR_J_S * HBAR_J_S * BOHR_IN_METER);

/// Convert temperature in Kelvin (`T > 0`) to thermal energy `k_B T` in Hartree.
pub const fn kelvin_to_hartree(temperature_k: f64) -> f64 {
    temperature_k * BOLTZMANN_HA_PER_K
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bohr(pub f64);
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Angstrom(pub f64);
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hartree(pub f64);
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rydberg(pub f64);
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectronVolt(pub f64);

impl From<Bohr> for Angstrom {
    fn from(x: Bohr) -> Self {
        Self(x.0 * BOHR_IN_ANGSTROM)
    }
}
impl From<Angstrom> for Bohr {
    fn from(x: Angstrom) -> Self {
        Self(x.0 / BOHR_IN_ANGSTROM)
    }
}
impl From<Hartree> for Rydberg {
    fn from(x: Hartree) -> Self {
        Self(x.0 * RYDBERG_PER_HARTREE)
    }
}
impl From<Rydberg> for Hartree {
    fn from(x: Rydberg) -> Self {
        Self(x.0 / RYDBERG_PER_HARTREE)
    }
}
impl From<Hartree> for ElectronVolt {
    fn from(x: Hartree) -> Self {
        Self(x.0 * HARTREE_IN_EV)
    }
}
impl From<ElectronVolt> for Hartree {
    fn from(x: ElectronVolt) -> Self {
        Self(x.0 / HARTREE_IN_EV)
    }
}

/// Electrostatic potential `phi(r)` in Hartree per `+1e` (positive near atomic nuclei).
///
/// Kept distinct from [`ElectronPotentialEnergyHa`] (`U_el = -phi`) so Track B
/// (implicit solvation, GC-DFT) and Track C (electrostatic embedding) enforce
/// the electron charge sign `-1e` at compile time (ADR 0017 / ADR 0061).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ElectrostaticPotentialHaPerE(pub f64);

/// Potential energy `U_el(r) = -phi(r)` of an electron (`-1e`) in Hartree, as
/// added directly to BAANDI's Kohn-Sham local effective potential `V_eff(r)`.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ElectronPotentialEnergyHa(pub f64);

impl ElectrostaticPotentialHaPerE {
    /// Convert electrostatic potential `phi` (Ha per `+1e`) to electron potential
    /// energy `U_el = -phi` (Ha).
    pub const fn to_electron_energy(self) -> ElectronPotentialEnergyHa {
        ElectronPotentialEnergyHa(-self.0)
    }
}

impl ElectronPotentialEnergyHa {
    /// Convert electron potential energy `U_el` (Ha) to electrostatic potential
    /// `phi = -U_el` (Ha per `+1e`).
    pub const fn to_electrostatic_potential(self) -> ElectrostaticPotentialHaPerE {
        ElectrostaticPotentialHaPerE(-self.0)
    }
}

use std::{fmt, str::FromStr};
use uom::si::{
    energy,
    f64::{Energy, Length, Pressure, Ratio},
    length, pressure, ratio,
};

/// Errors retain the complete offending input; no units are inferred.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitError {
    pub kind: UnitErrorKind,
    pub text: String,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitErrorKind {
    Empty,
    MissingUnit,
    InvalidNumber,
    NonFinite,
    UnknownUnit,
    ExtraTokens,
}
impl fmt::Display for UnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} in unit input {:?}", self.kind, self.text)
    }
}
impl std::error::Error for UnitError {}
fn error(kind: UnitErrorKind, text: &str) -> UnitError {
    UnitError {
        kind,
        text: text.into(),
    }
}

macro_rules! units {
    ($name:ident { $($variant:ident => [$($alias:literal),+]),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum $name { $($variant),+ }
        impl $name { pub const ALL: &'static [Self] = &[$(Self::$variant),+]; }
        impl FromStr for $name {
            type Err = UnitError;
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                match s.trim().to_ascii_lowercase().as_str() {
                    $($($alias)|+ => Ok(Self::$variant),)+
                    _ => Err(error(UnitErrorKind::UnknownUnit, s)),
                }
            }
        }
    }
}
units!(EnergyUnit {
    Hartree => ["ha", "hartree"], Rydberg => ["ry", "rydberg"],
    ElectronVolt => ["ev", "electronvolt"], MilliElectronVolt => ["mev", "millielectronvolt"], Joule => ["j", "joule"]
});
units!(LengthUnit {
    Bohr => ["bohr", "a0"], Angstrom => ["angstrom", "ang", "a"],
    Nanometer => ["nm", "nanometer"], Picometer => ["pm", "picometer"], Meter => ["m", "meter"]
});
units!(PressureUnit {
    HartreePerBohrCubed => ["ha/bohr^3"], RydbergPerBohrCubed => ["ry/bohr^3"],
    ElectronVoltPerAngstromCubed => ["ev/angstrom^3"], Gigapascal => ["gpa"], Kilobar => ["kbar"], Pascal => ["pa"]
});
fn energy_quantity(unit: EnergyUnit) -> Energy {
    match unit {
        EnergyUnit::Hartree => Energy::new::<energy::hartree>(1.),
        EnergyUnit::Rydberg => Energy::new::<energy::hartree>(1. / RYDBERG_PER_HARTREE),
        EnergyUnit::ElectronVolt => Energy::new::<energy::electronvolt>(1.),
        EnergyUnit::MilliElectronVolt => Energy::new::<energy::electronvolt>(
            Ratio::new::<ratio::per_mille>(1.).get::<ratio::ratio>(),
        ),
        EnergyUnit::Joule => Energy::new::<energy::joule>(1.),
    }
}
fn length_quantity(unit: LengthUnit) -> Length {
    match unit {
        LengthUnit::Bohr => Length::new::<length::bohr_radius>(1.),
        LengthUnit::Angstrom => Length::new::<length::angstrom>(1.),
        LengthUnit::Nanometer => Length::new::<length::nanometer>(1.),
        LengthUnit::Picometer => Length::new::<length::picometer>(1.),
        LengthUnit::Meter => Length::new::<length::meter>(1.),
    }
}
fn pressure_quantity(unit: PressureUnit) -> Pressure {
    let b = length_quantity(LengthUnit::Bohr);
    let a = length_quantity(LengthUnit::Angstrom);
    match unit {
        PressureUnit::HartreePerBohrCubed => energy_quantity(EnergyUnit::Hartree) / (b * b * b),
        PressureUnit::RydbergPerBohrCubed => energy_quantity(EnergyUnit::Rydberg) / (b * b * b),
        PressureUnit::ElectronVoltPerAngstromCubed => {
            energy_quantity(EnergyUnit::ElectronVolt) / (a * a * a)
        }
        PressureUnit::Gigapascal => Pressure::new::<pressure::gigapascal>(1.),
        PressureUnit::Kilobar => {
            Pressure::new::<pressure::bar>(Ratio::new::<ratio::ratio>(1.).get::<ratio::per_mille>())
        }
        PressureUnit::Pascal => Pressure::new::<pressure::pascal>(1.),
    }
}
/// f64 conversion; finite representable round trips are tested to relative 1e-14.
pub fn convert_energy(value: f64, from: EnergyUnit, to: EnergyUnit) -> f64 {
    value * (energy_quantity(from) / energy_quantity(to)).get::<ratio::ratio>()
}
pub fn convert_length(value: f64, from: LengthUnit, to: LengthUnit) -> f64 {
    value * (length_quantity(from) / length_quantity(to)).get::<ratio::ratio>()
}
pub fn convert_pressure(value: f64, from: PressureUnit, to: PressureUnit) -> f64 {
    value * (pressure_quantity(from) / pressure_quantity(to)).get::<ratio::ratio>()
}
pub fn to_hartree(value: f64, from: EnergyUnit) -> f64 {
    convert_energy(value, from, EnergyUnit::Hartree)
}
pub fn from_hartree(value: f64, to: EnergyUnit) -> f64 {
    convert_energy(value, EnergyUnit::Hartree, to)
}
pub fn to_bohr(value: f64, from: LengthUnit) -> f64 {
    convert_length(value, from, LengthUnit::Bohr)
}
pub fn from_bohr(value: f64, to: LengthUnit) -> f64 {
    convert_length(value, LengthUnit::Bohr, to)
}

/// Parse a decimal/scientific number followed by exactly one unit token.
/// The longest valid numeric prefix handles adjacent units, including `1eV`.
pub fn parse_quantity<U: FromStr<Err = UnitError>>(text: &str) -> Result<(f64, U), UnitError> {
    let s = text.trim();
    if s.is_empty() {
        return Err(error(UnitErrorKind::Empty, text));
    }
    let (end, value) = s
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(s.len()))
        .filter(|&i| i > 0)
        .filter_map(|i| s[..i].parse::<f64>().ok().map(|v| (i, v)))
        .next_back()
        .ok_or_else(|| error(UnitErrorKind::InvalidNumber, text))?;
    if !value.is_finite() {
        return Err(error(UnitErrorKind::NonFinite, text));
    }
    let unit = s[end..].trim();
    if unit.is_empty() {
        return Err(error(UnitErrorKind::MissingUnit, text));
    }
    if unit.split_whitespace().count() != 1 {
        return Err(error(UnitErrorKind::ExtraTokens, text));
    }
    Ok((
        value,
        unit.parse().map_err(|e: UnitError| error(e.kind, text))?,
    ))
}
pub fn parse_energy(text: &str) -> Result<f64, UnitError> {
    let (v, u) = parse_quantity::<EnergyUnit>(text)?;
    finite_result(to_hartree(v, u), text)
}
pub fn parse_length(text: &str) -> Result<f64, UnitError> {
    let (v, u) = parse_quantity::<LengthUnit>(text)?;
    finite_result(to_bohr(v, u), text)
}
fn finite_result(value: f64, text: &str) -> Result<f64, UnitError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(error(UnitErrorKind::NonFinite, text))
    }
}

#[cfg(test)]
mod potential_tests {
    use super::{ElectronPotentialEnergyHa, ElectrostaticPotentialHaPerE};

    #[test]
    fn typed_electrostatic_potential_sign_contract() {
        let phi = ElectrostaticPotentialHaPerE(1.25);
        let u_el = phi.to_electron_energy();
        assert_eq!(u_el, ElectronPotentialEnergyHa(-1.25));
        assert_eq!(u_el.to_electrostatic_potential(), phi);

        // Variational energy sign preservation: rho_el * phi = (-n) * phi = n * U_el.
        let n = 0.42;
        assert_eq!((-n) * phi.0, n * u_el.0);
    }
}
