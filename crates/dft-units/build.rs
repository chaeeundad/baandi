use std::{env, fs, path::PathBuf};
use uom::si::{energy, f64::Energy, f64::Length, length};
fn main() {
    let bohr = Length::new::<length::bohr_radius>(1.).get::<length::angstrom>();
    let bohr_m = Length::new::<length::bohr_radius>(1.).get::<length::meter>();
    let hartree = Energy::new::<energy::hartree>(1.).get::<energy::electronvolt>();
    let hartree_j = Energy::new::<energy::hartree>(1.).get::<energy::joule>();
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("factors.rs"),
        format!(
            "/// Bohr in Angstrom, derived from uom.\npub const BOHR_IN_ANGSTROM: f64 = {bohr:?};\n\
             /// Bohr in meters, derived from uom.\npub const BOHR_IN_METER: f64 = {bohr_m:?};\n\
             /// Hartree in eV, derived from uom.\npub const HARTREE_IN_EV: f64 = {hartree:?};\n\
             /// Hartree in Joules, derived from uom.\npub const HARTREE_IN_JOULE: f64 = {hartree_j:?};\n"
        ),
    )
    .unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
