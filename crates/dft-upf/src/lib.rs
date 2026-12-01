//! Validated UPF v2 data and radial transforms in Hartree atomic units.
//! `parse_upf` reads norm-conserving files only; `parse_upf_any_class` also
//! reads ultrasoft and PAW files (USPP-S1, ADR 0067) for inspection and for
//! the later augmented stages.
pub mod gaunt;
mod parser;
pub mod radial;
mod upf2;
pub use parser::{
    AtomicWavefunction, HeaderFacts, Projector, Pseudopotential, UnsupportedFeature, UpfError,
    from_file, header_facts, parse_upf,
};
pub use upf2::{
    AugmentationChannel, AugmentationData, AugmentationShape, FullWavefunctions,
    MAX_AUGMENTATION_L, MAX_PROJECTOR_L, PAW_CHARGE_TOLERANCE, PAW_TAIL_TOLERANCE, PawData,
    PseudopotentialClass, Q_INTEGRAL_CORRUPT_LIMIT, Q_INTEGRAL_TOLERANCE, SYMMETRY_TOLERANCE,
    from_file_any_class, parse_upf_any_class, pseudopotential_class,
};

/// Whether a UPF label explicitly specifies Slater exchange and PZ correlation
/// with no gradient corrections. Matching is case-sensitive and ignores only
/// ASCII whitespace; the original label is never modified.
pub fn functional_is_lda_pz(functional: &str) -> bool {
    let mut tokens = functional.split_ascii_whitespace();
    if tokens.next() != Some("SLA") || tokens.next() != Some("PZ") {
        return false;
    }
    match tokens.next() {
        None => true,
        Some("NOGX") => tokens.next() == Some("NOGC") && tokens.next().is_none(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::functional_is_lda_pz;

    #[test]
    fn explicit_lda_pz_labels() {
        for label in [
            "SLA PZ",
            "SLA PZ NOGX NOGC",
            " SLA  PZ   NOGX NOGC",
            " \tSLA\tPZ\r\n",
            "\r\nSLA\tPZ\r\nNOGX NOGC ",
        ] {
            assert!(functional_is_lda_pz(label), "{label:?}");
        }
        for label in [
            "SLA PW",
            "SLA PZ PBX PBC",
            "PBE",
            "SLA PZ NOGX",
            "SLA PZ NOGC",
            "PZ SLA",
            "SLA PZ NOGC NOGX",
            "",
            " \t\r\n",
            "sla pz",
            "SLA PZ NOGX NOGC EXTRA",
            "SLA PZ EXTRA",
            "SLA\u{00a0}PZ",
        ] {
            assert!(!functional_is_lda_pz(label), "{label:?}");
        }
    }
}
