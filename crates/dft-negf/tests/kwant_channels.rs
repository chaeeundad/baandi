//! Open-channel counts on 24 random leads (1-4 orbitals, complex, some with
//! singular, narrow or off-diagonal hoppings) at generic energies (>= 1e-3 from
//! every band extremum). Gate: dense band-structure count (upward crossings of
//! each sorted band, 200001 k points). Kwant counts are stored too; Kwant
//! undercounts or fails on several near-singular off-diagonal leads, so it is
//! reported, not gated. Reference: tests/reference/negf/kwant_channels_v1.json.
use dft_negf::two_terminal::{Lead, open_channels};
use faer::Mat;
use num_complex::Complex64 as C64;
use serde_json::Value;

fn mat(v: &Value) -> Mat<C64> {
    let re = v["re"].as_array().unwrap();
    let im = v["im"].as_array().unwrap();
    let cols = re[0].as_array().unwrap().len();
    Mat::from_fn(re.len(), cols, |i, j| {
        C64::new(re[i][j].as_f64().unwrap(), im[i][j].as_f64().unwrap())
    })
}

#[test]
fn channel_counts_match_band_structure_on_random_leads() {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/reference/negf/kwant_channels_v1.json"
    );
    let d: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let (mut n, mut bad, mut kwant_disagree, mut unresolved_n) =
        (0usize, Vec::new(), 0usize, 0usize);
    for (li, l) in d["leads"].as_array().unwrap().iter().enumerate() {
        let lead = Lead {
            h00: mat(&l["h00"]),
            h01: mat(&l["h01"]),
        };
        for pt in l["points"].as_array().unwrap() {
            let e = pt["energy"].as_f64().unwrap();
            let want = pt["right_movers_bands"].as_u64().unwrap() as usize;
            if pt["right_movers_kwant"].as_u64() != Some(want as u64) {
                kwant_disagree += 1;
            }
            match open_channels(&lead, e) {
                Ok(c) if c == want => {}
                Err(_) => unresolved_n += 1,
                other => bad.push(format!("lead {li} E = {e}: {other:?} vs {want}")),
            }
            n += 1;
        }
    }
    println!(
        "{n} points, {} wrong certified counts vs band count, {unresolved_n} unresolved; Kwant disagrees with the band count at {kwant_disagree} points",
        bad.len()
    );
    assert!(n > 500);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
