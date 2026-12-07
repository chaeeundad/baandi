//! Read-only explanation of recorded evidence. No inferred convergence or causes.
use crate::{config::Config, grid_report};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
};
type Error = Box<dyn std::error::Error>;

fn source(path: &Path) -> PathBuf {
    if path.is_dir() {
        // Prefer the event stream: a previous result must not hide a newer run.
        let log = path.join("events.jsonl");
        if log.exists() {
            log
        } else {
            path.join("results.json")
        }
    } else {
        path.into()
    }
}
fn evidence(path: &Path) -> Result<Value, Error> {
    let path = source(path);
    if crate::checkpoint_inspect::recognizes(&path)? {
        let mut result = crate::checkpoint_inspect::evidence(&path)?;
        if result["schema_version"] == 2 {
            return Ok(result);
        }
        let cp = crate::checkpoint_io::read(&path)?;
        if let Some(c) = &cp.continuation {
            result["preconditioner"] = json!(c.options.preconditioner.name());
        }
        if let Some(c) = &cp.continuation
            && c.options.start_wavefunctions == dft_engine::StartWavefunctions::Atomic
        {
            result["start_wavefunctions"] = json!(c.options.start_wavefunctions.name());
            if let Some(a) = &c.atomic_start {
                result["atomic_start"] = json!({"atomic_orbitals_used": a.atomic_orbitals,
                    "initial_h_applications": a.initial_h_applications,
                    "fallback_reason": a.fallback_reason});
            }
        }
        return Ok(result);
    }
    if path.extension().is_some_and(|e| e == "jsonl") {
        let mut reader = BufReader::new(File::open(&path)?);
        let mut last = None;
        let mut sequence = 0;
        let mut calc = None;
        let mut partial = false;
        let mut last_iteration = None;
        let mut last_certificate = None;
        loop {
            let mut bytes = Vec::new();
            let n = reader.by_ref().take(65537).read_until(b'\n', &mut bytes)?;
            if n == 0 {
                break;
            }
            if n > 65536 {
                return Err("event: maximum record size is 65536 bytes".into());
            }
            if bytes.last() != Some(&b'\n') {
                partial = true;
                break;
            }
            let value: Value = serde_json::from_slice(&bytes)?;
            if value["schema_version"] != "1.0" {
                return Err("event.schema_version: supported value is 1.0".into());
            }
            let seq = value["sequence"]
                .as_u64()
                .ok_or("event.sequence: expected positive integer")?;
            let id = value["calc_id"]
                .as_str()
                .ok_or("event.calc_id: expected string")?
                .to_owned();
            if seq <= sequence || calc.as_ref().is_some_and(|c| c != &id) {
                return Err(
                    "event log: sequence must increase and calc_id must remain unchanged".into(),
                );
            }
            if value["iteration"].as_u64().is_none()
                || value["state_version"].as_u64().is_none()
                || !value["data"].is_object()
            {
                return Err("event: iteration/state_version must be nonnegative integers and data must be an object".into());
            }
            match value["type"].as_str() {
                Some("iteration_finished") => last_iteration = Some(value.clone()),
                Some("certificate_evaluated") => last_certificate = Some(value.clone()),
                Some(
                    "initialized" | "mixer_reset" | "diverged" | "converged" | "not_converged"
                    | "failed" | "events_dropped",
                ) => {}
                _ => return Err("event.type: unsupported event type".into()),
            }
            sequence = seq;
            calc = Some(id);
            last = Some(value);
        }
        let state = match last.as_ref().and_then(|v| v["type"].as_str()) {
            Some("converged") => "converged",
            Some("not_converged") => "not_converged",
            Some("failed" | "diverged") => "failed",
            _ => "nonterminal: process liveness unknown",
        };
        let mut result = json!({"source":path,"state":state,"partial_tail_ignored":partial,"last_event":last,
            "last_iteration":last_iteration,"last_certificate":last_certificate});
        let audit_path = path.with_file_name("control-audit.jsonl");
        if audit_path.exists() {
            let mut reader = BufReader::new(File::open(&audit_path)?);
            let mut last_control = None;
            loop {
                let mut bytes = Vec::new();
                let n = reader.by_ref().take(65537).read_until(b'\n', &mut bytes)?;
                if n == 0 {
                    break;
                }
                if n > 65536 {
                    return Err("audit: maximum record size is 65536 bytes".into());
                }
                if bytes.last() != Some(&b'\n') {
                    result["partial_audit_tail_ignored"] = json!(true);
                    break;
                }
                let record: Value = serde_json::from_slice(&bytes)?;
                if record["schema_version"] != 1 || record["calc_id"].as_str() != calc.as_deref() {
                    return Err("audit: schema or calculation identity mismatch".into());
                }
                last_control = Some(record);
            }
            if let Some(record) = &last_control
                && record["state_version"].as_u64() > result["last_event"]["state_version"].as_u64()
                && record["outcome"] == "Applied"
            {
                result["state"] = if record["state"] == "Cancelled" {
                    json!("cancelled")
                } else {
                    json!("nonterminal: process liveness unknown")
                };
            }
            result["last_control"] = json!(last_control);
        }
        Ok(result)
    } else {
        let value: Value = serde_json::from_reader(File::open(&path)?)?;
        if value["schema_version"] != 1 || !value["convergence"]["converged"].is_boolean() {
            return Err("source: expected CLI results.json (schema_version=1), events.jsonl, or a BAANDICP checkpoint".into());
        }
        let mut result = json!({"source":path,"state":if value["convergence"]["converged"]==true {"converged"} else {"not_converged"},
            "convergence":value["convergence"],"energies":value["energies"],"preflight":value["preflight"]});
        if value["scf"]["driver"].is_string() {
            result["scf"] = serde_json::json!({"driver":value["scf"]["driver"], "driver_reason":value["scf"]["driver_reason"], "driver_source":value["scf"]["driver_source"]});
        }
        result["preconditioner"] = value["scf"]
            .get("preconditioner")
            .cloned()
            .unwrap_or(json!("default"));
        if let Some(atomic) = value.get("atomic_start") {
            result["atomic_start"] = atomic.clone();
        }
        if let Some(compat) = value.get("compat").or_else(|| value["scf"].get("compat")) {
            result["compat_mode"] = compat["compat_mode"].clone();
            result["compat"] = compat.clone();
        }
        Ok(result)
    }
}
pub fn status(path: &Path) -> Result<(), Error> {
    println!("{}", serde_json::to_string_pretty(&evidence(path)?)?);
    Ok(())
}
pub fn explain(path: &Path) -> Result<(), Error> {
    if path.extension().is_some_and(|e| e == "toml")
        && !crate::checkpoint_inspect::recognizes(path)?
    {
        let config = Config::parse_unvalidated_at(&std::fs::read_to_string(path)?, path)?;
        let (_, _scope) = crate::run_config::for_run(&config)?;
        let preliminary = crate::driver_select::preliminary(&config);
        let record = preliminary.json();
        println!(
            "driver: {} ({}, {})",
            record["driver"].as_str().unwrap(),
            record["driver_source"].as_str().unwrap(),
            preliminary.reason.unwrap_or("no input-only conflict")
        );
        // Flush the selection before any validation error is printed on stderr.
        std::io::Write::flush(&mut std::io::stdout())?;
        config.validate()?;
        let preflight = crate::config::preflight::check(&config, path)?;
        let upfs = config
            .pseudopotentials
            .values()
            .map(|p| {
                let text = std::fs::read_to_string(
                    path.parent().unwrap_or(std::path::Path::new(".")).join(p),
                )?;
                dft_upf::parse_upf(&text).map_err(|e| -> Error {
                    // USPP-S1: name augmented datasets (SCF arrives in S2/S3).
                    match dft_upf::pseudopotential_class(&text) {
                        Ok(c) if c != dft_upf::PseudopotentialClass::NormConserving => format!(
                            "{}: {}",
                            p.display(),
                            crate::config::preflight::augmented_scf_blocker(c)
                        )
                        .into(),
                        _ => e.into(),
                    }
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let selection = crate::driver_select::select(
            &config,
            crate::driver_select::Mode::Classic,
            crate::driver_select::Command::Explain,
            &upfs.iter().collect::<Vec<_>>(),
        );
        selection.announce();
        selection.validate(&config)?;
        println!("{}", serde_json::json!({"scf":selection.json()}));
        let prepared = config.prepare()?;
        print!("{}", grid_report(&config, &prepared));
        println!("XC: {}", config.xc.functional.engine().name());
        preflight.print();
        println!(
            "Resolved SCF controls (energies in Ha): {:#?}",
            crate::run::options_for(&config, selection)?
        );
        println!(
            "Preflight validates supported input and resource estimates; it does not establish numerical convergence or physical accuracy."
        );
    } else {
        println!(
            "Recorded evidence (energies in Ha; normalized density residual in Bohr^-3/2):\n{}",
            serde_json::to_string_pretty(&evidence(path)?)?
        );
        println!(
            "Diagnostics: convergence is reported only from recorded engine evidence. A nonterminal event cannot establish whether a process is still running. Hypotheses: none inferred; a residual or exhausted budget alone does not establish a physical cause."
        );
    }
    Ok(())
}
