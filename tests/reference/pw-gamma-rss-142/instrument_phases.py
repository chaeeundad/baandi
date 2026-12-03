#!/usr/bin/env python3
"""Author: Codex. Diagnostic-only boundary markers on a separate source copy.
No numerical expression is replaced. Never use this binary for QE wall ratios.
"""
import pathlib,sys
root=pathlib.Path(sys.argv[1])
def marker(name):
 return f'eprintln!("RSS142 {name} {{}}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());\n'
def edit(rel,changes):
 p=root/rel;s=p.read_text()
 for old,new in changes:
  assert s.count(old)==1,(rel,old,s.count(old));s=s.replace(old,new)
 p.write_text(s)
edit('crates/dft-engine/src/refscf/driver.rs',[
 ('    let mut state = refstart::start_prolonged(', '    '+marker('initialization')+'    let mut state = refstart::start_prolonged('),
 ('    for iteration in completed + 1..=o.max_iterations {','    for iteration in completed + 1..=o.max_iterations {\n        '+marker('scf_davidson')),
 ('            verification_start_s = Some(start.elapsed().as_secs_f64());','            '+marker('verification')+'            verification_start_s = Some(start.elapsed().as_secs_f64());'),
 ('            verification_end_s = Some(start.elapsed().as_secs_f64());','            verification_end_s = Some(start.elapsed().as_secs_f64());\n            '+marker('scf_davidson'))])
edit('crates/dft-cli/src/run.rs',[
 ('    // Everything from here to the results file is output materialization.','    '+marker('output_preparation')+'    // Everything from here to the results file is output materialization.'),
 ('    let force = if let Some(derivatives) = &mut reference_derivatives {','    '+marker('forces')+'    let force = if let Some(derivatives) = &mut reference_derivatives {'),
 ('    let mut captured_forces: Option<Vec<[f64; 3]>> = None;','    '+marker('output')+'    let mut captured_forces: Option<Vec<[f64; 3]>> = None;')])
print('Diagnostic markers inserted at initialization, SCF-map, verification, force and output boundaries only.')
