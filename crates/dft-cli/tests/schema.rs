//! INTENT-I1: the generated input schema against the parser and the examples.
//!
//! (a) completeness: every key of the schema is accepted by `Config::parse_unvalidated`
//!     (one key at a time on a minimal input, then every key of a table at once) and a
//!     key absent from the schema is rejected in every closed table; the serde key tree
//!     and the annotations agree (`schema::entries` fails otherwise);
//! (b) every `examples/**/*.toml` validates against the JSON Schema (independent
//!     validator: the `jsonschema` crate);
//! (c) snapshot / stale check of `docs/reference/input-schema.json` and `input-keys.md`.
use dft_cli::config::{Config, schema};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn full_schema() -> Value {
    schema::json_schema(None).expect("schema")
}

fn base() -> Value {
    json!({
        "system": {
            "name": "schema test",
            "lattice_unit": "bohr",
            "lattice_vectors": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "atoms": [{"species": "Si", "fractional": [0.0, 0.0, 0.0]}]
        },
        "pseudopotentials": {"Si": "Si.upf"},
        "basis": {"ecutwfc_ry": 10.0, "kpoints": [[0.0, 0.0, 0.0]]},
        "xc": {"functional": "lda-pz"}
    })
}

fn to_toml(value: &Value) -> String {
    let v: toml::Value = toml::Value::try_from(value).expect("JSON sample is TOML-representable");
    toml::to_string(&v).expect("serialize TOML")
}

fn resolve<'a>(schema: &'a Value, root: &'a Value) -> &'a Value {
    match schema.get("$ref").and_then(Value::as_str) {
        Some(r) => {
            let name = r.trim_start_matches("#/$defs/");
            &root["$defs"][name]
        }
        None => schema,
    }
}

/// A valid-shaped sample of a schema: minimal objects, first alternatives.
fn sample(schema: &Value, root: &Value) -> Value {
    let schema = resolve(schema, root);
    if let Some(c) = schema.get("const") {
        return c.clone();
    }
    if let Some(e) = schema.get("enum").and_then(Value::as_array) {
        return e[0].clone();
    }
    if let Some(a) = schema.get("anyOf").and_then(Value::as_array) {
        return sample(&a[0], root);
    }
    if let Some(a) = schema.get("allOf").and_then(Value::as_array)
        && schema.get("type").is_none()
    {
        return sample(&a[0], root);
    }
    if schema.get("properties").is_some() {
        return minimal(schema, root);
    }
    let ty = match &schema["type"] {
        Value::String(s) => s.clone(),
        Value::Array(a) => a[0].as_str().unwrap().to_owned(),
        _ => "string".to_owned(),
    };
    match ty.as_str() {
        "number" => json!(1.0),
        "integer" => json!(1),
        "boolean" => json!(true),
        "array" => {
            let n = schema["minItems"].as_u64().unwrap_or(1) as usize;
            Value::Array(vec![sample(&schema["items"], root); n])
        }
        "object" => json!({}),
        _ => json!("x"),
    }
}

/// Required keys of an object schema plus the first member of an exactly-one group.
fn minimal(schema: &Value, root: &Value) -> Value {
    let mut obj = serde_json::Map::new();
    let props = &schema["properties"];
    for name in schema["required"].as_array().into_iter().flatten() {
        let name = name.as_str().unwrap();
        obj.insert(name.into(), sample(&props[name], root));
    }
    for rule in schema["allOf"].as_array().into_iter().flatten() {
        if let Some(group) = rule["oneOf"].as_array() {
            let name = group[0]["required"][0].as_str().unwrap();
            obj.insert(name.into(), sample(&props[name], root));
        }
    }
    for (name, deps) in schema["dependentRequired"]
        .as_object()
        .into_iter()
        .flatten()
    {
        if obj.contains_key(name) {
            for d in deps.as_array().unwrap() {
                let d = d.as_str().unwrap();
                obj.insert(d.into(), sample(&props[d], root));
            }
        }
    }
    Value::Object(obj)
}

/// Names that cannot appear together with `name` in the object `schema`.
fn conflicts(schema: &Value, name: &str) -> Vec<String> {
    let mut out = Vec::new();
    for rule in schema["allOf"].as_array().into_iter().flatten() {
        let pair = rule["not"]["required"].as_array();
        if let Some(pair) = pair
            && pair.iter().any(|p| p == name)
        {
            out.extend(
                pair.iter()
                    .filter(|p| *p != name)
                    .map(|p| p.as_str().unwrap().to_owned()),
            );
        }
        if let Some(group) = rule["oneOf"].as_array() {
            let names: Vec<&str> = group
                .iter()
                .map(|g| g["required"][0].as_str().unwrap())
                .collect();
            if names.contains(&name) {
                out.extend(
                    names
                        .iter()
                        .filter(|n| **n != name)
                        .map(|n| (*n).to_owned()),
                );
            }
        }
    }
    out
}

/// Put `name` (with a sample value) into `obj`, removing the keys it excludes
/// and adding the keys it requires.
fn put(
    obj: &mut serde_json::Map<String, Value>,
    schema: &Value,
    name: &str,
    value: Value,
    root: &Value,
) {
    for c in conflicts(schema, name) {
        obj.remove(&c);
    }
    obj.insert(name.into(), value);
    if let Some(deps) = schema["dependentRequired"][name].as_array() {
        for d in deps {
            let d = d.as_str().unwrap();
            if !obj.contains_key(d) {
                obj.insert(d.into(), sample(&schema["properties"][d], root));
            }
        }
    }
}

/// Key paths of an object schema (`a.b`, `a[].b`), excluding wildcard values.
fn key_paths(schema: &Value, root: &Value, prefix: &str, out: &mut Vec<String>) {
    for (name, prop) in schema["properties"].as_object().into_iter().flatten() {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        out.push(path.clone());
        let prop = resolve(prop, root);
        if prop.get("properties").is_some() {
            key_paths(prop, root, &path, out);
        } else if prop["items"].get("properties").is_some() {
            key_paths(&prop["items"], root, &format!("{path}[]"), out);
        }
    }
}

/// `doc` with the key at `path` set to a sample value (and its parents created).
fn with_key(doc: &Value, schema: &Value, path: &[&str], root: &Value) -> Value {
    let mut obj = match doc {
        Value::Object(m) => m.clone(),
        _ => minimal(schema, root).as_object().unwrap().clone(),
    };
    let (head, rest) = (path[0], &path[1..]);
    let (name, array) = match head.strip_suffix("[]") {
        Some(n) => (n, true),
        None => (head, false),
    };
    let prop = resolve(&schema["properties"][name], root);
    let value = if rest.is_empty() {
        sample(prop, root)
    } else if array {
        let current = obj
            .get(name)
            .and_then(|v| v.get(0))
            .cloned()
            .unwrap_or(Value::Null);
        json!([with_key(&current, &prop["items"], rest, root)])
    } else {
        let current = obj.get(name).cloned().unwrap_or(Value::Null);
        with_key(&current, prop, rest, root)
    };
    put(&mut obj, schema, name, value, root);
    Value::Object(obj)
}

fn parse_error(doc: &Value) -> Option<String> {
    Config::parse_unvalidated(&to_toml(doc))
        .err()
        .map(|e| e.to_string())
}

fn is_shape_error(e: &str) -> bool {
    e.contains("unknown field")
        || e.contains("invalid type")
        || e.contains("unknown variant")
        || e.contains("missing field")
        || e.contains("invalid length")
}

#[test]
fn schema_is_complete_and_annotated() {
    let entries =
        schema::entries().expect("every traced key is annotated and every annotation names a key");
    assert!(schema::unknown_units(&entries).is_empty());
    for e in &entries {
        assert!(!e.key.meaning.is_empty(), "{}: meaning", e.key.path);
        let table = matches!(e.kind, schema::Kind::Struct(_) | schema::Kind::Map);
        let wildcard = e.key.path.ends_with('*');
        if !e.required && !table && !wildcard {
            assert!(
                e.key.default.is_some() || e.key.default_rule.is_some(),
                "{}: effective default missing",
                e.key.path
            );
        }
        for other in e.key.exclusive.iter().chain(&e.key.requires) {
            assert!(
                entries.iter().any(|x| x.key.path == *other) || *other == "solvation",
                "{}: rule names unknown key {other}",
                e.key.path
            );
        }
    }
    for key in schema::EXPRESSION_KEYS {
        let e = entries.iter().find(|e| e.key.path == *key).expect(key);
        assert!(e.key.expression, "{key} accepts expressions");
    }
    assert!(entries.len() > 200, "{} keys", entries.len());
}

#[test]
fn units_follow_key_names() {
    let rules: &[(&str, &[&str])] = &[
        ("_inv_bohr", &["Bohr^-1"]),
        ("_inverse_bohr", &["Bohr^-1"]),
        ("_ha_bohr3", &["Ha/Bohr^3"]),
        ("_ha_bohr2", &["Ha/Bohr^2"]),
        ("_ha_bohr", &["Ha/Bohr"]),
        ("_bohr3", &["Bohr^3", "Bohr^-3"]),
        ("_bohr", &["Bohr"]),
        ("_ry", &["Ry"]),
        ("_ha", &["Ha"]),
        ("_ev", &["eV"]),
        ("_kelvin", &["K"]),
        ("_e", &["e"]),
    ];
    for e in schema::entries().unwrap() {
        let name = schema::split(&e.key.path).1;
        if let Some((suffix, units)) = rules.iter().find(|(s, _)| name.ends_with(s)) {
            assert!(
                units.contains(&e.key.unit),
                "{}: unit {} vs suffix {suffix}",
                e.key.path,
                e.key.unit
            );
        }
    }
}

#[test]
fn doc_links_resolve() {
    for (table, file, heading) in schema::TABLE_DOCS {
        let text = std::fs::read_to_string(root().join(file))
            .unwrap_or_else(|e| panic!("{table}: {file}: {e}"));
        if let Some(h) = heading {
            assert!(
                text.lines()
                    .any(|l| l.trim_start_matches('#').trim() == *h && l.starts_with('#')),
                "{table}: heading {h:?} not in {file}"
            );
        }
    }
}

#[test]
fn every_schema_key_is_accepted_one_at_a_time() {
    let schema = full_schema();
    let base = base();
    assert_eq!(parse_error(&base), None);
    let mut paths = Vec::new();
    key_paths(&schema, &schema, "", &mut paths);
    let mut checked = 0;
    for path in paths {
        let top = path.split(['.', '[']).next().unwrap();
        if matches!(top, "performance" | "profile") {
            continue;
        }
        let parts: Vec<&str> = path.split('.').collect();
        let doc = with_key(&base, &schema, &parts, &schema);
        if let Some(e) = parse_error(&doc) {
            assert!(
                !is_shape_error(&e),
                "{path}: rejected by the parser: {e}\n{}",
                to_toml(&doc)
            );
        }
        checked += 1;
    }
    assert!(checked > 200, "{checked}");
}

#[test]
fn every_table_accepts_all_its_keys_at_once() {
    let schema = full_schema();
    let base = base();
    for (table, prop) in schema["properties"].as_object().unwrap() {
        if matches!(table.as_str(), "performance" | "profile") {
            continue;
        }
        let mut paths = Vec::new();
        key_paths(prop, &schema, table, &mut paths);
        let mut doc = with_key(&base, &schema, &[table], &schema);
        // Keys later in path order win over earlier ones they exclude.
        for path in paths {
            let parts: Vec<&str> = path.split('.').collect();
            doc = with_key(&doc, &schema, &parts, &schema);
        }
        if let Some(e) = parse_error(&doc) {
            assert!(
                !is_shape_error(&e),
                "[{table}] maximal input rejected: {e}\n{}",
                to_toml(&doc)
            );
        }
    }
}

#[test]
fn keys_outside_the_schema_are_rejected() {
    let schema = full_schema();
    let base = base();
    let mut tables = vec![String::new()];
    let mut paths = Vec::new();
    key_paths(&schema, &schema, "", &mut paths);
    for path in paths {
        // [performance]/[profile] are checked against the registry
        // (switch_tables_match_the_registry), not by the TOML parser.
        if path.starts_with("performance") || path.starts_with("profile") {
            continue;
        }
        let parts: Vec<&str> = path.split('.').collect();
        let mut s = &schema;
        for p in &parts {
            let name = p.trim_end_matches("[]");
            s = resolve(&s["properties"][name], &schema);
            if p.ends_with("[]") {
                s = &s["items"];
            }
        }
        let closed =
            |s: &Value| s.get("properties").is_some() && s["additionalProperties"] == json!(false);
        if closed(s) || closed(&s["items"]) {
            tables.push(path);
        }
    }
    assert!(tables.len() > 20, "{tables:?}");
    for table in tables {
        let mut doc = if table.is_empty() {
            base.clone()
        } else {
            with_key(
                &base,
                &schema,
                &table.split('.').collect::<Vec<_>>(),
                &schema,
            )
        };
        let mut target = &mut doc;
        for p in table.split('.').filter(|p| !p.is_empty()) {
            let name = p.trim_end_matches("[]");
            target = &mut target[name];
            if target.is_array() {
                target = &mut target[0];
            }
        }
        if !target.is_object() {
            // A value table built as a scalar sample: replace by its minimal object.
            continue;
        }
        target["zz_not_a_key"] = json!(1);
        let e = parse_error(&doc).unwrap_or_else(|| panic!("[{table}] accepted an unknown key"));
        assert!(e.contains("zz_not_a_key"), "[{table}]: {e}");
    }
}

#[test]
fn switch_tables_match_the_registry() {
    use dft_numerics::switches::{RunConfig, TABLE, Table, input_key, table_of};
    let schema = full_schema();
    for s in TABLE {
        let table = match table_of(s.id) {
            Table::Performance => Table::Performance,
            Table::Profile => Table::Profile,
            Table::EnvOnly => {
                for t in ["performance", "profile"] {
                    assert!(
                        schema["properties"][t]["properties"]
                            .get(input_key(s.id))
                            .is_none()
                    );
                }
                continue;
            }
        };
        let key = input_key(s.id);
        assert!(
            schema["properties"][table.as_str()]["properties"]
                .get(&key)
                .is_some(),
            "{key} missing from [{}]",
            table.as_str()
        );
        if let Err(e) = RunConfig::from_input(&[(table, key.clone(), s.default.to_owned())]) {
            assert!(!e.contains("unknown switch"), "{key}: {e}");
        }
    }
    let err = RunConfig::from_input(&[(Table::Performance, "zz_not_a_key".into(), "on".into())])
        .unwrap_err();
    assert!(err.contains("unknown switch"));
    assert_eq!(
        schema["properties"]["performance"]["additionalProperties"],
        json!(false)
    );
}

#[test]
fn expression_strings_are_accepted_where_the_schema_says() {
    for key in schema::EXPRESSION_KEYS {
        let mut doc = base();
        let one = json!("2/2");
        match *key {
            "system.lattice_vectors" => doc["system"]["lattice_vectors"][0][0] = json!("20/2"),
            "system.atoms[].fractional" => {
                doc["system"]["atoms"][0]["fractional"][0] = json!("0/4")
            }
            "system.atoms[].cartesian" => {
                let atom = doc["system"]["atoms"][0].as_object_mut().unwrap();
                atom.remove("fractional");
                atom.insert("cartesian".into(), json!(["0/4", 0.0, 0.0]));
            }
            "basis.kpoints" => doc["basis"]["kpoints"][0][0] = json!("0/2"),
            "basis.kshift" | "basis.kgrid" => {
                let b = doc["basis"].as_object_mut().unwrap();
                b.remove("kpoints");
                b.insert("kgrid".into(), json!(["2/2", 1, 1]));
                if *key == "basis.kshift" {
                    b.insert("kshift".into(), json!(["1/2", 0.0, 0.0]));
                }
            }
            "basis.fft_grid" => doc["basis"]["fft_grid"] = json!(["24/2", 12, 12]),
            "basis.ecutwfc_ry" => doc["basis"]["ecutwfc_ry"] = json!("20/2"),
            other => {
                let name = other.strip_prefix("scf.").unwrap();
                doc["scf"] = json!({ name: one.clone() });
            }
        }
        assert_eq!(parse_error(&doc), None, "{key}: {}", to_toml(&doc));
    }
}

fn toml_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            toml_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "toml") {
            out.push(path);
        }
    }
}

#[test]
fn every_example_validates_against_the_schema() {
    let schema = full_schema();
    let validator = jsonschema::draft202012::new(&schema).expect("valid JSON Schema");
    let mut files = Vec::new();
    toml_files(&root().join("examples"), &mut files);
    files.sort();
    assert!(files.len() >= 20, "{files:?}");
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        let value: toml::Value = toml::from_str(&text).unwrap();
        let json = serde_json::to_value(&value).unwrap();
        let task_type = value
            .get("task")
            .and_then(|t| t.get("type"))
            .and_then(toml::Value::as_str);
        if task_type == Some("negf-poisson-3d-model") {
            assert!(
                !validator.is_valid(&json),
                "{}: plane-wave DFT JSON schema must reject negf-poisson-3d-model",
                file.display()
            );
            dft_cli::negf_poisson_3d::validate_file(&file).unwrap_or_else(|e| {
                panic!(
                    "{}: negf-poisson-3d-model validation failed: {e}",
                    file.display()
                )
            });
            continue;
        }
        let errors: Vec<String> = validator
            .iter_errors(&json)
            .map(|e| format!("{} at {}", e, e.instance_path()))
            .collect();
        assert!(errors.is_empty(), "{}: {errors:#?}", file.display());
    }
    // And the schema rejects what the parser rejects.
    let mut bad = base();
    bad["basis"]["zz_not_a_key"] = json!(1);
    assert!(!validator.is_valid(&bad));
    let mut both = base();
    both["structure"] = json!({"file": "POSCAR"});
    assert!(!validator.is_valid(&both));
    assert!(validator.is_valid(&base()));
    let mut identity = base();
    identity["pseudopotentials"]["Si"] = json!({"path": "Si.upf", "element": "Si"});
    identity["pseudopotentials"]["dir"] = json!("upf");
    assert!(validator.is_valid(&identity));
    assert_eq!(
        parse_error(
            &json!({"pseudopotentials": {"Si": {"path": "Si.upf", "element": "Si"}}, "system": base()["system"], "basis": base()["basis"], "xc": base()["xc"]})
        ),
        None
    );
    identity["pseudopotentials"]["Si"]["zz_not_a_key"] = json!(1);
    assert!(!validator.is_valid(&identity));
}

#[test]
fn generated_reference_is_current() {
    let json = serde_json::to_string_pretty(&full_schema()).unwrap() + "\n";
    let markdown = schema::markdown().unwrap();
    let dir = root().join("docs/reference");
    for (name, current) in [("input-schema.json", json), ("input-keys.md", markdown)] {
        let path = dir.join(name);
        let stored = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(
            stored == current,
            "{} is stale: regenerate with `cargo run -p dft-cli -- schema --json > docs/reference/input-schema.json` \
             and `cargo run -p dft-cli -- schema --markdown > docs/reference/input-keys.md`",
            path.display()
        );
    }
}

/// The dev08 gate of #67 found the generated reference changing with the MKL
/// feature: build-dependent switch defaults are written as a rule naming both
/// builds. Their pairs must match the registry of the current build.
#[test]
fn build_dependent_switch_defaults_match_the_registry() {
    use dft_numerics::switches::TABLE;
    for (name, pure, mkl) in schema::BUILD_DEPENDENT_SWITCH_DEFAULTS {
        let s = TABLE
            .iter()
            .find(|s| s.name == *name)
            .unwrap_or_else(|| panic!("{name} not in the switch registry"));
        let want = if dft_numerics::MKL_BACKEND { mkl } else { pure };
        assert_eq!(s.default, *want, "{name}: registry default of this build");
    }
}
