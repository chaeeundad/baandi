//! Static lexical and nested-command validator for opt-in `clear`-based LAMMPS session reuse.
//!
//! Upstream LAMMPS `clear` resets atoms, boxes, fixes, computes, and timesteps, **but explicitly
//! preserves script-level `variable` definitions** (as well as external files/control flow loaded
//! via `include`, `jump`, `python`, `shell`, or nested commands inside `if ... then "..."` or
//! `run ... every "..."`).
//!
//! This module tokenizes LAMMPS scripts into logical lines (joining `&` line continuations,
//! stripping unquoted `#` comments, and respecting `"..."`, `'...'`, and `"""..."""` quoting) and
//! rejects any directive or variable expansion that can persist or depend on state across `clear`.
//! It is paired with a live runtime `info variables` audit on `LammpsSession` for defense in depth.

use crate::LammpsError;

/// Top-level LAMMPS commands forbidden under opt-in `session_mode = "reuse_reset"` because they
/// define/mutate persistent variables, invoke nested quoted commands (e.g. `if ... then "variable ..."`),
/// load external scripts, alter control flow, or trigger external side effects.
const FORBIDDEN_COMMANDS: &[&str] = &[
    "variable",
    "next",
    "if",
    "include",
    "jump",
    "label",
    "clear",
    "python",
    "shell",
    "run",
    "rerun",
    "partition",
    "quit",
    "log",
    "package",
    "suffix",
    "print",
];

/// `fix <id> <group> <style>` styles that can evaluate variable expressions, invoke callbacks/Python,
/// or persist side-effect state outside standard force/integrator resets.
const FORBIDDEN_FIX_STYLES: &[&str] = &[
    "print",
    "halt",
    "python/invoke",
    "python/move",
    "controller",
    "store/state",
];

#[derive(Debug, Clone)]
struct LogicalLine {
    start_line: usize,
    tokens: Vec<Token>,
}

#[derive(Debug, Clone)]
struct Token {
    text: String,
    quote: QuoteKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuoteKind {
    Unquoted,
    Double,
    Single,
    TripleDouble,
}

/// Join LAMMPS `&` line continuations into logical lines, tracking the 1-based starting line number.
fn join_logical_lines(script: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut acc = String::new();
    let mut start_line: Option<usize> = None;

    for (idx, raw_line) in script.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed_end = raw_line.trim_end();
        if start_line.is_none() {
            start_line = Some(line_no);
        }
        // Check for unquoted trailing `&` continuation marker.
        if let Some(before_amp) = strip_trailing_unquoted_continuation(trimmed_end) {
            acc.push_str(before_amp);
            acc.push(' ');
            continue;
        }
        acc.push_str(raw_line);
        out.push((start_line.unwrap_or(line_no), std::mem::take(&mut acc)));
        start_line = None;
    }
    if let Some(sl) = start_line
        && !acc.trim().is_empty()
    {
        out.push((sl, acc));
    }
    out
}

fn strip_trailing_unquoted_continuation(line: &str) -> Option<&str> {
    if !line.ends_with('&') {
        return None;
    }
    // Walk to ensure `&` is neither inside a `#` comment nor inside quotes.
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if !in_single && !in_double {
            if b == b'#' {
                return None;
            }
            if b == b'\'' {
                in_single = true;
            } else if b == b'"' {
                in_double = true;
            }
        } else if in_single && b == b'\'' {
            in_single = false;
        } else if in_double && b == b'"' {
            in_double = false;
        }
        i += 1;
    }
    if in_single || in_double {
        None
    } else {
        Some(&line[..line.len() - 1])
    }
}

/// Tokenize one logical LAMMPS line into arguments, stopping at unquoted `#` comments.
fn tokenize_line(line: &str, start_line: usize) -> Result<Vec<Token>, LammpsError> {
    let chars: Vec<char> = line.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    let n = chars.len();

    while i < n {
        while i < n && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        if chars[i] == '#' {
            break;
        }
        // Triple-quoted string `"""..."""`
        if i + 2 < n && chars[i] == '"' && chars[i + 1] == '"' && chars[i + 2] == '"' {
            i += 3;
            let mut text = String::new();
            let mut closed = false;
            while i < n {
                if i + 2 < n && chars[i] == '"' && chars[i + 1] == '"' && chars[i + 2] == '"' {
                    i += 3;
                    closed = true;
                    break;
                }
                text.push(chars[i]);
                i += 1;
            }
            if !closed {
                return Err(LammpsError::Runtime(format!(
                    "LAMMPS script line {start_line} has unterminated triple-quoted string; \
                     cannot verify safety for session_mode = \"reuse_reset\" (use default session_mode = \"fresh\")"
                )));
            }
            tokens.push(Token {
                text,
                quote: QuoteKind::TripleDouble,
            });
            continue;
        }
        if chars[i] == '"' || chars[i] == '\'' {
            let delim = chars[i];
            let quote = if delim == '"' {
                QuoteKind::Double
            } else {
                QuoteKind::Single
            };
            i += 1;
            let mut text = String::new();
            let mut closed = false;
            while i < n {
                if chars[i] == '\\' && i + 1 < n {
                    text.push(chars[i + 1]);
                    i += 2;
                    continue;
                }
                if chars[i] == delim {
                    i += 1;
                    closed = true;
                    break;
                }
                text.push(chars[i]);
                i += 1;
            }
            if !closed {
                return Err(LammpsError::Runtime(format!(
                    "LAMMPS script line {start_line} has unterminated quoted string; \
                     cannot verify safety for session_mode = \"reuse_reset\" (use default session_mode = \"fresh\")"
                )));
            }
            tokens.push(Token { text, quote });
            continue;
        }

        let mut text = String::new();
        while i < n && !chars[i].is_whitespace() && chars[i] != '#' {
            text.push(chars[i]);
            i += 1;
        }
        tokens.push(Token {
            text,
            quote: QuoteKind::Unquoted,
        });
    }
    Ok(tokens)
}

fn contains_variable_expansion(text: &str) -> bool {
    let bytes = text.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'$' {
            // `$x`, `${name}`, or `$(expr)` are LAMMPS variable/immediate expansions.
            if i + 1 < bytes.len() && bytes[i + 1] != b'$' {
                return true;
            }
        }
    }
    false
}

/// Fail-closed static audit verifying that a LAMMPS setup script is safe to replay after `clear`
/// under opt-in `session_mode = "reuse_reset"`.
///
/// Rejects:
/// - Any variable/control-flow/nested-execution command (`variable`, `next`, `if`, `include`,
///   `jump`, `label`, `clear`, `python`, `shell`, `run`, `rerun`, `partition`, `quit`, `log`,
///   `package`, `suffix`, `print`), including across `&` line continuations.
/// - Any LAMMPS variable expansion (`$x`, `${var}`, `$(expr)`) or `v_<name>` variable reference.
/// - Any stateful/callback `fix` style (`print`, `halt`, `python/invoke`, `controller`, etc.)
///   or quoted nested command strings containing forbidden commands.
pub fn validate_script_safe_for_clear_reuse(script: &str) -> Result<(), LammpsError> {
    let joined = join_logical_lines(script);
    let mut logical_lines = Vec::with_capacity(joined.len());
    for (start_line, line_text) in joined {
        let tokens = tokenize_line(&line_text, start_line)?;
        if !tokens.is_empty() {
            logical_lines.push(LogicalLine { start_line, tokens });
        }
    }

    for line in &logical_lines {
        let cmd = line.tokens[0].text.to_ascii_lowercase();
        if FORBIDDEN_COMMANDS.contains(&cmd.as_str()) {
            return Err(LammpsError::Runtime(format!(
                "LAMMPS input script line {} uses `{cmd}`, which can define or mutate persistent \
                 state across LAMMPS `clear` (or execute nested commands such as `variable`/`next`); \
                 use default `session_mode = \"fresh\"` for this script",
                line.start_line
            )));
        }

        // Check `fix <id> <group> <style> ...` for stateful/script-invoking fix styles.
        if cmd == "fix" && line.tokens.len() >= 4 {
            let style = line.tokens[3].text.to_ascii_lowercase();
            if FORBIDDEN_FIX_STYLES.contains(&style.as_str()) {
                return Err(LammpsError::Runtime(format!(
                    "LAMMPS input script line {} uses `fix ... {style}`, which is disallowed \
                     under `session_mode = \"reuse_reset\"`; use default `session_mode = \"fresh\"`",
                    line.start_line
                )));
            }
        }

        // Reject any variable expansion (`$x`, `${var}`, `$(expr)`) or `v_<name>` reference.
        for tok in &line.tokens {
            if contains_variable_expansion(&tok.text) {
                return Err(LammpsError::Runtime(format!(
                    "LAMMPS input script line {} contains variable expansion `{}` which depends \
                     on LAMMPS variable state not reset by `clear`; use default `session_mode = \"fresh\"`",
                    line.start_line, tok.text
                )));
            }
            if tok.quote == QuoteKind::Unquoted && tok.text.len() > 2 && tok.text.starts_with("v_")
            {
                return Err(LammpsError::Runtime(format!(
                    "LAMMPS input script line {} references LAMMPS variable `{}` which is not \
                     reset by `clear`; use default `session_mode = \"fresh\"`",
                    line.start_line, tok.text
                )));
            }
            // Defense in depth: inspect any quoted argument for embedded forbidden commands.
            if tok.quote != QuoteKind::Unquoted {
                let inner_first = tok
                    .text
                    .split_whitespace()
                    .next()
                    .map(str::to_ascii_lowercase);
                if let Some(inner_cmd) = inner_first
                    && FORBIDDEN_COMMANDS.contains(&inner_cmd.as_str())
                {
                    return Err(LammpsError::Runtime(format!(
                        "LAMMPS input script line {} embeds forbidden nested command `{inner_cmd}` \
                         inside a quoted argument; use default `session_mode = \"fresh\"`",
                        line.start_line
                    )));
                }
            }
        }
    }

    Ok(())
}

/// Parse and strictly validate the output of LAMMPS `info variables out overwrite <path>`.
///
/// Fails closed (`Err`) if the expected `Variable information:` header is absent or if any
/// `Variable...` entry line is truncated or malformed (never treating corrupt output as an empty
/// variable table). Returns `Ok(vec)` containing all live variable names (empty only when the
/// header is present and zero variable lines exist).
pub(crate) fn parse_info_variables_output(text: &str) -> Result<Vec<String>, String> {
    let mut saw_header = false;
    let mut vars = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "Variable information:" {
            saw_header = true;
            continue;
        }
        if !trimmed.starts_with("Variable") {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("Variable[") else {
            return Err(format!(
                "malformed LAMMPS `info variables` line '{trimmed}' (expected `Variable[...]: <name>, style = ...`)"
            ));
        };
        let Some((idx_str, after_colon)) = rest.split_once("]:") else {
            return Err(format!(
                "truncated/malformed LAMMPS `info variables` line '{trimmed}' (missing `]:`)"
            ));
        };
        let idx_trimmed = idx_str.trim();
        if idx_trimmed.is_empty() || !idx_trimmed.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!(
                "malformed LAMMPS `info variables` index in line '{trimmed}'"
            ));
        }
        let Some((name_part, meta_part)) = after_colon.split_once(',') else {
            return Err(format!(
                "truncated/malformed LAMMPS `info variables` line '{trimmed}' (missing `, style = ...`)"
            ));
        };
        let name = name_part.trim();
        if name.is_empty() || !meta_part.contains("style") {
            return Err(format!(
                "truncated/malformed LAMMPS `info variables` entry in line '{trimmed}'"
            ));
        }
        vars.push(name.to_owned());
    }
    if !saw_header {
        return Err(
            "LAMMPS `info variables` probe output is missing the expected `Variable information:` header"
                .into(),
        );
    }
    Ok(vars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_stateless_water_script_passes_audit() {
        let clean = r#"
# Comments mentioning if "1 == 1" then "variable seed index 1 2" are ignored
units           real
atom_style      full
boundary        p p p
pair_style      lj/cut/tip4p/long 1 2 1 1 0.1546 3.0
kspace_style    pppm/tip4p 1.0e-4
read_data       water_tip4p.data
pair_coeff      1 1 0.1852 3.1589
minimize        1.0e-4 1.0e-5 50 500
fix             ces_ext all external pf/callback 1 1
fix_modify      ces_ext energy yes
fix             shk all shake 1.0e-4 20 0 b 1 a 1
velocity        all create 300.0 20261201 dist gaussian mom yes rot no
fix             nvt all nvt temp 300.0 300.0 100.0
timestep        1.0
"#;
        validate_script_safe_for_clear_reuse(clean).unwrap();
    }

    #[test]
    fn rejects_nested_if_then_variable_and_continuations() {
        let cases = [
            (
                "nested if..then variable/next",
                "units real\nif \"1 == 1\" then \"variable seed index 1001 2002\" \"next seed\"\n",
                "if",
            ),
            (
                "line-continued if..then",
                "units real\nif \"1 == 1\" &\n  then \"variable s index 1 2\"\n",
                "if",
            ),
            (
                "top-level variable",
                "units real\nvariable seed index 1001 2002\n",
                "variable",
            ),
            (
                "dollar variable expansion",
                "units real\nvelocity all create 300.0 ${seed}\n",
                "${seed}",
            ),
            (
                "v_ variable reference",
                "units real\nfix f1 all addforce v_fx 0.0 0.0\n",
                "v_fx",
            ),
            (
                "run every nested command",
                "units real\nrun 10 every 5 \"variable x equal 1\"\n",
                "run",
            ),
            (
                "fix python/invoke",
                "units real\nfix py all python/invoke 1 post_force my_cb\n",
                "python/invoke",
            ),
            (
                "include external script",
                "units real\ninclude vars.in\n",
                "include",
            ),
            ("jump control flow", "units real\njump SELF loop\n", "jump"),
            ("shell command", "units real\nshell echo hi\n", "shell"),
        ];

        for (label, script, expected) in cases {
            let err = validate_script_safe_for_clear_reuse(script)
                .expect_err(&format!("expected rejection for {label}"));
            let msg = err.to_string();
            assert!(
                msg.contains(expected) && msg.contains("fresh"),
                "{label}: expected `{expected}` and `fresh` in error, got: {msg}"
            );
        }
    }

    #[test]
    fn parses_real_lammps_info_variables_output_and_rejects_broken_lines() {
        let clean = "\nInfo-Info-Info\nVariable information:\n\nInfo-Info-Info\n";
        assert!(parse_info_variables_output(clean).unwrap().is_empty());

        let dirty = "\nVariable information:\nVariable[  0]: seed,             style = index,            def = 1001 2002\nVariable[  1]: temp,             style = equal,            def = 300\n";
        assert_eq!(
            parse_info_variables_output(dirty).unwrap(),
            vec!["seed", "temp"]
        );

        let broken_cases = [
            ("missing header", "no header here\n"),
            (
                "truncated before colon",
                "Variable information:\nVariable[  0\n",
            ),
            (
                "truncated after colon",
                "Variable information:\nVariable[  0]: \n",
            ),
            (
                "truncated before comma",
                "Variable information:\nVariable[  0]: seed\n",
            ),
            (
                "empty variable name",
                "Variable information:\nVariable[  0]: , style = index\n",
            ),
            (
                "corrupt index",
                "Variable information:\nVariable[abc]: seed, style = index\n",
            ),
            (
                "missing style clause",
                "Variable information:\nVariable[  0]: seed, truncated\n",
            ),
            (
                "non-bracket Variable line",
                "Variable information:\nVariable 0: seed\n",
            ),
        ];
        for (label, sample) in broken_cases {
            assert!(
                parse_info_variables_output(sample).is_err(),
                "{label}: malformed/truncated `info variables` output must fail closed, not parse as empty"
            );
        }
    }
}
