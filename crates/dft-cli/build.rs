use std::{
    path::{Path, PathBuf},
    process::Command,
};

fn capture(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn is_hex_40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn detect_git_state(git_commit: &str) -> &'static str {
    if !is_hex_40(git_commit) {
        return "unknown";
    }
    let inside = capture("git", &["rev-parse", "--is-inside-work-tree"]);
    if inside != "true" {
        return "unknown";
    }
    let root_str = capture("git", &["rev-parse", "--show-toplevel"]);
    if root_str == "unknown" {
        return "unknown";
    }
    let root = Path::new(&root_str);
    let tracked = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .current_dir(root)
        .output();
    let untracked_code = Command::new("git")
        .args([
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "crates",
            "Cargo.toml",
            "Cargo.lock",
        ])
        .current_dir(root)
        .output();
    match (tracked, untracked_code) {
        (Ok(t), Ok(u)) if t.status.success() && u.status.success() => {
            let has_untracked_rust = String::from_utf8_lossy(&u.stdout).lines().any(|line| {
                let path = line.get(3..).unwrap_or("").trim();
                path.ends_with(".rs")
                    || path.ends_with("/Cargo.toml")
                    || path == "Cargo.toml"
                    || path == "Cargo.lock"
            });
            if !t.stdout.is_empty() || has_untracked_rust {
                "dirty"
            } else {
                "clean"
            }
        }
        _ => "unknown",
    }
}

fn watch_rust_sources(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if matches!(name, "target" | ".git" | "node_modules") {
                continue;
            }
            watch_rust_sources(&path);
        } else if path.is_file() {
            let ext = path.extension().and_then(|e| e.to_str());
            let name = path.file_name().and_then(|n| n.to_str());
            if ext == Some("rs") || name == Some("Cargo.toml") {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
        let workspace_root = Path::new(&manifest_dir).join("../..");
        for rel in ["Cargo.toml", "Cargo.lock"] {
            let p = workspace_root.join(rel);
            if p.is_file() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
        let crates_dir = workspace_root.join("crates");
        if crates_dir.is_dir() {
            watch_rust_sources(&crates_dir);
        }
    }
    // Worktrees keep HEAD, index, and branch refs in different git directories.
    for name in [
        "HEAD".to_owned(),
        capture("git", &["symbolic-ref", "-q", "HEAD"]),
        "packed-refs".to_owned(),
        "index".to_owned(),
    ] {
        if name == "unknown" {
            continue;
        }
        let path = capture("git", &["rev-parse", "--git-path", &name]);
        if path != "unknown" {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    let git_commit = capture("git", &["rev-parse", "HEAD"]).to_ascii_lowercase();
    let git_state = detect_git_state(&git_commit);
    println!("cargo:rustc-env=DFT_GIT_COMMIT={git_commit}");
    println!("cargo:rustc-env=DFT_GIT_STATE={git_state}");

    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| {
            k.strip_prefix("CARGO_FEATURE_")
                .map(|f| f.to_ascii_lowercase().replace('_', "-"))
        })
        .filter(|f| f != "default")
        .collect();
    features.sort();
    features.dedup();
    println!("cargo:rustc-env=DFT_CARGO_FEATURES={}", features.join(","));

    println!(
        "cargo:rustc-env=DFT_TARGET={}",
        std::env::var("TARGET").unwrap_or_else(|_| "unknown".into())
    );
    println!(
        "cargo:rustc-env=DFT_PROFILE={}",
        std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into())
    );

    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    println!(
        "cargo:rustc-env=DFT_RUSTC_VERSION={}",
        capture(&rustc, &["--version"])
    );
}
