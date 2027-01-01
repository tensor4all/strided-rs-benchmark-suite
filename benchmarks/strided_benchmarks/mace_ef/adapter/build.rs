//! Record what was compiled: the llmlip revision and the compiler.

use std::process::Command;

fn output(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "unknown".into(), |s| s.trim().to_string())
}

fn main() {
    let root = "../../../../target/mace-ef/llmlip.rs";
    println!("cargo:rerun-if-changed={root}/.git/HEAD");
    println!("cargo:rerun-if-changed=build.rs");
    let revision = output("git", &["-C", root, "rev-parse", "HEAD"]);
    println!("cargo:rustc-env=LLMLIP_REVISION={revision}");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    println!(
        "cargo:rustc-env=RUSTC_VERSION={}",
        output(&rustc, &["--version"])
    );
    let target = std::env::var("TARGET").unwrap_or_default();
    println!("cargo:rustc-env=BUILD_TARGET={target}");
}
