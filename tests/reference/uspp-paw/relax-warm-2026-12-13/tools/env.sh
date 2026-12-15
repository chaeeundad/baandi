W=~/baandi-validation/work/claude-main-relaxwarm-b6df0274
U=~/baandi-validation/work/claude-main-realupf-bb294cf8/pseudo
export RUSTUP_HOME=/home/ec2-user/baandi-validation/toolchain/rustup PATH=/home/ec2-user/baandi-validation/toolchain/cargo/bin:$PATH
export CARGO_HOME=~/baandi-validation/work/claude-main-symc3-da501d8a/cargo-home CARGO_TARGET_DIR=$W/target TMPDIR=$W/tmp BAANDI_TEST_TMP=$W/testtmp CARGO_BUILD_JOBS=4
diskcheck() { local free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); echo "== disk free ${free}G"; if [ "$free" -lt 12 ]; then echo "ABORT: disk free ${free}G < 12G"; exit 3; fi; }
