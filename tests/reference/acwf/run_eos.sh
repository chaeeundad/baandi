#!/usr/bin/env bash
# Run the ACWF EOS inputs written by make_inputs.py: one BAANDI MPI job per
# structure-volume input, sequential by default.
#
#   BAANDI=/abs/target/release/baandi NP=8 bash tests/reference/acwf/run_eos.sh RUN
#
# RUN is the make_inputs.py output directory (it holds jobs.txt). For every
# line <rel>/input.toml the job writes <RUN>/<rel dir>/out/{results.json,
# stdout.log, stderr.log, rc, wall_s}. A job whose out/rc is 0 is skipped on a
# rerun (resume); failed jobs are retried only with RETRY_FAILED=1.
#
# Environment (defaults in brackets):
#   BAANDI       BAANDI binary built with --features mpi [target/release/baandi]
#   NP           MPI ranks per job [8]   (one thread per rank: inputs keep scf.threads = 1)
#   MPIRUN       launcher [mpirun]
#   MPI_ARGS     extra launcher args [--map-by core --bind-to core]; an empty value is kept
#   JOBS         concurrent jobs [1]; with JOBS>1 set MPI_ARGS so that jobs do not
#                share cores (for example --bind-to none, or per-job cpu sets)
#   RETRY_FAILED rerun jobs whose rc is non-zero [0]
#   SIG_DIR      if set: writes $SIG_DIR/$TASK_ID.started|done|failed (one line:
#                time, rc, result path, failed count) as for every dev08 request
#   TASK_ID      signal name [acwf-eos]
set -u
RUN=${1:?usage: run_eos.sh RUN_DIR}
RUN=$(cd "$RUN" && pwd)
BAANDI=${BAANDI:-target/release/baandi}
NP=${NP:-8}
MPIRUN=${MPIRUN:-mpirun}
MPI_ARGS=${MPI_ARGS---map-by core --bind-to core}
JOBS=${JOBS:-1}
RETRY_FAILED=${RETRY_FAILED:-0}
TASK_ID=${TASK_ID:-acwf-eos}
export BAANDI NP MPIRUN MPI_ARGS RETRY_FAILED RUN

signal() { # kind rc
  [ -n "${SIG_DIR:-}" ] || return 0
  mkdir -p "$SIG_DIR"
  echo "$(date -u +%FT%TZ) rc=$2 result=$RUN failed=${3:-0}" > "$SIG_DIR/$TASK_ID.$1"
}

one() {
  rel=$1
  dir="$RUN/$(dirname "$rel")"
  out="$dir/out"
  if [ -f "$out/rc" ]; then
    prev=$(cat "$out/rc")
    if [ "$prev" = 0 ] || [ "$RETRY_FAILED" != 1 ]; then return 0; fi
  fi
  mkdir -p "$out"
  start=$(date +%s)
  # shellcheck disable=SC2086
  "$MPIRUN" -np "$NP" $MPI_ARGS "$BAANDI" run "$dir/input.toml" --output-dir "$out" \
    < /dev/null > "$out/stdout.log" 2> "$out/stderr.log"
  # stdin from /dev/null: mpirun otherwise reads the job list of the calling
  # loop (sequential path) or of xargs and only the first job runs.
  rc=$?
  echo $(( $(date +%s) - start )) > "$out/wall_s"
  echo "$rc" > "$out/rc"
  echo "$(date -u +%FT%TZ) rc=$rc $(cat "$out/wall_s")s $rel"
}
export -f one

[ -x "$BAANDI" ] || { echo "BAANDI binary not found: $BAANDI" >&2; exit 2; }
[ -f "$RUN/jobs.txt" ] || { echo "no $RUN/jobs.txt (run make_inputs.py)" >&2; exit 2; }
signal started 0
{
  if command -v sha256sum >/dev/null; then bsha=$(sha256sum "$BAANDI" | cut -d' ' -f1); else bsha=$(shasum -a 256 "$BAANDI" | cut -d' ' -f1); fi
  echo "$(date -u +%FT%TZ) binary $BAANDI sha256 $bsha"
  echo "baandi_version $("$BAANDI" --version 2>&1 | head -1)"
  echo "host $(hostname) np=$NP jobs=$JOBS mpi_args=$MPI_ARGS"
  echo "load_before $(uptime)"
} >> "$RUN/run-record.txt"
if [ "$JOBS" -gt 1 ]; then
  xargs -P "$JOBS" -I{} bash -c 'one "$@"' _ {} < "$RUN/jobs.txt"
else
  while IFS= read -r rel; do one "$rel"; done < "$RUN/jobs.txt"
fi
echo "load_after $(uptime)" >> "$RUN/run-record.txt"
failed=0
while IFS= read -r rel; do
  rcf="$RUN/$(dirname "$rel")/out/rc"
  if [ ! -f "$rcf" ] || [ "$(cat "$rcf")" != 0 ]; then failed=$((failed + 1)); fi
done < "$RUN/jobs.txt"
echo "finished: $(wc -l < "$RUN/jobs.txt" | tr -d " ") jobs, $failed not successful" | tee -a "$RUN/run-record.txt"
if [ "$failed" = 0 ]; then signal done 0 0; else signal failed 1 "$failed"; fi
[ "$failed" = 0 ]
