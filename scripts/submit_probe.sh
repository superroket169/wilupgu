#!/usr/bin/env bash
# Looks for the cause of `Parent device is lost` on wgpu: runs
# `submit_probe` (src/tests/wgpu.rs) once per case, each in its own
# process, everything in one submit. The GPU may reset during a case: save
# your work first. Results go to target/submit_probe.log.
#
#   long: few matmuls that keep one submit busy longer each step; stops
#         once a submit takes over 8 s.
#   many: many short adds in one submit, which stays brief.
#
# A case that dies where the time is long points to the driver's timeout;
# one that dies while brief points to the dispatch count.
cd "$(dirname "$0")/.." || exit 1
LOG=target/submit_probe.log
FEATURES=cpu,wgpu
: > "$LOG"
cargo test -q --features "$FEATURES" --lib --no-run 2> /dev/null || exit 1

run() {
    local out
    out=$(WILUPGU_PROBE="$1" cargo test -q --features "$FEATURES" --lib \
        submit_probe -- --ignored --exact backends::wgpu::tests::submit_probe --nocapture 2>&1)
    local code=$?
    { echo "=== $1 (exit $code)"; echo "$out"; } >> "$LOG"
    if [ $code -eq 0 ]; then
        grep "^PROBE" <<< "$out"
    else
        echo "PROBE $1: FAILED ($(grep -m1 -iE "lost|panicked|error" <<< "$out"))"
    fi
    return $code
}

# The submit's time, in ms, from a `run` line; 0 if it failed.
ms() { sed -n 's/.*submit done after \([0-9]*\) ms more.*/\1/p' <<< "$1"; }

for count in 1 2 4 8 16 32 64; do
    line=$(run "long 2048 $count") || { echo "$line"; break; }
    echo "$line"
    [ "$(ms "$line")" -gt 8000 ] && break
done
for count in 1000 10000 50000 100000; do
    line=$(run "many $count")
    echo "$line"
done
