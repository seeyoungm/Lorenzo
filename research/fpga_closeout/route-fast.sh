#!/usr/bin/env bash
set -euo pipefail
m=$1; k=$2; seed=$3
dir=results-fast/$m/$k
test -s "$dir/netlist.json"
exec 7>"$dir/seed-$seed.lock"
flock 7
if test -s "$dir/seed-$seed.json" && grep -q "Program finished normally" "$dir/seed-$seed.log"; then exit 0; fi
"${NEXTPNR:-nextpnr-ecp5}" --25k --package CABGA381 --speed 6 --out-of-context \
  --json "$dir/netlist.json" --freq 25 --timing-allow-fail --seed "$seed" --threads 1 \
  --report "$dir/seed-$seed.json" > "$dir/seed-$seed.log" 2>&1
