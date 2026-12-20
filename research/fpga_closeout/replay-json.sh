#!/usr/bin/env bash
set -euo pipefail
m=$1; k=$2
p=results-fast/$m/$k
python3 verify_netlist.py "$p/netlist.json" "designs/$m/vectors.txt" > "$p/json-replay.log"
