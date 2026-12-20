#!/usr/bin/env bash
set -euo pipefail
m=$1
k=$2
p=designs/$m/$k
o=results-fast/$m/$k
mkdir -p "$o"
yosys -Q -T -p "read_verilog $p.v; synth_ecp5 -noabc9 -top top -json $o/netlist.json; write_verilog -noattr $o/mapped.v" > "$o/synth.log" 2>&1
iverilog ${IVL_DIR:+-B"$IVL_DIR"} -g2012 -s bench -o "$o/rtl.vvp" bench.v "$p.v"
vvp "$o/rtl.vvp" +vectors="designs/$m/vectors.txt" > "$o/rtl-replay.log"
iverilog ${IVL_DIR:+-B"$IVL_DIR"} -g2012 -s bench -I"${YOSYS_DATA:?}/ecp5" -o "$o/mapped.vvp" bench.v "$YOSYS_DATA/ecp5/cells_sim.v" "$o/mapped.v"
vvp "$o/mapped.vvp" +vectors="designs/$m/vectors.txt" > "$o/mapped-replay.log"
