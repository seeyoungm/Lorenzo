# Lorenzo → MathDiscoveryAI circuit contract (`lorenzo-aig/v0`)

The initial exporter is dependency-free on Python 3.10+. It accepts a closed JSON schema for a single hidden layer. Only the listed fields in the example are accepted.

- `input_count` is 1–64; `units` is 1–64. Input indices are zero-based. For the planned digits pilot, the 64 input wires will be row-major pixels thresholded at 8 on the original 0–16 scale. Binarization is outside the circuit.
- Each unit consumes one to four distinct input positions. A threshold unit returns 1 iff the sum of its selected 0/1 bits times signed ±1 weights is at least `threshold`. A LUT unit returns `table[sum(bit[j] * 2**j)]`; the first listed input is the low bit.
- Readout rows correspond to classes indexed 0–9 (two to ten rows); each row has one signed four-bit weight per unit and one signed eight-bit bias. Width is explicit (2–16 bits); the exporter rejects a bias/weights range that can overflow the signed accumulator even under independent hidden bits. Two's-complement ordering is used. The class with the highest sum wins; equal scores keep the smallest index. Outputs are class index bits, low bit first. The width is ceil(log2(class count)).
- Export yields ASCII `reference.aag` (combinational, no latches) and `manifest.json` (compiler version, hashes, physical port order, bit semantics and reachable AND count/depth). The original model JSON belongs with the bundle. Source checkpoint, preprocessing identity, split hash and seeds will be carried by a separate training receipt once there is a trained model; this manual fixture has none. The emitter uses deterministic structural hashing and removes unused ANDs, but is not a circuit minimizer.

## Independent small-circuit replay

Use the trusted MathDiscoveryAI source at commit `a5f182cbd4fcdd1e9dd3f15a1bddca7e910b3196`:

```sh
python -m lorenzo_circuit export examples/threshold-lut.json --output /tmp/lorenzo-demo
python -m lorenzo_circuit verify-small examples/threshold-lut.json \
  /tmp/lorenzo-demo/reference.aag --mdai-aig /path/to/MathDiscoveryAI/dev/mdai/aig.py --receipt /tmp/lorenzo-demo/verification.json
```

`verify-small` refuses inputs wider than 8 bits. It returns `exhaustive_equivalent` when every assignment matches, or `sat` plus a counterexample and exit 1 for a mismatch. The verified parser bytes must match their pinned SHA-256 before execution. The optional sidecar binds the exact model, emitted AAG, and parser hashes to the verification result; compare the model and AAG hashes to the manifest before accepting it. Export-only manifests retain `proof_status: not_checked`; a verification never mutates these expected source hashes. It compares the ordered class output, not training accuracy. The example checks 16 assignments and has 130 reachable ANDs at depth 30. The unit suite also covers 32 × 256 synthetic input assignments, signed scores, ties, and a deliberately changed output. These are not accuracy results.

## Local optimizer and proposed handoff

The local adapter (see [pilot](../research/circuit_opt/README.md)) emits `mdai.aag` and `report.json`; no remote service integration is claimed. In a future standalone handoff, MathDiscoveryAI will return `optimized.aag` and `report.json`, preserving port widths and order. Record input/output SHA-256 values, source and optimized reachable gate counts/depth, solver and optimizer versions, elapsed times, verification outcome, and counterexample for SAT. For large inputs, use a Z3 disagreement check against the independent integer model and a second between the original and optimized AAG. Only UNSAT in both proves the full chain. Unknown/timeouts do not pass. FPGA LUT mapping and ZK constraint counts are separate measurements, not inferred from AIG size.
