# Digits v0: verified circuit optimization

This is a downstream experiment on the **two frozen validation finalists** from [the CPU digits pilot](../digits/README.md). It never loads the dataset or opens the final test. Each run emits an original AAG, one MathDiscoveryAI AAG, an ABC baseline AAG when available, and a JSON report with hashes and proof outcomes.

## Methods and proof boundary

- **Original:** the v0 compiler, including its serial fixed-width class score accumulators and argmax.
- **MathDiscoveryAI local:** call the pinned MathDiscoveryAI truth-table compiler for all variable orders of every hidden LUT (at most 24). Pick the smallest reachable AND count, then lowest depth, then lexical order. Keep the ordered readout unchanged. The runner reconstructs the original exactly and extracts each actual hidden cut in original input order. Z3 proves the original and candidate cut equal on every Boolean assignment. With the identical readout wired to the same ordered signals, these cut proofs imply equivalence of the complete output class bits. This is an explicitly compositional check, not a timed-out flat miter called successful.
- **ABC whole-network baseline:** the same original circuit, then `strash; balance; rewrite; refactor; rewrite -z; balance`. ABC CEC and a time-bounded flat Z3 miter are separately reported. A Z3 timeout/unknown is not an UNSAT result. ABC CEC alone does not meet the project’s Z3 acceptance gate. Run times are descriptive, not a matched-budget comparison.
- The optimizer proves equivalence **between circuits**. In the training pilot, the original AAG was checked against the reference integer model on validation rows, not with a full symbolic integer-model proof. AND count and AND depth are AIG metrics, not FPGA or ZK metrics.

## Results on the two frozen classifiers

| Family | Original AND/depth | MathDiscoveryAI local AND/depth | ABC whole-network AND/depth |
|---|---:|---:|---:|
| Threshold-64 | 35,200 / 407 | 35,200 / 407 (0.00% fewer) | 23,034 / 371 (34.56% fewer) |
| LUT-64 | 35,892 / 412 | 35,764 / 412 (0.36% fewer) | 23,735 / 374 (33.87% fewer) |

All 128 hidden-cut Z3 queries returned UNSAT. ABC CEC reported full-network equivalence on both circuits; the original independent flat Z3 queries with a 2.5-second solve budget both returned unknown. The two statuses are not interchangeable. Under the planned Z3-only acceptance gate, the local method is equivalent but misses the 10% reduction target; the larger ABC reductions are a verified-by-ABC baseline and remain unaccepted by the Z3 gate. See [threshold receipt](threshold-report.json) and [LUT receipt](lut-report.json). The next controlled question is whether optimizing the signed accumulation and class selection, not only the hidden LUTs, closes the gap. These are not target FPGA or ZK results.

## Reproduce

Use trusted MathDiscoveryAI `dev/mdai/aig.py` from commit `a5f182cbd4fcdd1e9dd3f15a1bddca7e910b3196`, a system `libz3`, and Berkeley ABC commit `4669be7aff551411bb05fe724389300818625205` for the ABC comparison. From the Lorenzo repository root:

```sh
export MDAI_AIG=/path/to/MathDiscoveryAI/dev/mdai/aig.py
python -m unittest -v research.circuit_opt.test_optimizer
python -m research.circuit_opt.optimizer research/digits/models/lut-64-s23.json \
  --mdai-aig "$MDAI_AIG" --abc /path/to/abc --z3-timeout-ms 10000 --output /tmp/lorenzo-lut-opt
python -m research.circuit_opt.optimizer research/digits/models/threshold-64-s37.json \
  --mdai-aig "$MDAI_AIG" --abc /path/to/abc --z3-timeout-ms 10000 --output /tmp/lorenzo-threshold-opt
```

Regenerate the circuit files locally from these pinned checkpoints. Reports are committed; large AAG files are not. For the local method only, omit `--abc`.

## Review follow-up: optimize the output head and replay the final artifacts

The hidden stage accounts for roughly 2% of the original AND gates. Local LUT search touches only that stage; it is not a realistic way to reach the 10% end-to-end reduction target here. The fixed-width readout is the main opportunity.

| Family | Original AND/depth | Balanced sums only | Balanced sums + ordered winner tree | ABC baseline AND/depth |
|---|---:|---:|---:|---:|
| Threshold-64 | 35,200 / 407 | 27,232 / 254 | 27,217 / 129 | 23,034 / 371 |
| LUT-64 | 35,892 / 412 | 27,805 / 254 | 27,790 / 129 | 23,735 / 374 |

The architecture change crosses 10% on both frozen classifiers without changing training, weights, accumulator width, or class tie policy. ABC still uses fewer ANDs; the balanced design is shallower in this AIG representation. The independent flat Z3 comparison of the ABC variants remained unknown when rerun with a 10-second solver budget; ABC CEC and replay are separate evidence. No inference latency, place-and-route, or ZK result is inferred.

The [balanced receipt](balanced-results.json) includes Z3 checks of the emitted generic adder and score/index merge against independent bit-vector formulas, ordered merge schedules, and the argument that addition modulo the fixed width is associative. The model's score bounds rule out signed overflow, and each equal-score merge chooses the lower-index block. Those local checks and the composition argument are distinct from a one-shot symbolic proof over the serialized 64-input file.

The [threshold replay](threshold-replay.json) and [LUT replay](lut-replay.json) bind the SHA-256 of each actual re-read AAG to its observed comparison against the integer model. Per AAG: 360 fixed validation rows and 3,074 fixed generated sparse/uniform/dense and extreme inputs. This is additional evidence against serialization/wiring errors but is not a formal equivalence proof. The final test remains unscored.

```sh
python -m research.circuit_opt.balanced --mdai-aig "$MDAI_AIG" --output /tmp/lorenzo-balanced --receipt /tmp/lorenzo-balanced.json
# Generate reference, MDAI, and ABC with the commands above into the named directories.
cp /tmp/lorenzo-balanced/lut/balanced.aag /tmp/lorenzo-lut-opt/
cp /tmp/lorenzo-balanced/threshold/balanced.aag /tmp/lorenzo-threshold-opt/
python -m research.circuit_opt.replay --family lut --mdai-aig "$MDAI_AIG" --circuits /tmp/lorenzo-lut-opt --output /tmp/lut-replay.json
python -m research.circuit_opt.replay --family threshold --mdai-aig "$MDAI_AIG" --circuits /tmp/lorenzo-threshold-opt --output /tmp/threshold-replay.json
```

## Matched ABC comparison on both readout shapes

The same one-pass ABC recipe, ABC source revision, frozen checkpoint and
input/output contract are used for both readout shapes. Only the readout
structure changes. The runner verifies both pre-ABC AAG digests against
the existing receipts, then reconstructs and re-reads each emitted AAG.
The outputs in the JSON receipt are compared against the integer model
on the same validation and generated rows as before. It does not retrain,
select a different checkpoint, or score the final test.

| Family | Serial before ABC | Serial after ABC | Balanced before ABC | Balanced after ABC | Fewer ANDs vs serial after ABC | Lower depth vs serial after ABC |
|---|---:|---:|---:|---:|---:|---:|
| Threshold-64 | 35,200 / 407 | 23,034 / 371 | 27,217 / 129 | **8,120 / 117** | 64.75% | 68.46% |
| LUT-64 | 35,892 / 412 | 23,735 / 374 | 27,790 / 129 | **8,554 / 119** | 63.96% | 68.18% |

Values are reachable AND gates / AND depth. The balanced source gave ABC
a better result on both metrics for **these frozen models and this recipe**.
Both serial-ABC AAG hashes reproduce the previous baseline exactly. A repeat
of the recipe reproduced all four canonical post-ABC AAGs byte-for-byte. Across
eight serialized AAGs there were **0 / 27,472** prediction disagreements
(360 validation and 3,074 generated inputs per AAG). See the
[comparison receipt](abc-balanced-results.json).

ABC CEC compares each ABC output with its own input. The separate flat
Z3 queries compare serial vs balanced and each input vs its ABC output.
All four CEC checks reported equivalence; all six flat Z3 queries returned
`unknown` with a 10-second solver budget. The Z3-only acceptance gate is
still unmet for the ABC outputs. The small-model Z3
regression covers the whole class-output circuit, versus the original
compiler, for both alternate readout modes. It includes mixed threshold/LUT
units, a signed tie across the tournament, and flipped output bits that must
produce SAT.

Reproduce with the pinned parser and ABC above, from a clean output directory:

```sh
export MDAI_AIG=/path/to/MathDiscoveryAI/dev/mdai/aig.py
python -m unittest -v research.circuit_opt.test_balanced research.circuit_opt.test_abc_balanced
python -m research.circuit_opt.abc_balanced --mdai-aig "$MDAI_AIG" \
  --abc /path/to/abc --abc-timeout 60 --z3-timeout-ms 10000 \
  --output /tmp/lorenzo-abc-balanced
```

For the recorded run, ABC was built from the pinned source with
`make ABC_USE_NO_READLINE=1 OPTFLAGS=-O1`. ABC executable hashes are
build-specific. ABC embeds a timestamp in binary AIGER comments; compare
canonical AAG hashes across runs, not raw ABC output binary hashes. None of
these metrics measure FPGA timing or device resources.

## Readout cut pilot (AI-proposed vs. fixed rules)

See [matched search and ABC results](readout-cut-pilot.md). The fixed
Shannon rules remain a competitive baseline; the four AI-proposed rules
did not have a consistent advantage under a stronger ABC recipe.

## FPGA closeout: speed and area diverged

See the [FPGA closeout and reproduction instructions](../fpga_closeout/README.md).
Balanced + ABC used more logic cells but achieved higher estimated internal
clock frequency than the ordinary signed Verilog baseline on both frozen
digits models. This FPGA comparison does not include a completed serial + ABC
arm and is not the matched AIG gate-count comparison above.
