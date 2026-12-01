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

All 128 hidden-cut Z3 queries returned UNSAT. ABC CEC reported full-network equivalence on both circuits; the independent flat Z3 queries with a 2.5-second solve budget both returned unknown. The two statuses are not interchangeable. Under the planned Z3-only acceptance gate, the local method is equivalent but misses the 10% reduction target; the larger ABC reductions are a verified-by-ABC baseline and remain unaccepted by the Z3 gate. See [threshold receipt](threshold-report.json) and [LUT receipt](lut-report.json). The next controlled question is whether optimizing the signed accumulation and class selection, not only the hidden LUTs, closes the gap. These are not target FPGA or ZK results.

## Reproduce

Use trusted MathDiscoveryAI `dev/mdai/aig.py` from commit `a5f182cbd4fcdd1e9dd3f15a1bddca7e910b3196`, a system `libz3`, and Berkeley ABC commit `4669be7aff551411bb05fe724389300818625205` for the ABC comparison. From the Lorenzo repository root:

```sh
export MDAI_AIG=/path/to/MathDiscoveryAI/dev/mdai/aig.py
python -m unittest -v research.circuit_opt.test_optimizer
python -m research.circuit_opt.optimizer research/digits/models/lut-64-s23.json \
  --mdai-aig "$MDAI_AIG" --abc /path/to/abc --output /tmp/lorenzo-lut-opt
python -m research.circuit_opt.optimizer research/digits/models/threshold-64-s37.json \
  --mdai-aig "$MDAI_AIG" --abc /path/to/abc --output /tmp/lorenzo-threshold-opt
```

Regenerate the circuit files locally from these pinned checkpoints. Reports are committed; large AAG files are not. For the local method only, omit `--abc`.
