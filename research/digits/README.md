# Lorenzo circuit pilot · Week 2 · validation only

**Outcome:** Both directly trained Boolean-neuron designs export correctly on the validation rows. LUTs fit the same 1-bit images better than signed threshold units, but neither matches the conventional same-width ReLU control. The models with this first, unoptimized compiler are large and deep. This is a checkpoint for exact optimization, not an inference speed claim.

## Results

Values for accuracy are means over three paired seeds. AND/depth show the per-seed range, not a single chosen model. Time is median training wall time excluding setup, validation and export; this is not inference latency.

| Width | Family | Validation accuracy | Reachable ANDs | Depth | Nonzero head weights | Accumulator | Train (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 32 | signed threshold | 75.19% | 15,834–16,789 | 294–300 | 284–294/320 | 10-bit | 0.63 |
| 32 | directly trained LUT4 | 87.96% | 15,981–16,808 | 301–303 | 286–298/320 | 10-bit | 0.39 |
| 32 | dense floating ReLU, same binary input | 93.61% | — | — | — | — | 0.26 |
| 64 | signed threshold | 86.20% | 33,885–35,891 | 386–407 | 532–564/640 | 11-bit | 0.84 |
| 64 | directly trained LUT4 | 90.83% | 35,892–37,307 | 400–412 | 566–574/640 | 11-bit | 0.29 |
| 64 | dense floating ReLU, same binary input | 93.98% | — | — | — | — | 0.35 |

32/64 are hidden neuron counts. A LUT neuron can choose any of 16 output bits independently based on the four connected 0/1 input pixels; a threshold neuron learns four ±1 signs and one integer cutoff. The wires are paired across the two Boolean models; the dense ReLU is a practical quality reference, **not** a parameter-count- or fan-in-matched isolation of quantization. The 4-input wires are seeded using a train-only variation weighting and remain frozen. The comparison used one CPU and no external API.

The readout and hidden units were discretized **during** training (straight-through gradients); validation scores are exact integer accumulation with the lowest-class tie rule. The accumulator width is fixed by width 32/64, not chosen per checkpoint. Recomputing on all 360 validation images across all twelve exported models gave **0/4,320** disagreements between learned integer software prediction and independently parsed AAG, with additional direct checks against the parser's scalar evaluator. This is observed validation replay, not a proof over all 2^64 inputs.

## Frozen Week 3 inputs

Select best mean validation width separately for each family, breaking ties toward smaller width. From selected width, take the median-validation seed (ascending correct count, then seed), *not* the best seed. Only models with zero validation export errors can qualify.

| Family | Frozen model | Validation | Reachable ANDs / depth |
|---|---|---:|---:|
| Threshold | `models/threshold-64-s37.json` | 310/360 (86.11%) | 35,200 / 407 |
| LUT4 | `models/lut-64-s23.json` | 328/360 (91.11%) | 35,892 / 412 |

`finalists.json` binds each checkpoint to its AAG SHA-256 and the split/protocol receipts. No AAG binaries or huge graphs are checked in here; regenerate from the exact JSON. Under matched width, reported variation and gain should be read as this benchmark's validation result only, not generalization.

## What was and was not used

- This bundled 8×8 digit dataset contains 1,797 rows; pixels are binarized row-major using `value >= 8` on the 0–16 scale. Class labels are 0–9.
- The deterministic stratified row split is 1,077 train / 360 validation / 360 final. Final labels are used only for stratification inside the splitter. The train/eval part of the runner cannot see final images or label arrays because the split helper only returns their indices. Final test remains completely unscored and is not in this research receipt. This is a newly fixed split of a familiar dataset, not an external holdout with guaranteed provenance across other studies.
- The train split has 1,059 unique binary inputs; validation has 358. No conflicting labels within either split, so the observed collision ceiling is 100% on each; not a population guarantee. **11/360** validation inputs duplicate a training binary pattern; all have the same observed label. The split is disjoint by original row, not by every distinct bit pattern. No selection uses the post-freeze diagnostic.
- Post-freeze LUT audit: 442 of the chosen checkpoint's 1,024 table bits changed relative to random initialization. All 64 learned tables differ from every allowed ±1 signed-threshold template even on their respective observed training addresses (66 unique templates exhaustively enumerated). This is a direct-fit LUT model, not a threshold-to-LUT conversion. It is not a claim that all changed bits were necessary.

## Reproduce

Run from repository root with Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0 and threadpoolctl. Obtain MathDiscoveryAI's `dev/mdai/aig.py` from the verified reference (commit `a5f182cbd4fcdd1e9dd3f15a1bddca7e910b3196`); the version used here hashes to `7e869748a1b04d2f45a681286263d9cdf2a9c20d66ba7a403797fb1836fa65a1`.

```sh
python research/digits/train.py --mdai-aig /path/to/MathDiscoveryAI/dev/mdai/aig.py --output /tmp/lorenzo-digits-replay
python -m lorenzo_circuit export research/digits/models/lut-64-s23.json --output /tmp/lorenzo-lut-aig
python research/digits/audit.py
```

The parser digest is now enforced before the trainer executes its bytes. The original frozen receipts are intentionally preserved; this loader-only change alters the runner hash, not the trained checkpoint hashes. The initial runner and protocol SHA-256 values, parser identity, split and all per-seed metrics are in `results.json`. Handshake boundaries: final held-out accuracy, target hardware mapping and inference latency are still unmeasured. AIG AND/depth are synthesis-unit proxies. Reducing them must not be described as a measured FPGA or CPU speedup.
