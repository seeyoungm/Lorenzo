# Lorenzo R07: fold two opposite hinges into one absolute value

**Result:** A branch-free model was faster in this pilot, but it did not meet the prespecified accuracy gate on either benchmark. Do not replace fixed64.

The real-arithmetic identity `ReLU(z) + ReLU(-z) = |z|` folds a tied pair with opposite input weights/biases and equal output weights. An expanded model with 96 tied ReLU units becomes 48 affine features followed by absolute values, with one dense output layer. No confidence score, input-dependent branch, gather/scatter, or second pass. This does **not** convert an arbitrary ReLU network: it restricts the two sides of each hinge to equal magnitude and opposite slopes. Absolute-value activations are not claimed as novel.

| Dataset | ReLU64 accuracy | ReLU48 accuracy | Fold48 accuracy | Fold48 minus ReLU64, paired 95% interval (pp) | Batch 128 median, ReLU64 / ReLU48 / Fold48 |
|---|---:|---:|---:|---:|---:|
| Digits | 97.11% | 96.89% | 97.02% | −0.09 pp [−0.80, +0.62] | 36.58 / 29.81 / 27.52 µs |
| Wisconsin tabular | 97.48% | 97.90% | 95.94% | −1.54 pp [−4.06, +0.56] | 23.48 / 19.53 / 17.22 µs |

- Fold48 beat ReLU64 on both median and p95 of timing-block means in all six dataset/batch summaries in this run. Digits batch 128 p95: 41.69 → 36.77 µs. But ReLU48 nearly matched Fold48's digits p95 (36.74 µs), so a large part of the measured gain is attributable to width rather than to the new feature. Both narrow models have 25% fewer dense multiply-accumulates than ReLU64 at a given input/output size.
- Fold48 did not meet the prespecified quality gate: on digits the worst seed lost 0.89 pp and the paired lower interval limit was −0.80 pp, beyond −0.50 pp; on the tabular benchmark even mean accuracy fell by 1.54 pp. The interval describes conditional test-row resampling, not clustering by source and not variation across new training samples.
- Paired results: on digits Fold48 alone was right 22 times, ReLU64 alone 24; on tabular data 6 vs 17. These are seed-by-record counts, not independent observations. There are 450 and 143 unique test records; all were used in earlier studies.
- The expanded and folded forms had **0/2,965** class disagreements. Max observed float64 logit delta: 2.14e-14. This validates the conversion empirically on these records; IEEE rounding does not guarantee bit-identical logits or identical tie decisions for arbitrary inputs.

## Reproduce

On Linux, with Python 3, NumPy 2.3.5 and scikit-learn 1.8.0, from this directory:

```sh
python -m unittest -v test_r07
python run_r07.py --output /tmp/lorenzo-r07-replay.json
```

The R04 runner/protocol are in the parent folder in the PR. For a relocated copy pass `--reference /path/to/r03-r05` when running the experiment. Runs pin a core when supported and restrict BLAS to one thread; latency will vary across machines. The protocol is frozen in `protocol.json`; `results.json` records per-seed timings and predictions from both paths and both controls.

**Next question:** Can a mixture of ordinary hinges and symmetric folded pairs retain the small-width speed without the accuracy penalty? Treat ReLU48 as a required width-matched control. Tune on validation only and use a separate holdout before making a general claim.
