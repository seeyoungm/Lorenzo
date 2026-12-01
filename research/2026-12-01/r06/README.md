# Lorenzo R06 · Fused native certificate

**Result:** Moving the decision check into one C pass made the conditional model meaningfully faster than its original NumPy implementation, but the simpler fixed-width model is still faster. Keep this as a research result, not a default runtime change.

The R04 network predicts with 32 hidden units first, then optionally computes a bounded correction with another 96. The original verifier used NumPy argmax, partition and multiple reductions. This implementation keeps the top two scores and the winning index in registers in one scan (float32/float64, strict guard, no fast-math). It uses the same R04 model, same seeds, deterministic retraining, same splits/hyperparameters and same preprocessing; float32 tests cast the trained parameters and input before inference rather than retraining. The direct fixed64 model was independently trained using the same R04 protocol.

## What changed

- **Isolated check:** digits float64, batch 128: NumPy p50/p95 **29.77/41.98 µs**, C path including the Python wrapper **6.32/9.66 µs** (4.71× and 4.35× speedups).
- **Overall prediction:** for that same workload, original NumPy conditional **73.44/132.23 µs** → fused check plus conditional prediction **46.94/73.08 µs**, down **36%/45%**. Same model always computing the tail: **79.41/113.06 µs**. The separately trained fixed64 still won at **37.87/56.99 µs**.
- **Consistency:** native p50 *and* p95 beat NumPy selective in all 12 dataset × dtype × batch aggregates but lost both metrics to fixed64 in all 12. Results include timings across individual seeds in `results.json`.
- **Correctness:** **0/11,860** class disagreements against full evaluation of the same dtype/weights across clean and the middle R05 corruption, both dtypes, and five seeds. Also no certification-flag changes vs NumPy on these rows. There are 593 distinct underlying test records (450+143), reused across seed, dtype, condition. The additional 309,120 resampled timing decisions per conditional route gave zero differences as well and are not independent evidence.
- **Clean absolute accuracy:** digits 97.33% vs fixed64 97.11%; tabular 97.90% vs fixed64 97.48%, same for both dtypes here. Mean differences passed the −0.5 percentage point threshold; only 4/5 seeds in each domain/dtype passed. No candidate clears the combined accuracy and latency gate.

### End-to-end CPU time in µs per batch (p50/p95)

| Dataset | dtype | Batch size | Fixed64 | Original NumPy selective | Native selective | Same-model full |
|---|---|---:|---:|---:|---:|---:|
| Digits | float64 | 1 | 5.58/10.85 | 18.48/43.78 | 10.51/20.75 | 11.83/18.64 |
| Digits | float64 | 32 | 13.37/19.79 | 41.46/59.11 | 28.57/50.58 | 27.83/41.69 |
| Digits | float64 | 128 | 37.87/56.99 | 73.44/132.23 | 46.94/73.08 | 79.41/113.06 |
| Digits | float32 | 1 | 5.14/5.58 | 18.61/33.72 | 10.31/17.98 | 11.29/16.09 |
| Digits | float32 | 32 | 10.09/15.17 | 39.44/51.02 | 26.06/37.16 | 21.17/26.96 |
| Digits | float32 | 128 | 24.35/36.10 | 64.89/99.13 | 38.32/62.67 | 49.38/73.74 |
| Tabular | float64 | 1 | 5.13/6.71 | 18.18/38.37 | 10.44/18.35 | 11.09/20.05 |
| Tabular | float64 | 32 | 9.88/15.02 | 37.94/65.17 | 25.88/47.46 | 20.50/39.16 |
| Tabular | float64 | 128 | 23.42/31.33 | 58.76/82.73 | 35.75/49.03 | 48.22/56.16 |
| Tabular | float32 | 1 | 4.91/7.26 | 18.28/31.78 | 10.14/23.21 | 10.81/18.93 |
| Tabular | float32 | 32 | 8.05/18.07 | 36.79/57.08 | 24.81/44.04 | 17.22/31.87 |
| Tabular | float32 | 128 | 16.35/25.22 | 56.44/89.36 | 31.66/54.10 | 33.72/50.47 |

Median across five seed-specific percentiles; each one uses 96 paired randomized-order blocks, 5 calls per block. p95 is the p95 of short block means (not an online service p95). Input tensors are resident and preprocessing/I/O are excluded. One Linux x86_64 CPU core, one NumPy/BLAS thread. This does not imply deployment, GPU, energy, or cross-hardware performance.

## Guard and test contract

For a fixed prefix vector, if the two largest scores differ by strictly more than twice the residual radius, even the worst permissible corrections cannot change the first-place class in real arithmetic. We add a dtype-sized numerical buffer, do not certify ties, and force fallback if *any* input score is nonfinite or the computed margin/guard is nonfinite. The full evaluator still has NumPy's behavior on invalid values and makes no correctness claim about NaN/Inf inputs. The bound is about agreement with the same model, not predicting the true label. The use of different BLAS batch shapes on partially routed rows can change numerical accumulation in principle; the reported zero disagreements are measured, not a universal bitwise claim. A nonstandard fast-math build is not supported.

The seven tests cover strict threshold/nextafter/ties, NaN/Inf regardless of class, signed zero, tiny and extreme values, alternate radius consistency, noncontiguous/misaligned input, dtype rejection and native-vs-NumPy verifier behavior on finite random data. Rounded extreme-correction box corners are exhaustively tested for many sampled four-class rows.

## Reproduce

Linux with `cc` (C11), Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0 and scikit-learn dependencies. From this directory with the R03–R05 reference in the parent directory:

```sh
./build.sh
python -m unittest -v test_r06.py
python run_r06.py
```

The runner can also use `python run_r06.py --reference /path/to/R03-R05`; exact prior protocol SHA verified and sources hashed. The testing path defaults to the enclosing PR layout (parent) or the sibling cloud folder `December-Lorenzo`. The reproduction writes timings to `results.json`; exact latencies will differ. Compiled binaries are not committed. No required network calls or dataset downloads.

**Next experiment only if warranted:** test a materially more expensive tail that gives a real, independent accuracy gain on difficult inputs. If it cannot pay for the selector and row movement relative to a small fixed model, do not spend more time optimizing this particular gate.
