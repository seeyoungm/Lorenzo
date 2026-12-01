# Lorenzo R03–R06: can skipping hidden neurons make inference faster?

R03 diagnoses execution cost, R04 validates a trained conditional operator, R05 deliberately changes the input distribution, and R06 tests a compiled certificate. These are experiments, not improvements already fit for the main repository. This review snapshot adds only the files in this research folder.

## Results at a glance

| Study | Question | Result and consequence |
|---|---|---|
| R03 · timing floor | Does certification cost less than the work it can skip? | On digits-shaped batch 1, width 32 alone was 5.2 µs; width 128 alone 6.3 µs; width 32 plus check, with *no* tail, 16.9 µs median. At batch 128 the same comparison was 22.9, 80.8 and 55.2 µs. There is room relative to width 128 for larger batches, but not relative to width 32. With an artificial 6.25% per-input fallback, 89.6% of digits-shaped batches of 32 and all sampled batches of 128 contained a fallback. At 128 rows compact/whole-batch fallback took 73.2/121.2 µs p50 and 127.3/164.4 µs p95 (96 measurements/mode). |
| R04 · trainable optional tail | Can the hidden tail itself be skipped, with the same answer? | Yes, on this pilot: 2,167/2,250 digits decisions and 683/715 tabular decisions certified, with 0/2,965 changes vs computing both branches. That removed 72.23% and 71.64% of the width-128 equivalent dense MACs for the mixed-row strategy. Digits accuracy 97.33% vs fixed 128 at 97.38%, fixed 64 at 97.11% and fixed 32 at 96.80%; tabular 97.90% vs 97.76%, 97.48% and 98.04%, respectively. Speed gate failed: fixed 32 was faster in every measured dataset/batch aggregate; a small digits batch-128 median advantage against fixed 128 changed direction in independent replay. Neither result beat the narrower fixed 64 control. |
| R05 · corrupted inputs | Does mathematical exactness survive distribution shift, and does it make confidence trustworthy? | 0/8,895 prediction changes vs full execution of the same model across three shift levels. But at image noise SD = 30% of pixel range, real accuracy fell 97.33% → 16.00%; 87.91% still certified, and 84.28% of certified decisions were wrong versus labels. At 30% tabular missingness, accuracy was 95.10% vs clean 97.90%, cert rate 92.87% vs clean 95.52%. Same-model exactness is **not** a correctness or OOD certificate. |
| [R06 · compiled check](r06/README.md) | Does a faster check beat fixed 64 at similar measured accuracy? | No on this CPU. Digits float64 at batch 128: whole inference fell from 73.44 to 46.94 µs median, but fixed 64 took 37.87 µs; p95 of block means was 132.23 → 73.08 µs vs fixed 64 at 56.99 µs. The same-model prediction matched in 11,860 clean and shifted evaluations across two dtypes and five seeds. |

A post-readout diagnostic isolated a major contributor to the image-noise failure. Of 64 pixels, 12 had training SD below 0.5 on the 0–16 raw scale, mostly border pixels. Adding the same random noise only on the other pixels gave 74.09% accuracy at the middle severity, rather than 16.00% for full-frame noise. Clipping standardized values to ±5 while keeping full-frame noise gave 52.27%, versus 97.38% on clipped clean images. This was an exploratory diagnosis, not a validated robustness fix or a new holdout. Fixed-width models also collapsed on this full-frame stress. Noise was sampled once and reused at different scales; model seeds did not resample it. At a zero-valued pixel, clipping to the input range discards negative perturbations and retains positive ones, so applied noise is not zero-mean there.

## How it works

An input feeds first a ReLU MLP with 32 hidden units. A separate 96-unit ReLU tail emits bounded per-class corrections, `r_i = 0.75*tanh(tail_i)`. Full score is `prefix_i + r_i`. If the top prefix score exceeds the second score by strictly over 1.50, then even lowering the winner by 0.75 and raising a rival by 0.75 cannot flip the winner. Production-path code adds a float64 guard and deliberately falls back for ties; real-arithmetic proof and empirical float64 checks are separate. No claim covers arbitrary NaNs/Inf, alternate dtypes, libraries, or compiler flags.

Conditional path computes only selected rows in the 96-unit branch; an all-or-none batch variant is measured separately. Training jointly optimizes full softmax loss, 0.25× prefix softmax loss, plus 0.15× a hinge preferring certificate-ready correct-class margins above 1.75. All three controls are one-hidden-layer MLPs trained independently, width 32/64/128.

### Experimental discipline

- Training/test IDs do not overlap; preprocessing is fit only on training. One fixed stratified split per domain, shared by five training seeds. Digits (1,347/450) was re-split from a suite previously used by R01/R02, not independently sourced; Wisconsin diagnostic breast cancer (426/143) replaces the historical synthetic tabular set. Seeds are repeats, **not** independent test examples or cohorts. The breast-cancer dataset is a benchmark, not a clinical or diagnostic claim.
- R03 synthetic timings use the same input and injected fallback mask for every mode in a block, returned predictions and randomized method order; fallback masks are workload controls, not exact classifiers. R04 and R05 use real checks. Timer includes matrix multiplies, check, indexing, optional computation and argmax; it excludes data preprocessing, loading and I/O. Five calls per timing block; p95 denotes p95 of block means, not a service-level p95.
- Timing single CPU, affinity pinned, one NumPy/OpenBLAS thread. Exact latency is machine-dependent; signed CPU/GPU speedups not established. Synthetic masks, MAC counts, and elapsed CPU time are distinct. MAC excludes nonlinearities, certificate and memory traffic. No energy measurement.
- Accuracy gate vs fixed 128 was −0.5 pp. Means pass both domains but only 4/5 individual runs in each. Practical speed gate required beating both dense 128 and accuracy-matched fixed width at p50 and p95. Nothing qualifies.
- Follow-up: optimize a **fused** top-two/margin check (not measured here), first on a genuinely larger/expensive tail and with fixed-width baselines. Separately test robust preprocessing on independent corruptions rather than treating certificates as trust scores.

## Reproduce

Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0 and the packages those require. No remote dataset download is needed. On Linux, reproduce CPU affinity if `taskset` is available.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CPU=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$CPU" python run.py --output results.json
taskset -c "$CPU" python stress_followup.py
python -m unittest -v
```

Before the initial run the protocol SHA-256 was `b0c43efd44c4266047487302010bf03f05b466eec2706c0741f190f4260aa838`. The R05 follow-up records both the addendum scope and the SHA-256 of its parent readout. Unit tests cover analytic gradients against finite-difference gradients, class ties and conservative uncertainty, all corners of a 4-class box, optional route consistency, and preprocessing/split integrity.

## Follow-up: R07

[Branch-free folded opposite hinges](r07/README.md) were faster than fixed64 but failed the prespecified accuracy gate on both benchmarks. Faster runtime is not a sufficient result.
