# Readout cut pilot: can model-proposed arithmetic beat ABC?

**Result:** rewriting part of the class scores before ABC helped on both frozen
classifiers under both of our recipes. The four AI-proposed rules did **not**
show a consistent advantage over the four fixed Shannon rules. The simplest
next step is the non-AI rewrite as a baseline, not an always-on LLM or a claim
of FPGA acceleration.

## Experimental contract

- Exact source: Lorenzo draft PR #7 at `0434db7`; the published
  `threshold-64-s37` and `lut-64-s23` checkpoints, 64 Boolean inputs, 11-bit
  signed scores, same 4 class-output bits, and lowest-index tie rule. No
  retraining, dataset selection, final-test evaluation, or production changes.
- Target: every adjacent four-term subtree at the bottom two levels of the
  existing balanced **score** addition. The bias occupies the first term slot.
  Process all windows with three or four nonzero-weight Boolean leaves, not a
  subset picked by measured improvement. Keep partial sums above those windows,
  hidden units, and the existing ordered argmax tournament unchanged.
- **ABC-only:** the exact old balanced AAG, with the original ABC sequence and
  a prespecified two-pass recipe including resubstitution. See complete
  commands in the receipt. The second recipe is ours, not the unrecorded
  exact recipe used in external review.
- **Rules-4:** four fixed, evenly spaced lexicographic permutations for
  Shannon decomposition of each cut's output bits plus shared ANDs.
- **AI-4:** four strategies proposed here by ChatGPT: XOR of shared monomials
  (algebraic normal form), positive Davio with a magnitude-based order,
  narrow pair sums with signed extension, and complemented negative terms
  with a constant offset and 3:2 carry-save compression. This is a
  prewritten, deterministic algorithm after proposal, **not** a live AI
  ranking each cut, a training run, or a new mathematical identity.
- Candidate budgets are **four attempts** and a one-second evaluation cap
  per eligible cut in the matched arms. Both score by local reachable ANDs,
  depth, and stable tie-break. Actual time and serialized uniqueness are
  recorded separately; the AI authoring/deliberation time is not counted.
  This is not an equal end-to-end runtime or equal hypothesis-space comparison.
- **Rules-all** tries all 6/24 permutations (extra budget) as a control.
  **Reordered-original** regenerates identical arithmetic in the changed
  emission order but without cut optimization. It matches the baseline in
  both AND count and depth under both ABC recipes.
- Results are measured on whole four-output AAGs after rerunning the
  **same recipe** per arm, not by adding individual cut savings.

## Whole exported AAG results

Cells are reachable AND count / AND depth, lower is better.

| Model | ABC recipe | ABC only | Rules-4 + ABC | AI-4 + ABC | Rules-all + ABC |
|---|---|---:|---:|---:|---:|
| Threshold | PR | 8,120 / 117 | 7,360 / 102 | 7,312 / 104 | 7,335 / 102 |
| Threshold | Repeat resub | 7,329 / 109 | 7,093 / 100 | 7,140 / 102 | **7,050 / 100** |
| LUT | PR | 8,554 / 119 | 7,591 / 110 | 7,546 / 111 | 7,608 / 109 |
| LUT | Repeat resub | 7,386 / 108 | 7,314 / 105 | 7,302 / 103 | **7,275 / 102** |

- AI-4 reduced ANDs vs ABC-only by **9.95% / 11.78%** (threshold/LUT)
  with the original recipe and **2.58% / 1.14%** with the stronger recipe.
  Compared with Rules-4, AI-4 used 48/45 fewer ANDs with the old recipe but
  slightly more depth. With the stronger recipe it used 47 **more** ANDs for
  threshold and only 12 fewer for LUT. Rules-all used fewer ANDs and no
  extra depth than either matched arm for both models with the stronger recipe.
- 138 threshold and 144 LUT cuts; for each matched arm, 552 and 576 attempts,
  and 8,480 and 8,736 exact input rows checked, respectively. AI's
  offset/carry-save candidate won the **local** selector in 232/282 cuts;
  this is not an attribution of whole-network improvement to that candidate.
- The evaluator has small signed/tie miter regression tests and a mutation
  test that must reject an incorrect output. Local checks enumerate every
  assignment to the cut's Boolean boundaries, treating them as independent.
  All replacements preserve the signed score bits modulo the original width.
  With correct composition that preserves the full classifier, but source
  arithmetic, assembled AAGs, and ABC outputs have separate checks.
- All 20 exported post-ABC circuits passed direct ABC CEC against the exact
  original balanced circuit, not just against their own rewritten inputs.
  Replay across 30 serialized AAGs (10 before and 20 after ABC) found
  **0/103,020** disagreements on fixed validation and generated inputs.
  All 30 canonical hashes matched a second run. All 23 scoped tests passed.
  The full-size independent Z3 gate was **not run** for this pilot; the ABC
  CEC and small-model Z3 checks are not interchangeable.
- No FPGA resources, Fmax, latency, energy, or ZK proving cost were measured.
  There are only two models and the baseline is not proven globally optimal.

## Reproduce

Use Python 3.12 and scikit-learn 1.8.0, the pinned parser from MathDiscoveryAI
(`a5f182cbd4fcdd1e9dd3f15a1bddca7e910b3196`), and the pinned Berkeley ABC
(`4669be7aff551411bb05fe724389300818625205`, built with
`make ABC_USE_NO_READLINE=1 OPTFLAGS=-O1`). The runtime reads the validation
inputs and generated probes, never scores the reserved final split. A system
`libz3` is needed to run the Z3 tests, not for the ABC benchmarks.

```sh
export MDAI_AIG=/path/to/MathDiscoveryAI/dev/mdai/aig.py
python -m unittest discover -s tests -q
python -m unittest discover -s research/circuit_opt -t . -q
python -m research.circuit_opt.readout_cut_pilot \
  --abc /path/to/abc --mdai-aig "$MDAI_AIG" --output /tmp/lorenzo-cut-pilot
```

See [summary and hashes](readout-cut-results.json). Per-cut selections and
logs are deterministic artifacts of the rerun, apart from timings and
resource-dependent solver timeouts; AAG hashes are preferred to binary ABC
output hashes, which can include timestamps. This experiment is report-only.
