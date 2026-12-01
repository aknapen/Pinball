# Time-like false positives in Pinball and soft-information gating

This fork of [aknapen/Pinball](https://github.com/aknapen/Pinball) (HPCA 2026,
arXiv:2512.09807) tests two hypotheses about the predecoder's most common
primitive, the time-like clear (`Predecoder._clear_measurement_errors`),
which fires whenever the same ancilla's syndrome is active in two
consecutive rounds, clears both bits, and applies no data correction:

- **H1.** The rate at which Pinball mis-resolves a window via a time-like
  false positive grows polynomially with d (roughly d^3 p^2), so a floor
  that is "slight" at d = 7 may dominate at d >= 15 where the code's own
  LER is exponentially small.
- **H2.** A per-readout confidence derived from analog IQ readout (soft
  information, Pattison et al. arXiv:2107.13589; Ali et al.
  arXiv:2403.00706) can block a large fraction of those false positives at
  small cost in true positives.

All new code lives in new files (`src/ground_truth.py`,
`src/soft_readout.py`, `src/predecoders_soft.py`, `src/instrumented.py`,
`experiments/timelike_census.py`, `experiments/timelike_gate_sweep.py`,
`experiments/ler_softgate.py`, `experiments/make_plots.py`, `tests/`);
the upstream sources are unmodified.

**TL;DR.** Time-like false-positive *firings* do grow as ~d^3 (H1's
premise), but windows mis-resolved because of them *fall* steeply with d
(slope ~ -8 at p = 1e-3, zero events in 2M shots at d = 11) because
dangerous coincidences almost always leave residual syndromes and get
forwarded to MWPM -- H1's floor does not exist, and mis-resolutions decay
faster than the code's own LER. The soft gate works exactly as a
classifier (≈90% of FP matches blocked for ≈1% of TPs at threshold
0.001) but recovers only ~20-40% of Pinball's end-to-end LER excess at
d = 3-5 and nothing at d >= 7, because most of Pinball's wrong windows
are caused by its space-like/edge primitives, not the time-like clear --
H2 is confirmed at the firing level and rejected as an LER fix.

## Setup

- Hardware: 96 CPUs (`cpu_count() = 96`), experiments use 95 worker
  processes, mirroring upstream's multiprocessing layout.
- Python 3.12 conda environment (upstream's pinned `numba` does not build
  on Python 3.14), `pip install -r requirements.txt` unchanged.
- Upstream smoke test reproduced:
  `cd experiments && python3 logical_error_rate.py -d 3 -e 0.001 -p Pinball -n 10000`
  gave LER 4.3e-3 with 100% L1 coverage in 4.5 s.
- Tests: `pytest tests/` (6 tests) verify among other things that
  `PinballSoftGate(threshold=0)` and the instrumented wrappers reproduce
  upstream `Pinball` **bit for bit** on identical samples at
  (d, p) in {(3, 1e-3), (5, 1e-3), (7, 2e-3)}.

## Ground truth for measurement errors (`src/ground_truth.py`)

Every DEM error instruction of the memory-X circuit (SI1000 noise, qLDPC
`SI1000NoiseModel`) is classified once per distance (the instruction list
is independent of p) by its X-detector footprint:

| class | definition |
|---|---|
| `pure_meas` | single-component instruction flipping exactly {D(a,r), D(a,r+1)}, no data-qubit entry, no observable flip: an effective readout flip of ancilla a at round r |
| `timelike_benign` | *decomposed composite* instruction (e.g. targets `D4 L0 ^ D0 L0`) whose net X footprint is a time-like pair and whose observable crossings cancel; the physical fault is a data error, the readout was faithful, but clearing the pair with no correction is still logically correct |
| `timelike_obs` | time-like footprint with a *net* (odd-parity) observable flip; **verified empty** in every DEM studied (d = 3..15) |
| `spacelike`, `boundary`, `spacetime`, `hook`, `z_only`, `other` | as in the paper's taxonomy |

A shot's misread readouts are the (a, r) sites hit by an odd number of
`pure_meas` instructions.

Two classification pitfalls worth recording:

1. **Observable flips must be counted by parity.** A decomposed
   instruction like `D4 L0 ^ D0 L0` (two boundary edges) *looks* like a
   time-like edge that flips the observable, but the two L0 crossings
   cancel. Treating `any(L0)` as a flip wrongly predicts that Pinball
   mis-corrects every such clear; upstream's own `l1_statistics.py`
   (99.998 % L1 accuracy at d = 9, p = 1e-3) refutes that, and the parity
   rule reproduces upstream behavior exactly.
2. **The DEM merges non-readout faults into the time-like edge.** The
   per-site `pure_meas` probability is ~7.5p, not the 5p readout flip:
   reset errors (2p) and ancilla faults share the footprint. This matters
   for the soft model below.

## Soft-information model (`src/soft_readout.py`)

Readout is modeled as a projected 1D Gaussian soft outcome z ~ N(+mu, 1)
thresholded at 0, with mu calibrated per p so that the misclassification
probability Phi(-mu) equals the SI1000 measurement-flip probability **5p**
(qLDPC 0.2.6 `qldpc/circuits/noise_model.py`, line 609:
`readout_error=p * 5`). For each shot, correct readouts draw z from the
correct-side truncated Gaussian and misread readouts (per ground truth)
from the wrong side, so hard outcomes stay exactly what the DEM sample
produced. Confidence of misread = P(misclassified | z) =
1 / (1 + exp(2 mu |z|)) in (0, 0.5].

Limitations (also in the module docstring): no amplitude damping, no
leakage, symmetric unit-variance clusters; and because the DEM's
time-like edge (~7.5p) includes ~2.5p of reset/ancilla faults that real
soft information could *not* flag (the readout itself is confident), this
model over-credits soft information; measured benefits are upper bounds.

## Soft-gated Pinball (`src/predecoders_soft.py`)

`PinballSoftGate(d, batch, threshold)` overrides only
`_clear_measurement_errors`: the time-like primitive fires only when the
confidence-of-misread of the round i-1 readout exceeds `threshold`.
`threshold = 0` reproduces upstream Pinball bit for bit (pytest-verified).

One structural caveat found while testing: at **edge ancillas** (odd rows,
column 0; even rows, last column) a *blocked* time-like pattern is not
forwarded -- the edge primitive consumes the two leftover bits in
consecutive rounds with two cancelling data corrections, so the window
resolves exactly as if the clear had fired. At d = 3 *every* X ancilla is
an edge ancilla. Gating is therefore only meaningful at bulk ancillas.

## Experiment 1: false-positive census (`experiments/timelike_census.py`)

Grid: d in {3, 5, 7, 9, 11, 15} x p in {1e-4, 2e-4, 5e-4, 1e-3}, upstream
(hard) Pinball, one window = d+1 detector rounds, every time-like firing
checked against ground truth. Shots per point: 500 k (d <= 7), 2 M
(d = 9, 11), 1 M (d = 15) -- the census is cheap enough that the planned
200 k was raised, not lowered. Runtimes per point: 1-19 s (d <= 7),
66-242 s (d = 9, 11), 272-292 s (d = 15); whole census ~25 min of the
3 h budget.

**Time-like false positives per window** (and FP share of all time-like
firings):

| d | p=1e-4 | p=2e-4 | p=5e-4 | p=1e-3 |
|---|---|---|---|---|
| 3 | 7.04e-4 (7.4%) | 1.33e-3 (7.0%) | 3.71e-3 (7.9%) | 7.57e-3 (8.4%) |
| 5 | 3.45e-3 (7.1%) | 6.81e-3 (7.2%) | 1.75e-2 (7.5%) | 3.62e-2 (8.1%) |
| 7 | 9.92e-3 (7.3%) | 1.96e-2 (7.3%) | 5.00e-2 (7.7%) | 1.02e-1 (8.2%) |
| 9 | 2.14e-2 (7.4%) | 4.30e-2 (7.5%) | 1.09e-1 (7.8%) | 2.21e-1 (8.3%) |
| 11 | 3.99e-2 (7.5%) | 8.04e-2 (7.6%) | 2.01e-1 (7.9%) | 4.10e-1 (8.4%) |
| 15 | 1.05e-1 (7.7%) | 2.09e-1 (7.8%) | 5.21e-1 (8.0%) | 1.06e+0 (8.5%) |

Log-log slope of FP rate vs d: **+3.11, +3.14, +3.08, +3.07** for
p = 1e-4 ... 1e-3. The d^3 growth hypothesized in H1 is exactly what the
firing counts do (sites ~ d^2 per round x d rounds). The FP *fraction*
is flat at 7-8.5% of all time-like firings.

**But the false positives are overwhelmingly harmless.** 84-99% of FPs
(rising toward low p) are `timelike_benign` DEM errors: data faults whose
decomposed footprint happens to be a time-like pair with cancelling
observable crossings, which the time-like clear resolves *correctly*.
They are false positives only in the readout sense (the readout was
faithful), not in the correction sense. The remaining FPs are genuine
coincidences (boundary/space-like/spacetime/hook errors overlapping the
two detectors, or measurement errors at a misaligned offset).

**Mis-resolved windows per shot** (count in parentheses; `<` entries are
95% CL upper bounds from zero observed events):

| d | p=1e-4 | p=2e-4 | p=5e-4 | p=1e-3 |
|---|---|---|---|---|
| 3 | 2.40e-5 (12) | 1.60e-4 (80) | 9.14e-4 (457) | 3.71e-3 (1854) |
| 5 | <6.0e-6 (0) | 4.0e-6 (2) | 4.40e-5 (22) | 3.80e-4 (190) |
| 7 | <6.0e-6 (0) | <6.0e-6 (0) | <6.0e-6 (0) | 1.20e-5 (6) |
| 9 | <1.5e-6 (0) | <1.5e-6 (0) | <1.5e-6 (0) | 5.0e-7 (1) |
| 11 | <1.5e-6 (0) | <1.5e-6 (0) | <1.5e-6 (0) | <1.5e-6 (0) |
| 15 | <3.0e-6 (0) | <3.0e-6 (0) | <3.0e-6 (0) | <3.0e-6 (0) |

At p = 1e-3 the fitted log-log slope over d = 3..9 is **-8.0**: the
mis-resolved-window rate *decreases* steeply with distance, the opposite
of H1's d^3 p^2 floor. The mechanism is Pinball's own forwarding filter:
a coincidence that fools the time-like primitive almost always leaves
residual syndromes elsewhere in the window, so the window is flagged
complex and sent to MWPM (forwarded fraction at p = 1e-3: 0% at d = 3
up to 60.5% at d = 15). H1's d^3 p^2 extrapolation would predict a
mis-resolution rate of ~3e-3 per window at d = 15, p = 1e-3; the measured
95% upper bound is 3e-6 -- three orders of magnitude lower.

**Time-like FPs are also not the dominant cause of the mis-resolutions
that do happen.** Among resolved-wrongly windows, the share containing at
least one time-like FP is 8-12% at d = 3, 20-27% at d = 5, and 17% at
d = 7 (p = 1e-3). The primitive sets that fired in wrong windows are
dominated by `space_edge` / `space_bulk` (+combinations): the greedy
space-like pairing and edge-boundary choices, not the time-like clear.
See `artifacts/census/*.json` for full breakdowns and
`artifacts/plots/census_misresolved_vs_d.png`,
`artifacts/plots/census_fp_rate_vs_d.png`.

## Experiment 2: gate sweep (`experiments/timelike_gate_sweep.py`)

Grid: d in {3, 5, 7, 9} x p in {2e-4, 5e-4, 1e-3}, 200 k shots per point,
12 thresholds in [0, 0.5] (0 = upstream Pinball, 0.5 = time-like primitive
disabled), identical samples and identical synthetic analog readouts
across thresholds. Runtimes 1-161 s per point (~11 min total).

**The gate is an excellent classifier of its own firing opportunities**,
as the Gaussian model predicts: at threshold 0.001 it blocks 89-97% of
false-positive pattern matches while losing only ~1% of true positives,
across every (d, p).

**Best threshold under the <= 2 pp coverage-drop constraint:**

| d | p | best t | coverage (t=0 -> best) | wrong windows (t=0 -> best) | FP blocked | TP lost |
|---|---|---|---|---|---|---|
| 3 | 2e-4 | 0.001 | 100.00 -> 100.00% | 39 -> 36 | 97.4% | 1.0% |
| 3 | 5e-4 | 0.001 | 100.00 -> 100.00% | 158 -> 148 | 93.2% | 1.1% |
| 3 | 1e-3 | 0.001 | 100.00 -> 100.00% | 743 -> 691 | 88.8% | 0.9% |
| 5 | 2e-4 | 0 (no gate) | -- | 1 -> 1 | -- | -- |
| 5 | 5e-4 | 0.001 | 99.36 -> 98.60% | 9 -> 8 | 94.2% | 1.1% |
| 5 | 1e-3 | 0.001 | 97.59 -> 96.38% | 56 -> 44 | 89.7% | 0.9% |
| 7 | all | 0 (no gate) | -- | 0/0/4 unchanged | -- | -- |
| 9 | all | 0 (no gate) | -- | 0 unchanged | -- | -- |

Reading the d = 5, p = 1e-3 threshold curve in full
(`artifacts/gate_sweep/d=5_e=0.0010.json`): wrong windows drop 56 -> 44
(-21%) already at t = 0.001 and never improve further; every larger
threshold only erodes coverage (97.6% at t = 0 down to 78.0% with the
primitive disabled) and eventually *increases* wrong windows (62 at
t = 0.5), because blocked true positives leave measurement-error syndromes
that the space-like primitives then mis-pair. Fully disabling the
time-like primitive is strictly worse than hard Pinball -- the primitive,
false positives included, is a large net win.

Three structural reasons cap the gate's usefulness:

1. Most blocked FPs were `timelike_benign`, i.e. clears that were already
   correct; blocking them costs coverage (bulk ancillas) or is a no-op
   (edge ancillas, where the edge primitive consumes the pattern with
   cancelling corrections).
2. The mis-resolutions that remain are mostly caused by space-like/edge
   primitives, which the gate does not touch.
3. At d >= 7 there is almost nothing left to fix (wrong windows are
   already at the 1e-5 level or below), so the best threshold under the
   coverage constraint is 0: *do not gate*.

Plots: `artifacts/plots/sweep_fp_vs_tp.png`,
`artifacts/plots/sweep_coverage_vs_accuracy.png`.

## Experiment 3: end-to-end logical error rate (`experiments/ler_softgate.py`)

Run because Experiment 2 found a meaningful (-21%) mis-resolution drop at
d = 5, p = 1e-3. All three schemes decode the *same* shots (paired
comparison). Threshold t = 0.001 everywhere -- the per-point best at
d = 3, 5; at d = 7 the sweep's best was 0 (no gate), so the d = 7 rows
measure what uniform deployment of the gate would cost there. Shot counts
were sized for >= 100 errors where feasible, capped at 10 M per point.

| d | p | shots | Pinball+MWPM | SoftGate+MWPM | MWPM-only | Pinball excess | gap closed by gate |
|---|---|---|---|---|---|---|---|
| 3 | 2e-4 | 2 M | 1.60e-4 (319) | 1.51e-4 (302) | 1.37e-4 (274) | +16% | 38% |
| 3 | 5e-4 | 2 M | 9.27e-4 (1853) | 8.86e-4 (1772) | 7.88e-4 (1576) | +18% | 29% |
| 3 | 1e-3 | 2 M | 3.60e-3 (7198) | 3.40e-3 (6807) | 3.07e-3 (6140) | +17% | 37% |
| 5 | 2e-4 | 10 M | 8.4e-6 (84) | 8.5e-6 (85) | 5.1e-6 (51) | +65% | 0% (within noise) |
| 5 | 5e-4 | 4 M | 9.85e-5 (394) | 9.38e-5 (375) | 7.95e-5 (318) | +24% | 25% |
| 5 | 1e-3 | 4 M | 7.75e-4 (3098) | 7.50e-4 (3000) | 6.48e-4 (2593) | +19% | 19% |
| 7 | 2e-4 | 10 M | 0 errors in any scheme (stated cap reached) | | | -- | -- |
| 7 | 5e-4 | 10 M | 7.2e-6 (72) | 6.8e-6 (68) | 6.5e-6 (65) | +11% | ~50% (within 1 sigma) |
| 7 | 1e-3 | 5 M | 1.15e-4 (576) | 1.12e-4 (561) | 1.09e-4 (546) | +5% | ~50% (within 1.5 sigma) |

(Parenthesized values are raw logical-error counts; +X% is Pinball+MWPM
relative to MWPM-only.)

The success criterion -- SoftGate+MWPM matching or beating MWPM-only in
the regime of the paper's slight increase -- is **not met**. The gate
reliably recovers ~20-40% of Pinball's LER excess at d = 3-5 at
negligible coverage cost there, but never closes the gap, because most of
the excess comes from space-like/edge mis-pairings, not from time-like
false positives (Experiment 1). At d = 5, p = 2e-4, where Pinball's
*relative* excess is largest (+65%), the gate does nothing measurable --
consistent with the census, which attributes the d = 5 low-p wrong
windows mainly to non-time-like primitives. At d = 7 the uniform
t = 0.001 gate also costs 1.3-4.7 pp of coverage (92.4% -> 87.7% at
p = 1e-3), confirming the sweep's verdict that gating should simply be
off at d >= 7.

A useful reference point from the paired data: Pinball's end-to-end
excess over MWPM-only *shrinks* with distance at p = 1e-3 (+17% at d = 3,
+19% at d = 5, +5% at d = 7), as the forwarding filter absorbs an
ever-larger share of the dangerous windows.

Plot: `artifacts/plots/ler_vs_p.png`.

## Conclusions

**H1 -- rejected in its conclusion, confirmed in its premise.** Time-like
false-positive *firings* do grow polynomially exactly as hypothesized:
their per-window rate scales as ~d^3.1 at every p (site count x rounds x
coincidence probability), and the FP share of all time-like firings is a
steady 7-8.5%. But the quantity that matters -- windows Pinball resolves
locally *and wrongly* -- moves in the opposite direction: at p = 1e-3 it
falls from 3.7e-3 (d = 3) to 5e-7 (d = 9) with log-log slope -8.0, and is
bounded below 1.5e-6 / 3e-6 at d = 11 / 15 (2 M / 1 M shots, zero events).
H1's d^3 p^2 floor would predict ~3e-3 at d = 15, p = 1e-3 -- three
orders of magnitude above the measured bound. The mis-resolution rate
also falls *faster* than the code's own LER (MWPM-only slope over the
same range is about -3.9), so there is no crossover at large d: Pinball's
mis-resolutions become relatively less important, not more. Two
mechanisms explain this: (i) 84-99% of time-like FPs fire on
`timelike_benign` DEM errors that the clear resolves correctly by
construction; (ii) genuinely dangerous coincidences almost always leave
residual syndromes, so the window is flagged complex and forwarded to
MWPM -- the forwarding filter is what kills the floor. The cost of that
protection appears instead as *coverage*, which collapses at large d and
high p (60.5% of windows forwarded at d = 15, p = 1e-3), eroding the
bandwidth savings Pinball exists to provide -- but that is a throughput
effect, not an error floor.

**H2 -- confirmed as a classifier, rejected as an LER fix.** The
soft-information gate does precisely what was hypothesized at the firing
level: at threshold 0.001 it blocks 89-97% of false-positive time-like
matches for ~1% of true positives, uniformly across (d, p). It reduces
mis-resolved windows by 7% (d = 3) to 21% (d = 5) at < 1.3 pp coverage
cost, and recovers ~20-40% of Pinball's end-to-end LER excess at d = 3-5.
It does not, and structurally cannot, bring Pinball+MWPM to MWPM-only
parity, because (i) the majority of Pinball's mis-resolutions are caused
by the space-like/edge primitives the gate does not touch (only 8-27% of
wrong windows contain any time-like FP), (ii) most blocked FPs were
benign clears, so blocking them buys nothing and costs coverage at bulk
ancillas, and (iii) at edge ancillas a blocked pattern is silently
consumed by the edge primitive with cancelling corrections, so the gate
has no effect there at all (at d = 3, every X ancilla is an edge
ancilla). At d >= 7 the optimal policy under a 2 pp coverage budget is to
not gate at all. These numbers are, moreover, *upper bounds* on the
benefit: the synthetic soft model credits the gate with flagging the
~2.5p/7.5p of time-like edges caused by reset/ancilla faults, which real
IQ soft information cannot see.

**Bottom line.** Pinball's time-like primitive is not the weak point the
hypotheses assumed: its false positives are mostly benign, its dangerous
coincidences are caught by the forwarding filter, and its contribution to
the paper's slight LER increase at d <= 7, p <= 1e-3 is secondary to the
greedy space-like/edge primitives. Readout soft information, if added to
Pinball, would be better spent gating or re-ranking the *space-like*
primitives (or recovering coverage at large d) than gating the time-like
clear.

## Compute budget

Total experiment wall time ~70 min on 96 CPUs (95 workers), inside the
3 h budget; shot counts were *raised* above the plan (census 500 k-2 M
vs the planned 200 k) rather than shrunk, and d = 15 was kept.
Per-point runtimes and exact shot counts are in every JSON under
`artifacts/` and in the tables above.

## Commands run

Environment (upstream's pinned numba needs Python < 3.14):

```bash
conda create -n pinball python=3.12 -y
conda run -n pinball pip install -r requirements.txt
conda run -n pinball python -m pytest tests/        # 6 passed
cd experiments
conda run -n pinball python3 logical_error_rate.py -d 3 -e 0.001 -p Pinball -n 10000   # upstream smoke test, 4.5 s
```

Experiment 1 (census; ~25 min total):

```bash
conda run -n pinball python3 timelike_census.py -d 3 5 7 -n 500000      # 1-19 s/point
conda run -n pinball python3 timelike_census.py -d 9 11 -n 2000000      # 66-242 s/point
conda run -n pinball python3 timelike_census.py -d 15 -n 1000000        # 272-292 s/point
```

Experiment 2 (gate sweep; ~11 min total):

```bash
conda run -n pinball python3 timelike_gate_sweep.py                     # d 3 5 7 9, p 2e-4 5e-4 1e-3, 200k shots, 12 thresholds
```

Experiment 3 (end-to-end LER; ~21 min total):

```bash
conda run -n pinball python3 ler_softgate.py -d 3 -e 0.0002 0.0005 0.001 -n 2000000  -t 0.001   # 2-5 s/point
conda run -n pinball python3 ler_softgate.py -d 5 -e 0.0005 0.001       -n 4000000  -t 0.001   # 48-76 s/point
conda run -n pinball python3 ler_softgate.py -d 5 -e 0.0002             -n 10000000 -t 0.001   # 59 s
conda run -n pinball python3 ler_softgate.py -d 7 -e 0.001              -n 5000000  -t 0.001   # 305 s
conda run -n pinball python3 ler_softgate.py -d 7 -e 0.0002 0.0005      -n 10000000 -t 0.001   # 292-460 s
```

Plots:

```bash
conda run -n pinball python3 make_plots.py
```
