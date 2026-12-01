'''
Experiment 2: sweep of the soft-gate threshold for PinballSoftGate.

For each (d, p) and each threshold t, on identical samples and identical
synthetic analog readouts:
- FP blocked / TP lost: time-like pattern matches suppressed by the gate,
  split by ground truth (blocked match whose readout really was misread =
  TP lost);
- coverage and L1 accuracy exactly as defined in l1_statistics.py
  (coverage = % of windows not forwarded to L2, including all-zero windows;
  accuracy = % of non-forwarded windows without a logical error);
- mis-resolved-window rate (non-complex window with a logical error).

threshold = 0 is upstream Pinball (gate always passes); threshold = 0.5
disables the time-like primitive entirely (confidence-of-misread <= 0.5).

Usage:
    python3 timelike_gate_sweep.py                  # full grid
    python3 timelike_gate_sweep.py -d 3 -e 0.001 -n 50000
Outputs JSON per (d, p) into ../artifacts/gate_sweep/.
'''

import argparse
import json
import pickle
import time
from math import floor
from multiprocessing import Pool
from os import cpu_count, makedirs, path
import sys

sys.path.insert(0, path.abspath(path.join(path.dirname(__file__), '../')))

import numpy as np

from src import utils
from src.ground_truth import build_ground_truth
from src.instrumented import InstrumentedPinballSoftGate
from src.soft_readout import mu_for_error_rate, sample_confidences

REPO_ROOT = path.abspath(path.join(path.dirname(__file__), '..'))

DEFAULT_DISTANCES = [3, 5, 7, 9]
DEFAULT_ERROR_RATES = [2e-4, 5e-4, 1e-3]
# ~12 thresholds from 0 (upstream Pinball) to 0.5 (time-like disabled),
# log-spaced where the Gaussian soft information actually discriminates
THRESHOLDS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02,
              0.05, 0.1, 0.15, 0.2, 0.3, 0.5]


class Args:
    def __init__(self, distance, error_rate, num_shots, seed):
        self.distance = distance
        self.error_rate = error_rate
        self.num_shots = num_shots
        self.seed = seed


def sim(args: Args):
    d = args.distance
    R = d + 1
    nt = len(THRESHOLDS)

    circuit = utils.generate_stim_circuit(distance=d,
                                          error_rate=args.error_rate,
                                          num_rounds=d)
    dem = circuit.detector_error_model(decompose_errors=True)
    sampler = dem.compile_sampler(seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    mu = mu_for_error_rate(args.error_rate)

    with open(path.join(REPO_ROOT, "metadata", f"d={d}",
                        "detectors_to_syndromes_map.pkl"), "rb") as f:
        d2s = pickle.load(f)
    gt = build_ground_truth(d, d)

    decoders = [InstrumentedPinballSoftGate(d, R, threshold=t)
                for t in THRESHOLDS]

    n_windows = 0
    n_zero = 0
    n_complex = np.zeros(nt, dtype=np.int64)
    n_wrong = np.zeros(nt, dtype=np.int64)
    tl_tp = np.zeros(nt, dtype=np.int64)
    tl_fp = np.zeros(nt, dtype=np.int64)
    blocked_tp = np.zeros(nt, dtype=np.int64)
    blocked_fp = np.zeros(nt, dtype=np.int64)

    chunk = max(64, min(2000, 20_000_000 // max(gt.num_errors, 1)))
    remaining = args.num_shots
    num_syn = (d + 1) * ((d - 1) // 2)
    while remaining > 0:
        n = min(chunk, remaining)
        remaining -= n
        det, obs, errs = sampler.sample(shots=n, return_errors=True)
        syn = utils.generate_syndromes_array(det, d2s, d, R).reshape(n, R, -1)

        for s in range(n):
            n_windows += 1
            window = syn[s]
            if not np.any(window):
                n_zero += 1
                continue

            fired_ids = np.flatnonzero(errs[s])
            misread = gt.misread_measurements(fired_ids)
            conf, _ = sample_confidences(rng, d, num_syn, misread, mu)
            obs_flip = bool(obs[s][0])

            for ti, dec in enumerate(decoders):
                dec.set_confidences(conf)
                dec.reset_log()
                corrections, batch_complex = dec.decode_batch(window.copy())

                for (a, r) in dec.timelike_fired:
                    if (a, r) in misread:
                        tl_tp[ti] += 1
                    else:
                        tl_fp[ti] += 1
                for (a, r) in dec.timelike_blocked:
                    if (a, r) in misread:
                        blocked_tp[ti] += 1
                    else:
                        blocked_fp[ti] += 1

                if batch_complex:
                    n_complex[ti] += 1
                elif dec.is_logical_error(None, corrections, obs_flip):
                    n_wrong[ti] += 1

    return (n_windows, n_zero, n_complex, n_wrong,
            tl_tp, tl_fp, blocked_tp, blocked_fp)


def run_point(d, p, num_shots, num_threads, outdir):
    t0 = time.time()
    build_ground_truth(d, d)

    per = floor(num_shots / num_threads)
    ss = np.random.SeedSequence(abs(hash(("sweep", d, p))) % (2**32))
    seeds = ss.generate_state(num_threads)
    thread_args = [
        Args(d, p, per + (num_shots % num_threads if t == num_threads - 1 else 0),
             int(seeds[t]))
        for t in range(num_threads)
    ]

    with Pool(num_threads) as pool:
        results = pool.map(sim, thread_args)

    n_windows = sum(r[0] for r in results)
    n_complex = np.sum([r[2] for r in results], axis=0)
    n_wrong = np.sum([r[3] for r in results], axis=0)
    tl_tp = np.sum([r[4] for r in results], axis=0)
    tl_fp = np.sum([r[5] for r in results], axis=0)
    blocked_tp = np.sum([r[6] for r in results], axis=0)
    blocked_fp = np.sum([r[7] for r in results], axis=0)

    num_simple = n_windows - n_complex  # all-zero windows count as simple
    coverage = 100.0 * num_simple / n_windows
    accuracy = np.where(num_simple > 0,
                        100.0 * (1 - n_wrong / np.maximum(num_simple, 1)),
                        0.0)
    mis_rate = n_wrong / n_windows
    runtime = time.time() - t0

    # Best threshold: minimize mis-resolved rate while losing at most
    # 2 percentage points of coverage relative to threshold 0
    eligible = [i for i in range(len(THRESHOLDS))
                if coverage[0] - coverage[i] <= 2.0]
    best_i = min(eligible, key=lambda i: (mis_rate[i], THRESHOLDS[i]))

    out = {
        "distance": d, "error_rate": p, "num_shots": int(n_windows),
        "runtime_seconds": round(runtime, 1),
        "thresholds": THRESHOLDS,
        "coverage_pct": coverage.tolist(),
        "l1_accuracy_pct": accuracy.tolist(),
        "mis_resolved_window_rate": mis_rate.tolist(),
        "n_wrong": n_wrong.tolist(),
        "n_complex": n_complex.tolist(),
        "tl_tp_fired": tl_tp.tolist(),
        "tl_fp_fired": tl_fp.tolist(),
        "tl_tp_blocked": blocked_tp.tolist(),
        "tl_fp_blocked": blocked_fp.tolist(),
        "fp_blocked_frac": (blocked_fp / np.maximum(blocked_fp + tl_fp, 1)).tolist(),
        "tp_lost_frac": (blocked_tp / np.maximum(blocked_tp + tl_tp, 1)).tolist(),
        "best_threshold": THRESHOLDS[best_i],
        "best_threshold_index": best_i,
    }

    makedirs(outdir, exist_ok=True)
    with open(path.join(outdir, f"d={d}_e={p:.4f}.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(f"d={d} p={p}: shots={n_windows}, {runtime:.0f}s")
    print(f"   t=0    : cov {coverage[0]:.2f}%, acc {accuracy[0]:.4f}%, "
          f"wrong {n_wrong[0]} ({mis_rate[0]:.3e})")
    print(f"   best t={THRESHOLDS[best_i]}: cov {coverage[best_i]:.2f}%, "
          f"acc {accuracy[best_i]:.4f}%, wrong {n_wrong[best_i]} "
          f"({mis_rate[best_i]:.3e}), FP blocked "
          f"{100*out['fp_blocked_frac'][best_i]:.1f}%, TP lost "
          f"{100*out['tp_lost_frac'][best_i]:.1f}%")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--distances", nargs="*", type=int,
                        default=DEFAULT_DISTANCES)
    parser.add_argument("-e", "--error_rates", nargs="*", type=float,
                        default=DEFAULT_ERROR_RATES)
    parser.add_argument("-n", "--num_shots", type=int, default=200000)
    parser.add_argument("-o", "--output_dir",
                        default=path.join(REPO_ROOT, "artifacts", "gate_sweep"))
    args = parser.parse_args()

    num_threads = cpu_count() - 1
    print(f"cpu_count() = {cpu_count()}, using {num_threads} workers, "
          f"{len(THRESHOLDS)} thresholds: {THRESHOLDS}")

    t0 = time.time()
    for d in args.distances:
        for p in args.error_rates:
            run_point(d, p, args.num_shots, num_threads, args.output_dir)
    print(f"\nTotal gate-sweep runtime: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
