'''
Experiment 3: end-to-end logical error rate of Pinball+MWPM,
PinballSoftGate+MWPM, and MWPM-only, on paired samples (all three schemes
decode the identical shots, so differences are not washed out by sampling
noise).

Mirrors the logic of logical_error_rate.py: a window is decoded by the
predecoder; if the batch is complex it is forwarded to pymatching (MWPM),
otherwise the predecoder's corrections are committed. MWPM-only always
decodes with pymatching. All-zero X-syndrome windows are counted as
successes for every scheme, exactly as upstream does.

The soft-gate threshold defaults to the per-(d, p) best threshold found by
timelike_gate_sweep.py (artifacts/gate_sweep/), or can be forced with -t.

Usage:
    python3 ler_softgate.py -d 3 -e 0.001 -n 200000
Outputs JSON per (d, p) into ../artifacts/ler/.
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
import pymatching

from src import utils
from src.ground_truth import build_ground_truth
from src.predecoders import Pinball
from src.predecoders_soft import PinballSoftGate
from src.soft_readout import mu_for_error_rate, sample_confidences

REPO_ROOT = path.abspath(path.join(path.dirname(__file__), '..'))


class Args:
    def __init__(self, distance, error_rate, num_shots, threshold, seed):
        self.distance = distance
        self.error_rate = error_rate
        self.num_shots = num_shots
        self.threshold = threshold
        self.seed = seed


def sim(args: Args):
    d = args.distance
    R = d + 1

    circuit = utils.generate_stim_circuit(distance=d,
                                          error_rate=args.error_rate,
                                          num_rounds=d)
    dem = circuit.detector_error_model(decompose_errors=True)
    sampler = dem.compile_sampler(seed=args.seed)
    mwpm = pymatching.Matching(dem)
    rng = np.random.default_rng(args.seed + 1)
    mu = mu_for_error_rate(args.error_rate)

    with open(path.join(REPO_ROOT, "metadata", f"d={d}",
                        "detectors_to_syndromes_map.pkl"), "rb") as f:
        d2s = pickle.load(f)
    gt = build_ground_truth(d, d)

    hard = Pinball(d, R)
    soft = PinballSoftGate(d, R, threshold=args.threshold)
    num_syn = (d + 1) * ((d - 1) // 2)

    n_windows = 0
    n_zero = 0
    # per scheme: errors, L1-resolved count
    err_hard = err_soft = err_mwpm = 0
    l1_hard = l1_soft = 0

    chunk = max(64, min(2000, 20_000_000 // max(gt.num_errors, 1)))
    remaining = args.num_shots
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
                l1_hard += 1
                l1_soft += 1
                continue
            obs_flip = bool(obs[s][0])

            mwpm_pred = None

            def l2_pred():
                nonlocal mwpm_pred
                if mwpm_pred is None:
                    mwpm_pred = bool(mwpm.decode(det[s])[0])
                return mwpm_pred

            # MWPM-only
            if l2_pred() != obs_flip:
                err_mwpm += 1

            # Pinball + MWPM
            corr, cx = hard.decode_batch(window.copy())
            if cx:
                if l2_pred() != obs_flip:
                    err_hard += 1
            else:
                l1_hard += 1
                if hard.is_logical_error(None, corr, obs_flip):
                    err_hard += 1

            # PinballSoftGate + MWPM
            misread = gt.misread_measurements(np.flatnonzero(errs[s]))
            conf, _ = sample_confidences(rng, d, num_syn, misread, mu)
            soft.set_confidences(conf)
            corr, cx = soft.decode_batch(window.copy())
            if cx:
                if l2_pred() != obs_flip:
                    err_soft += 1
            else:
                l1_soft += 1
                if soft.is_logical_error(None, corr, obs_flip):
                    err_soft += 1

    return (n_windows, n_zero, err_hard, err_soft, err_mwpm,
            l1_hard, l1_soft)


def pick_threshold(d, p):
    fname = path.join(REPO_ROOT, "artifacts", "gate_sweep",
                      f"d={d}_e={p:.4f}.json")
    if path.exists(fname):
        with open(fname) as f:
            return json.load(f)["best_threshold"]
    return None


def run_point(d, p, num_shots, threshold, num_threads, outdir):
    t0 = time.time()
    build_ground_truth(d, d)
    if threshold is None:
        threshold = pick_threshold(d, p)
        if threshold is None:
            raise SystemExit(f"No gate-sweep result for d={d} p={p}; "
                             f"pass -t explicitly.")

    per = floor(num_shots / num_threads)
    ss = np.random.SeedSequence(abs(hash(("ler", d, p))) % (2**32))
    seeds = ss.generate_state(num_threads)
    thread_args = [
        Args(d, p, per + (num_shots % num_threads if t == num_threads - 1 else 0),
             threshold, int(seeds[t]))
        for t in range(num_threads)
    ]

    with Pool(num_threads) as pool:
        results = pool.map(sim, thread_args)

    tot = [sum(r[i] for r in results) for i in range(7)]
    n, n_zero, err_hard, err_soft, err_mwpm, l1_hard, l1_soft = tot
    runtime = time.time() - t0

    out = {
        "distance": d, "error_rate": p, "threshold": threshold,
        "num_shots": n, "runtime_seconds": round(runtime, 1),
        "ler_pinball_mwpm": err_hard / n,
        "ler_softgate_mwpm": err_soft / n,
        "ler_mwpm_only": err_mwpm / n,
        "errors_pinball_mwpm": err_hard,
        "errors_softgate_mwpm": err_soft,
        "errors_mwpm_only": err_mwpm,
        "coverage_pinball_pct": 100.0 * l1_hard / n,
        "coverage_softgate_pct": 100.0 * l1_soft / n,
    }
    makedirs(outdir, exist_ok=True)
    with open(path.join(outdir, f"d={d}_e={p:.4f}.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(f"d={d} p={p} t={threshold}: shots={n}, {runtime:.0f}s | "
          f"LER Pinball={out['ler_pinball_mwpm']:.3e} ({err_hard}), "
          f"SoftGate={out['ler_softgate_mwpm']:.3e} ({err_soft}), "
          f"MWPM={out['ler_mwpm_only']:.3e} ({err_mwpm}) | "
          f"coverage {out['coverage_pinball_pct']:.2f}% -> "
          f"{out['coverage_softgate_pct']:.2f}%")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--distances", nargs="*", type=int,
                        default=[3, 5, 7])
    parser.add_argument("-e", "--error_rates", nargs="*", type=float,
                        default=[2e-4, 5e-4, 1e-3])
    parser.add_argument("-n", "--num_shots", type=int, default=1000000)
    parser.add_argument("-t", "--threshold", type=float, default=None,
                        help="gate threshold; default = per-(d,p) best "
                             "threshold from timelike_gate_sweep.py")
    parser.add_argument("-o", "--output_dir",
                        default=path.join(REPO_ROOT, "artifacts", "ler"))
    args = parser.parse_args()

    num_threads = cpu_count() - 1
    print(f"cpu_count() = {cpu_count()}, using {num_threads} workers")

    t0 = time.time()
    for d in args.distances:
        for p in args.error_rates:
            run_point(d, p, args.num_shots, args.threshold,
                      num_threads, args.output_dir)
    print(f"\nTotal LER runtime: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
