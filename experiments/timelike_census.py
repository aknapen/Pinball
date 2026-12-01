'''
Experiment 1: census of time-like primitive firings in upstream Pinball and
their relation to window mis-resolution, across code distance and physical
error rate. Census only -- no logical error rate estimation -- so it is
feasible at large d.

For each (d, p):
- every time-like firing is labeled TRUE POSITIVE if ground truth says that
  exact (ancilla, round) readout was misread, else FALSE POSITIVE, and
  false positives are attributed to the sampled DEM errors touching the two
  cleared detectors;
- windows are counted by outcome: forwarded (complex), resolved-correctly,
  resolved-wrongly (all syndromes cleared but is_logical_error is true);
- for resolved-wrongly windows, the set of primitives that fired is
  recorded, along with whether the window contains at least one time-like
  false positive.

Usage:
    python3 timelike_census.py                      # full grid
    python3 timelike_census.py -d 3 5 -e 0.001 -n 100000
Outputs JSON per (d, p) into ../artifacts/census/.
'''

import argparse
import json
import pickle
import time
from collections import Counter
from math import floor
from multiprocessing import Pool
from os import cpu_count, makedirs, path
import sys

sys.path.insert(0, path.abspath(path.join(path.dirname(__file__), '../')))

import numpy as np

from src import utils
from src.ground_truth import (build_ground_truth, CLASS_NAMES,
                              TIMELIKE_OBS, TIMELIKE_BENIGN)
from src.instrumented import InstrumentedPinball

REPO_ROOT = path.abspath(path.join(path.dirname(__file__), '..'))

DEFAULT_DISTANCES = [3, 5, 7, 9, 11, 15]
DEFAULT_ERROR_RATES = [1e-4, 2e-4, 5e-4, 1e-3]


class Args:
    def __init__(self, distance, error_rate, num_shots, seed):
        self.distance = distance
        self.error_rate = error_rate
        self.num_shots = num_shots
        self.seed = seed


def attribute_fp(gt, fired_ids_set, a, r):
    '''Label the cause of a false-positive time-like firing that cleared
    detectors (r, a) and (r+1, a).'''
    touching = gt.errors_touching(fired_ids_set, [(r, a), (r + 1, a)])
    if not touching:
        return "unattributed"
    classes = {CLASS_NAMES[gt.err_class[eid]] for eid in touching}
    if "timelike_obs" in classes:
        return "timelike_obs"
    if classes == {"pure_meas"}:
        # real measurement errors exist nearby but at a different round
        # offset (or cancelled in parity) -- a misaligned coincidence
        return "meas_offset"
    if len(classes) == 1:
        return classes.pop()
    return "+".join(sorted(classes))


def sim(args: Args):
    d = args.distance
    R = d + 1  # detector rounds per window

    circuit = utils.generate_stim_circuit(distance=d,
                                          error_rate=args.error_rate,
                                          num_rounds=d)
    dem = circuit.detector_error_model(decompose_errors=True)
    sampler = dem.compile_sampler(seed=args.seed)

    with open(path.join(REPO_ROOT, "metadata", f"d={d}",
                        "detectors_to_syndromes_map.pkl"), "rb") as f:
        d2s = pickle.load(f)
    gt = build_ground_truth(d, d)  # reads the cache the parent pre-built

    dec = InstrumentedPinball(d, R)

    stats = {
        "n_windows": 0, "n_zero": 0,
        "n_forwarded": 0, "n_resolved_ok": 0, "n_resolved_wrong": 0,
        "tl_tp": 0, "tl_fp": 0,
        "n_windows_with_tl_fp": 0,
        "n_wrong_with_tl_fp": 0,
        "n_wrong_with_tl_firing": 0,
        "n_windows_with_timelike_obs_sampled": 0,
        "n_windows_with_timelike_benign_sampled": 0,
    }
    fp_causes = Counter()
    wrong_primitive_sets = Counter()

    # Chunked sampling keeps the error-bit arrays bounded in memory
    chunk = max(64, min(2000, 20_000_000 // max(gt.num_errors, 1)))
    remaining = args.num_shots
    while remaining > 0:
        n = min(chunk, remaining)
        remaining -= n
        det, obs, errs = sampler.sample(shots=n, return_errors=True)
        syn = utils.generate_syndromes_array(det, d2s, d, R).reshape(n, R, -1)

        for s in range(n):
            stats["n_windows"] += 1
            window = syn[s]
            if not np.any(window):
                stats["n_zero"] += 1
                stats["n_resolved_ok"] += 1
                continue

            fired_ids = np.flatnonzero(errs[s])
            misread = gt.misread_measurements(fired_ids)
            if any(gt.err_class[eid] == TIMELIKE_OBS for eid in fired_ids):
                stats["n_windows_with_timelike_obs_sampled"] += 1
            if any(gt.err_class[eid] == TIMELIKE_BENIGN for eid in fired_ids):
                stats["n_windows_with_timelike_benign_sampled"] += 1

            dec.reset_log()
            corrections, batch_complex = dec.decode_batch(window)

            # Classify this window's time-like firings
            n_fp_here = 0
            fp_labels = []
            for (a, r) in dec.timelike_fired:
                if (a, r) in misread:
                    stats["tl_tp"] += 1
                else:
                    stats["tl_fp"] += 1
                    n_fp_here += 1
                    fp_labels.append(attribute_fp(gt, set(fired_ids), a, r))
            for lbl in fp_labels:
                fp_causes[lbl] += 1
            if n_fp_here:
                stats["n_windows_with_tl_fp"] += 1

            if batch_complex:
                stats["n_forwarded"] += 1
            else:
                wrong = dec.is_logical_error(None, corrections,
                                             bool(obs[s][0]))
                if wrong:
                    stats["n_resolved_wrong"] += 1
                    key = "+".join(sorted(dec.primitives_fired)) or "none"
                    wrong_primitive_sets[key] += 1
                    if n_fp_here:
                        stats["n_wrong_with_tl_fp"] += 1
                    if dec.timelike_fired:
                        stats["n_wrong_with_tl_firing"] += 1
                else:
                    stats["n_resolved_ok"] += 1

    return stats, fp_causes, wrong_primitive_sets


def run_point(d, p, num_shots, num_threads, outdir):
    t0 = time.time()
    gt = build_ground_truth(d, d)  # warm the cache before forking
    gt_class_counts = Counter(CLASS_NAMES[c] for c in gt.err_class)

    per = floor(num_shots / num_threads)
    ss = np.random.SeedSequence(abs(hash((d, p))) % (2**32))
    seeds = ss.generate_state(num_threads)
    thread_args = [
        Args(d, p, per + (num_shots % num_threads if t == num_threads - 1 else 0),
             int(seeds[t]))
        for t in range(num_threads)
    ]

    with Pool(num_threads) as pool:
        results = pool.map(sim, thread_args)

    stats = Counter()
    fp_causes = Counter()
    wrong_sets = Counter()
    for st, fc, ws in results:
        stats.update(st)
        fp_causes.update(fc)
        wrong_sets.update(ws)

    runtime = time.time() - t0
    n = stats["n_windows"]
    tl_total = stats["tl_tp"] + stats["tl_fp"]
    out = {
        "distance": d,
        "error_rate": p,
        "num_shots": n,
        "runtime_seconds": round(runtime, 1),
        **{k: int(v) for k, v in stats.items()},
        "tl_fp_rate_per_window": stats["tl_fp"] / n,
        "tl_fp_fraction_of_firings": (stats["tl_fp"] / tl_total) if tl_total else 0.0,
        "mis_resolved_window_rate": stats["n_resolved_wrong"] / n,
        "forwarded_rate": stats["n_forwarded"] / n,
        "share_of_wrong_windows_with_tl_fp":
            (stats["n_wrong_with_tl_fp"] / stats["n_resolved_wrong"])
            if stats["n_resolved_wrong"] else 0.0,
        "fp_causes": dict(fp_causes.most_common()),
        "wrong_window_primitive_sets": dict(wrong_sets.most_common()),
        "gt_class_counts": dict(gt_class_counts.most_common()),
    }

    makedirs(outdir, exist_ok=True)
    fname = path.join(outdir, f"d={d}_e={p:.4f}.json")
    with open(fname, "w") as f:
        json.dump(out, f, indent=2)

    print(f"d={d} p={p}: shots={n}, {runtime:.0f}s | "
          f"TL firings TP={stats['tl_tp']} FP={stats['tl_fp']} | "
          f"wrong={stats['n_resolved_wrong']} "
          f"({out['mis_resolved_window_rate']:.3e}/window, "
          f"{100*out['share_of_wrong_windows_with_tl_fp']:.1f}% contain a TL FP) | "
          f"forwarded={100*out['forwarded_rate']:.2f}%")
    print(f"   FP causes: {dict(fp_causes.most_common(6))}")
    print(f"   wrong-window primitives: {dict(wrong_sets.most_common(6))}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--distances", nargs="*", type=int,
                        default=DEFAULT_DISTANCES)
    parser.add_argument("-e", "--error_rates", nargs="*", type=float,
                        default=DEFAULT_ERROR_RATES)
    parser.add_argument("-n", "--num_shots", type=int, default=500000,
                        help="shots per (d, p) point")
    parser.add_argument("-o", "--output_dir",
                        default=path.join(REPO_ROOT, "artifacts", "census"))
    args = parser.parse_args()

    num_threads = cpu_count() - 1
    print(f"cpu_count() = {cpu_count()}, using {num_threads} workers")

    t0 = time.time()
    for d in args.distances:
        for p in args.error_rates:
            run_point(d, p, args.num_shots, num_threads, args.output_dir)
    print(f"\nTotal census runtime: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
