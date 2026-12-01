'''
Tests for the soft-gated / instrumented Pinball variants.

Run from the repo root:  pytest tests/
'''

import sys
from os import path
import pickle

import numpy as np
import pytest

sys.path.insert(0, path.abspath(path.join(path.dirname(__file__), "..")))

from src import utils
from src.predecoders import Pinball
from src.predecoders_soft import PinballSoftGate
from src.instrumented import InstrumentedPinball, InstrumentedPinballSoftGate
from src.ground_truth import build_ground_truth, PURE_MEAS
from src.soft_readout import mu_for_error_rate, sample_confidences
from scipy.special import ndtr


def _sample_windows(d, p, num_shots, seed):
    '''Sample syndrome windows + error ids, mirroring upstream usage.'''
    metadir = path.abspath(path.join(path.dirname(__file__), "..",
                                     "metadata", f"d={d}"))
    with open(path.join(metadir, "detectors_to_syndromes_map.pkl"), "rb") as f:
        d2s = pickle.load(f)

    circuit = utils.generate_stim_circuit(distance=d, error_rate=p, num_rounds=d)
    dem = circuit.detector_error_model(decompose_errors=True)
    sampler = dem.compile_sampler(seed=seed)
    num_detector_rounds = d + 1

    detector_shots, obs_shots, error_shots = sampler.sample(
        shots=num_shots, return_errors=True)
    syndromes = utils.generate_syndromes_array(
        detector_shots, d2s, d, num_detector_rounds)
    syndromes = syndromes.reshape(num_shots, num_detector_rounds, -1)
    return syndromes, obs_shots, error_shots


@pytest.mark.parametrize("d,p", [(3, 0.001), (5, 0.001), (7, 0.002)])
def test_threshold_zero_matches_upstream_bit_for_bit(d, p):
    '''PinballSoftGate(threshold=0) and the instrumented classes must
    reproduce upstream Pinball exactly on identical samples.'''
    num_shots = 400
    syndromes, _, _ = _sample_windows(d, p, num_shots, seed=1234)
    R = d + 1

    upstream = Pinball(d, R)
    rng = np.random.default_rng(0)
    mu = mu_for_error_rate(p)

    for s in range(num_shots):
        window = syndromes[s]
        if not np.any(window):
            continue

        ref_corr, ref_complex = upstream.decode_batch(window.copy())

        soft = PinballSoftGate(d, R, threshold=0.0)
        conf, _ = sample_confidences(rng, d, upstream.num_syndromes, set(), mu)
        soft.set_confidences(conf)
        got_corr, got_complex = soft.decode_batch(window.copy())
        assert np.array_equal(ref_corr, got_corr)
        assert bool(ref_complex) == bool(got_complex)

        instr = InstrumentedPinball(d, R)
        instr.reset_log()
        got_corr, got_complex = instr.decode_batch(window.copy())
        assert np.array_equal(ref_corr, got_corr)
        assert bool(ref_complex) == bool(got_complex)

        isoft = InstrumentedPinballSoftGate(d, R, threshold=0.0)
        isoft.set_confidences(conf)
        isoft.reset_log()
        got_corr, got_complex = isoft.decode_batch(window.copy())
        assert np.array_equal(ref_corr, got_corr)
        assert bool(ref_complex) == bool(got_complex)
        assert len(isoft.timelike_blocked) == 0


def test_single_pure_meas_error_fires_at_ground_truth_site():
    '''A shot containing exactly one PURE_MEAS DEM error must make the
    time-like primitive fire at exactly the (ancilla, round) that
    ground_truth reports as misread (validates the round convention).'''
    d = 5
    gt = build_ground_truth(d, d, use_cache=False)
    R = d + 1

    checked = 0
    for eid in range(gt.num_errors):
        if gt.err_class[eid] != PURE_MEAS:
            continue
        a, r = gt.pure_meas_site[eid]
        # Build the syndrome window this single error produces
        num_syn = (d + 1) * ((d - 1) // 2)
        window = np.zeros((R, num_syn), dtype=np.uint8)
        for (rr, aa) in gt.err_xdets[eid]:
            window[rr, aa] = 1

        assert gt.misread_measurements([eid]) == {(a, r)}

        instr = InstrumentedPinball(d, R)
        instr.reset_log()
        corr, batch_complex = instr.decode_batch(window.copy())
        assert instr.timelike_fired == [(a, r)]
        assert not batch_complex
        assert not np.any(corr)
        checked += 1
    assert checked > 0


def test_gate_blocks_when_confident():
    '''With confidences pinned below the threshold, no time-like clear may
    happen; a blocked match at a BULK ancilla must be forwarded (window
    stays complex). Note: at edge ancillas the edge primitive consumes a
    blocked pattern with two cancelling corrections instead, so the window
    stays simple there -- that behavior is covered by the census, not
    asserted here.'''
    d = 5
    gt = build_ground_truth(d, d, use_cache=False)
    R = d + 1
    num_syn = (d + 1) * ((d - 1) // 2)
    num_cols = (d - 1) // 2

    def is_edge_ancilla(a):
        row, col = a // num_cols, a % num_cols
        return (row % 2 == 1 and col == 0) or \
               (row % 2 == 0 and col == num_cols - 1)

    eid = next(i for i in range(gt.num_errors)
               if gt.err_class[i] == PURE_MEAS
               and not is_edge_ancilla(gt.pure_meas_site[i][0]))
    window = np.zeros((R, num_syn), dtype=np.uint8)
    for (rr, aa) in gt.err_xdets[eid]:
        window[rr, aa] = 1

    isoft = InstrumentedPinballSoftGate(d, R, threshold=0.4)
    isoft.set_confidences(np.full((d, num_syn), 1e-6))
    isoft.reset_log()
    _, batch_complex = isoft.decode_batch(window.copy())
    assert isoft.timelike_fired == []
    assert len(isoft.timelike_blocked) >= 1
    assert batch_complex


def test_soft_readout_consistency():
    '''Misread readouts draw z < 0 (confidence of the reported outcome is
    low); confidences lie in (0, 0.5]; misclassification mass matches 5p.'''
    rng = np.random.default_rng(42)
    p = 1e-3
    mu = mu_for_error_rate(p)
    assert abs(ndtr(-mu) - 5 * p) < 1e-12

    misread = {(2, 1), (0, 3)}
    conf, absz = sample_confidences(rng, 5, 4, misread, mu)
    assert conf.shape == (5, 4) and absz.shape == (5, 4)
    assert np.all(conf > 0) and np.all(conf <= 0.5)
    # Misread sites were drawn from the wrong-side tail: |z| is small there
    # with overwhelming probability, giving higher confidence-of-misread
    # than the typical correct readout.
    for (a, r) in misread:
        assert conf[r, a] >= np.median(conf)
