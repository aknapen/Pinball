'''
Synthetic soft-information (readout confidence) model for ancilla
measurements, consistent with hard outcomes sampled from a Stim detector
error model.

Model
-----
Each ancilla readout is modeled as a projected 1D Gaussian soft outcome

    z ~ N(+mu, 1)   if the qubit is in the state the readout should report
                    (by symmetry we place every true state at +mu),

thresholded at 0: the reported hard outcome is sign(z). A readout is
misclassified exactly when z < 0, which happens with probability
Phi(-mu), where Phi is the standard normal CDF.

mu is calibrated per physical error rate p so that

    Phi(-mu) = 5p,

matching the SI1000 measurement-flip probability used by the circuit:
qLDPC's SI1000NoiseModel (qldpc/circuits/noise_model.py, line 609 in
qLDPC 0.2.6) sets `readout_error=p * 5`, which stim applies as a classical
flip probability on each measurement result (standard SI1000, Gidney et
al., arXiv:2108.10457, Table borrowing the 5p readout flip).

The upstream sampler works at the DEM level, so there is no per-measurement
record to attach analog values to. Instead, soft values are synthesized
*consistently with the sampled ground truth*: for each shot, readouts that
ground_truth.py marks as misread draw z from the wrong-side truncated
Gaussian (z < 0), and all other readouts draw from the correct-side
truncated Gaussian (z > 0). Hard outcomes therefore remain exactly what the
DEM sample produced.

The confidence that a readout was misclassified given the observed analog
value is (equal-prior posterior / likelihood ratio form, as in Pattison et
al. arXiv:2107.13589):

    P(misclassified | z) = 1 / (1 + exp(2 * mu * |z|))  in (0, 0.5].

Limitations (documented, not modeled):
- No amplitude damping or T1 decay during readout, which in real devices
  makes |1> readouts asymmetrically noisy.
- No leakage: leaked states produce out-of-cluster IQ points that soft
  decoders flag easily; here every readout is a clean two-Gaussian mixture.
- Symmetric clusters with unit variance; real IQ clouds are elliptical and
  state-dependent.
- The DEM merges every error mechanism with a pure time-like detector
  footprint (readout flips at 5p, but also reset errors at 2p and ancilla
  idle/gate errors) into one edge of total probability ~7.5p-8.2p. This
  model treats ALL of those as low-|z| readouts. Real soft information can
  only flag genuine readout misclassifications (the 5p part); reset errors
  produce confident-looking, wrong outcomes. The benefit measured with
  this model is therefore an upper bound; a conservative reading should
  scale blocked-true-positive benefits by roughly 5p / 8p.
'''

import numpy as np
from scipy.special import ndtr, ndtri


def mu_for_error_rate(p):
    '''
    Readout separation mu such that the Gaussian misclassification
    probability Phi(-mu) equals the SI1000 measurement flip probability 5p.
    '''
    pm = 5.0 * p
    assert 0.0 < pm < 0.5, f"measurement flip probability {pm} out of range"
    return -ndtri(pm)


def sample_confidences(rng, num_meas_rounds, num_syndromes, misread_sites, mu):
    '''
    Draw per-ancilla-readout confidences-of-misread for one shot.

    Parameters:
        rng (np.random.Generator): random generator
        num_meas_rounds (int): number of ancilla measurement rounds
                               (= num error correction rounds d; detector
                               round r is produced by measurement round r)
        num_syndromes (int): syndromes (X ancillas) per round
        misread_sites (set[tuple[int, int]]): set of (syndrome_index, round)
                               readouts that were actually misread this shot
        mu (float): Gaussian separation from mu_for_error_rate

    Returns:
        (np.ndarray, np.ndarray): (conf, absz), both of shape
        (num_meas_rounds, num_syndromes). conf[r, a] is
        P(misclassified | z) for the readout of ancilla a in measurement
        round r; absz is |z| for the same readout.
    '''
    pm = ndtr(-mu)  # Phi(-mu)
    u = rng.random((num_meas_rounds, num_syndromes))

    # Correct-side truncated Gaussian: z = mu + t with t ~ N(0,1) | t > -mu
    t = ndtri(pm + u * (1.0 - pm))
    z = mu + t

    # Overwrite misread readouts with wrong-side draws:
    # z = mu + t with t ~ N(0,1) | t < -mu  (so z < 0)
    for (a, r) in misread_sites:
        if 0 <= r < num_meas_rounds:
            z[r, a] = mu + ndtri(rng.random() * pm)

    absz = np.abs(z)
    conf = 1.0 / (1.0 + np.exp(2.0 * mu * absz))
    return conf, absz
