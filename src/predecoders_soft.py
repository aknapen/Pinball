'''
Soft-information-gated variant of the Pinball predecoder.

PinballSoftGate behaves exactly like upstream `predecoders.Pinball`, except
that the time-like primitive (`_clear_measurement_errors`) fires on a
matched pattern only if the confidence-of-misread of the implicated readout
exceeds a threshold. With threshold = 0 (confidences are strictly positive)
or with no confidences supplied, it reproduces upstream Pinball bit for bit
(verified by tests/test_softgate_equivalence.py).

No upstream file is modified; everything here subclasses Pinball.
'''

import numpy as np

from src.predecoders import Pinball


class RoundTrackingPinball(Pinball):
    '''
    Pinball with the decode_batch loop re-stated locally so that decode()
    knows which pair of detector rounds it is processing. Semantically
    identical to Pinball.decode_batch (which runs Predecoder.decode_batch's
    loop and then clears edge errors in the final round).

    While processing the pair (prev_syndrome, curr_syndrome) =
    (round i-1, round i), self._pair_index == i. The time-like primitive
    firing at ancilla a in that pair hypothesizes that the readout of
    ancilla a in measurement round i-1 was misread.
    '''

    def decode_batch(self, syndrome_batch):
        assert (syndrome_batch.shape[0] == self.batch_size)

        batch_corrections = np.zeros(self.num_data_qubits, dtype=np.uint8)
        prev_syndrome = np.zeros(syndrome_batch.shape[1], dtype=np.uint8)

        for i, curr_syndrome in enumerate(syndrome_batch):
            self._pair_index = i
            (corrections, _) = self.decode(prev_syndrome, curr_syndrome)
            batch_corrections ^= corrections
            prev_syndrome = curr_syndrome

        self._clear_edge_data_errors(syndrome_batch[-1], batch_corrections)

        batch_complex = np.any(syndrome_batch)
        return batch_corrections, batch_complex

    def _gate_allows(self, meas_round, syndrome_index):
        '''Hook for subclasses: may the time-like primitive fire for the
        readout (syndrome_index, meas_round)? Base Pinball always fires.'''
        return True

    def _clear_measurement_errors(self, prev_syndrome, curr_syndrome):
        meas_round = self._pair_index - 1
        for inx in range(self.num_syndromes):
            andval = curr_syndrome[inx] & prev_syndrome[inx]
            if andval and self._gate_allows(meas_round, inx):
                curr_syndrome[inx] ^= andval
                prev_syndrome[inx] ^= andval


class PinballSoftGate(RoundTrackingPinball):
    '''
    Pinball whose time-like primitive is gated by synthetic readout
    confidence (see src/soft_readout.py).

    Parameters:
        distance (int): code distance
        batch_size (int): number of syndrome rounds per batch
        threshold (float): the time-like primitive fires only when the
            confidence-of-misread of the round i-1 readout is strictly
            greater than this threshold. 0 reproduces upstream Pinball.
    '''

    def __init__(self, distance, batch_size, threshold=0.0):
        super().__init__(distance, batch_size)
        self.threshold = threshold
        self._conf = None

    def set_confidences(self, conf):
        '''
        Supply this shot's per-readout confidences-of-misread: an array of
        shape (num_meas_rounds, num_syndromes), indexed [round, ancilla].
        Pass None to disable gating (behaves like upstream Pinball).
        '''
        self._conf = conf

    def _gate_allows(self, meas_round, syndrome_index):
        if self._conf is None or meas_round < 0:
            # meas_round == -1 pairs the virtual all-zero round with round 0
            # and can never produce a time-like match anyway.
            return True
        return self._conf[meas_round, syndrome_index] > self.threshold
