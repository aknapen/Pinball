'''
Instrumented wrappers around Pinball / PinballSoftGate that log every
primitive firing. Logging costs nothing when the plain (non-instrumented)
classes are used; the upstream classes are untouched.

Log contents after one decode_batch call (reset with reset_log()):
    timelike_fired:   list of (syndrome_index, meas_round) time-like clears,
                      where meas_round = i-1 identifies the readout the
                      primitive hypothesizes was misread
    timelike_blocked: list of (syndrome_index, meas_round) pattern matches
                      suppressed by the soft gate (PinballSoftGate only)
    primitives_fired: set of primitive names that changed any state in this
                      window: subset of {"timelike", "space_bulk",
                      "space_edge", "spacetime", "hook"}
'''

import numpy as np

from src.predecoders_soft import RoundTrackingPinball, PinballSoftGate


class InstrumentationMixin:
    '''Mixin over RoundTrackingPinball-derived classes.'''

    def reset_log(self):
        self.timelike_fired = []
        self.timelike_blocked = []
        self.primitives_fired = set()

    def decode_batch(self, syndrome_batch):
        if not hasattr(self, "timelike_fired"):
            self.reset_log()
        return super().decode_batch(syndrome_batch)

    def _clear_measurement_errors(self, prev_syndrome, curr_syndrome):
        meas_round = self._pair_index - 1
        for inx in range(self.num_syndromes):
            andval = curr_syndrome[inx] & prev_syndrome[inx]
            if andval:
                if self._gate_allows(meas_round, inx):
                    curr_syndrome[inx] ^= andval
                    prev_syndrome[inx] ^= andval
                    self.timelike_fired.append((inx, meas_round))
                    self.primitives_fired.add("timelike")
                else:
                    self.timelike_blocked.append((inx, meas_round))

    def _diffwrap(self, name, method, syndromes, corrections):
        before = [s.copy() for s in syndromes]
        method(*syndromes, corrections)
        if any(not np.array_equal(b, s) for b, s in zip(before, syndromes)):
            self.primitives_fired.add(name)

    def _clear_bulk_data_errors(self, syndrome, corrections):
        self._diffwrap("space_bulk", super()._clear_bulk_data_errors,
                       (syndrome,), corrections)

    def _clear_edge_data_errors(self, syndrome, corrections):
        self._diffwrap("space_edge", super()._clear_edge_data_errors,
                       (syndrome,), corrections)

    def _clear_spacetime_errors(self, prev_syndrome, curr_syndrome, corrections):
        self._diffwrap("spacetime", super()._clear_spacetime_errors,
                       (prev_syndrome, curr_syndrome), corrections)

    def _clear_hook_errors(self, prev_syndrome, curr_syndrome, corrections):
        self._diffwrap("hook", super()._clear_hook_errors,
                       (prev_syndrome, curr_syndrome), corrections)


class InstrumentedPinball(InstrumentationMixin, RoundTrackingPinball):
    '''Upstream Pinball behavior + firing logs.'''
    pass


class InstrumentedPinballSoftGate(InstrumentationMixin, PinballSoftGate):
    '''Soft-gated Pinball + firing logs (including blocked matches).'''
    pass
