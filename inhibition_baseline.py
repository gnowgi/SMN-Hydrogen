# ============================================================================
# SMN-vs-classical-inhibition comparison protocol.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Defines the comparison protocol used by Registers 1, 2, and the
#       robustness analysis. Both an entry point (running it prints summary
#       numbers) and a library (imported by experiment.py, make_figures.py,
#       robustness.py, diagnose.py).
#
# Produces: numerical output to stdout (not figures).
#
# How to run:
#   python inhibition_baseline.py  →  prints summary numbers for the SMN vs
#   inhibition protocol.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Inhibition baseline and the SMN-vs-inhibition comparison.

We run two CAZs in parallel through the same task:
  (a) an SMN-haltability CAZ as defined in caz_model.py
  (b) a classical-inhibition CAZ where halt = drive-to-zero of both zones
      and the partner has no alert dynamics.

The task is a 'reach-and-halt' protocol:
  - t in [0, T1]: track lambda = 0.4 (flex)
  - t in [T1, T1+T_halt]: HALT  (gate = 0 for both architectures)
  - t in [T1+T_halt, T2]: resume tracking lambda = -0.4 (extend)
  - measure resumption latency: time from halt-release to crossing
    a threshold near the new target.

Hypothesis (the SMN architecture's prediction):
  Resumption latency under SMN haltability is SHORTER than under
  classical inhibition, with the gap growing as halt duration shrinks
  -- because the partner zone has built up alert energy during the
  active phase and is poised to take over.

The simulation generates a quantitative signature: latency vs halt
duration, distinguishable between the two architectures.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

from caz_model import CAZ, SensationModulator, CommunicationBoard, Haltability


@dataclass
class InhibitionBoard(CommunicationBoard):
    """Same as CommunicationBoard but ignores partner alert energy."""

    def commands(self, theta: float, theta_dot: float,
                 alert_bias: float, alert_gain: float) -> tuple[float, float]:
        # Classical inhibition: alert is ignored. Co-contraction
        # remains at baseline. During halt, both zones drop to baseline
        # tone (same as the SMN halt). The differentiating feature is
        # that the partner zone has no alert term *outside* the halt
        # either: tonic activity does NOT scale with active load, and
        # the partner is not 'primed' for resumption.
        if self.halt_gate < 0.5:
            return self.co_contraction, self.co_contraction
        err = self.lam - theta
        drive = self.gain_p * err - self.gain_d * theta_dot
        if drive >= 0:
            a_L = float(np.clip(drive, 0.0, 1.0))
            a_R = float(np.clip(self.co_contraction, 0.0, 1.0))
        else:
            a_R = float(np.clip(-drive, 0.0, 1.0))
            a_L = float(np.clip(self.co_contraction, 0.0, 1.0))
        return a_L, a_R


@dataclass
class NoAlertHaltability(Haltability):
    """Stub: classical inhibition has no alert dynamics."""
    def step(self, F_L: float, dt: float) -> float:
        self.E_R = 0.0
        return 0.0
    def alert_activation(self) -> float:
        return 0.0


def make_smn_caz() -> CAZ:
    return CAZ()


def make_inhibition_caz() -> CAZ:
    caz = CAZ(
        board=InhibitionBoard(),
        halt=NoAlertHaltability(),
    )
    return caz


# ---------------------------------------------------------------------------
# The reach-halt-reverse protocol
# ---------------------------------------------------------------------------

def run_protocol(caz: CAZ, dt: float = 1e-3,
                 T1: float = 1.0, T_halt: float = 0.05, T2: float = 2.5,
                 lam_a: float = 0.4, lam_b: float = -0.4,
                 threshold: float = -0.2) -> dict:
    """Drive a CAZ through reach -> halt -> reverse-reach.

    Returns a dict with the latency-to-threshold after halt release.
    """
    n = int(T2 / dt)
    halt_release_index = None
    threshold_cross_index = None

    # Phase A: track lam_a
    caz.board.lam = lam_a
    caz.board.halt_gate = 1.0
    halt_start_idx = int(T1 / dt)
    halt_end_idx = int((T1 + T_halt) / dt)

    for i in range(n):
        t = i * dt
        if i == halt_start_idx:
            caz.board.halt_gate = 0.0
        if i == halt_end_idx:
            caz.board.halt_gate = 1.0
            caz.board.lam = lam_b
            halt_release_index = i
        if (halt_release_index is not None
                and threshold_cross_index is None
                and caz.theta < threshold):
            threshold_cross_index = i
        caz.step(dt, t)

    if threshold_cross_index is None:
        latency = float('nan')
    else:
        latency = (threshold_cross_index - halt_release_index) * dt

    # Final-phase alert energy at moment of halt release
    if halt_release_index is not None and halt_release_index < len(caz.log_E_R):
        E_R_at_release = caz.log_E_R[halt_release_index]
    else:
        E_R_at_release = float('nan')

    return {
        'latency': latency,
        'E_R_at_release': E_R_at_release,
        'halt_release_index': halt_release_index,
        'threshold_cross_index': threshold_cross_index,
    }


def sweep_halt_duration(caz_factory, durations: np.ndarray,
                        dt: float = 1e-3) -> dict:
    """Run the protocol across a range of halt durations."""
    latencies = []
    E_Rs = []
    for T_halt in durations:
        caz = caz_factory()
        result = run_protocol(caz, dt=dt, T_halt=float(T_halt))
        latencies.append(result['latency'])
        E_Rs.append(result['E_R_at_release'])
    return {
        'durations': durations,
        'latencies': np.array(latencies),
        'E_Rs': np.array(E_Rs),
    }


if __name__ == '__main__':
    # Quick smoke test
    caz = make_smn_caz()
    res = run_protocol(caz)
    print(f"SMN: latency={res['latency']*1000:.1f}ms, "
          f"E_R_at_release={res['E_R_at_release']:.3f}")

    caz = make_inhibition_caz()
    res = run_protocol(caz)
    print(f"Inh: latency={res['latency']*1000:.1f}ms, "
          f"E_R_at_release={res['E_R_at_release']:.3f}")
