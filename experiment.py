# ============================================================================
# Small-amplitude reversal protocol where alert energy is detectable.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Refines the original SMN-vs-inhibition protocol with reversals small
#       enough that the partner zone does not saturate on release. Used as a
#       sanity check on the architectural distinction.
#
# Produces: numerical output to stdout (not figures).
#
# How to run:
#   python experiment.py  →  prints reversal-protocol numerical summary.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Better experiment: small-amplitude reversals where saturation does NOT
dominate, so alert energy actually matters.

The original protocol used lambda swings of +/-0.4 rad, which saturated
the partner zone immediately on release regardless of architecture --
making the prediction untestable.

The right test: small reversals (e.g. +/-0.05 rad) where the position
error is below saturation, so the partner's contribution to drive
depends on its alert-energy state.

We also separate two distinct measurable signatures:

  Signature 1: Tonic activity of the inactive zone scales with active
  zone load. SMN predicts a_R > co_contraction during sustained Z_L
  activity; classical inhibition predicts a_R = co_contraction (flat).

  Signature 2: Resumption latency for a small, quick reversal is
  shorter under SMN than under inhibition. Quantify the gap.

Both are independently measurable in motor-physiology experiments
(EMG, force-plate dynamics).
"""

from __future__ import annotations
import numpy as np

from caz_model import CAZ, CommunicationBoard, Haltability
from inhibition_baseline import (
    InhibitionBoard, NoAlertHaltability, make_smn_caz, make_inhibition_caz,
)


def run_signature1(caz: CAZ, dt: float = 1e-3, T: float = 3.0,
                   lam: float = 0.05, load_step_t: float = 1.0,
                   load_step_lam: float = 0.15) -> dict:
    """Signature 1: does the inactive zone's tonic activity scale with
    active zone load?

    Protocol: track lam=0.05 for 1 s (low load on flexor), then step up
    to lam=0.15 (higher load on flexor). Measure mean activation a_R
    of the EXTENSOR (the alert partner) during the second epoch.
    """
    n = int(T / dt)
    caz.board.lam = lam
    caz.board.halt_gate = 1.0
    step_idx = int(load_step_t / dt)
    for i in range(n):
        t = i * dt
        if i == step_idx:
            caz.board.lam = load_step_lam
        caz.step(dt, t)
    a_R_low = float(np.mean(caz.log_a_R[int(0.5/dt):step_idx]))
    a_R_high = float(np.mean(caz.log_a_R[step_idx + int(0.3/dt):n]))
    return {'a_R_low': a_R_low, 'a_R_high': a_R_high,
            'delta': a_R_high - a_R_low}


def run_signature2(caz: CAZ, dt: float = 1e-3,
                   T1: float = 1.0, T_halt: float = 0.05, T_total: float = 2.0,
                   lam_a: float = 0.05, lam_b: float = -0.05) -> dict:
    """Signature 2: small-amplitude reversal latency.

    Move flexor target to lam_a, halt briefly, release with lam_b.
    Measure time-to-zero-crossing after release.
    """
    n = int(T_total / dt)
    caz.board.lam = lam_a
    caz.board.halt_gate = 1.0
    halt_start_idx = int(T1 / dt)
    halt_end_idx = int((T1 + T_halt) / dt)
    release_idx = None
    cross_idx = None
    for i in range(n):
        t = i * dt
        if i == halt_start_idx:
            caz.board.halt_gate = 0.0
        if i == halt_end_idx:
            caz.board.halt_gate = 1.0
            caz.board.lam = lam_b
            release_idx = i
        if (release_idx is not None and cross_idx is None
                and caz.theta < 0.0):
            cross_idx = i
        caz.step(dt, t)
    if cross_idx is None or release_idx is None:
        latency = float('nan')
    else:
        latency = (cross_idx - release_idx) * dt
    return {
        'latency_ms': latency * 1000 if latency == latency else float('nan'),
        'E_R_at_release': caz.log_E_R[release_idx] if release_idx else 0.0,
    }


def run_signature2_sweep(halt_durations: np.ndarray, dt: float = 1e-3) -> dict:
    smn_lat, inh_lat = [], []
    smn_E, inh_E = [], []
    for T_halt in halt_durations:
        caz = make_smn_caz()
        r = run_signature2(caz, dt=dt, T_halt=float(T_halt))
        smn_lat.append(r['latency_ms']); smn_E.append(r['E_R_at_release'])
        caz = make_inhibition_caz()
        r = run_signature2(caz, dt=dt, T_halt=float(T_halt))
        inh_lat.append(r['latency_ms']); inh_E.append(r['E_R_at_release'])
    return {
        'durations': halt_durations,
        'smn_latency': np.array(smn_lat),
        'inh_latency': np.array(inh_lat),
        'smn_E': np.array(smn_E),
        'inh_E': np.array(inh_E),
    }


if __name__ == '__main__':
    print("=" * 60)
    print("Signature 1: tonic partner activity scales with active load?")
    print("=" * 60)
    for load in [0.02, 0.05, 0.10, 0.15, 0.20]:
        caz_smn = make_smn_caz()
        caz_smn.board.lam = load
        for i in range(2000):
            caz_smn.step(1e-3, i * 1e-3)
        a_R_smn = float(np.mean(caz_smn.log_a_R[-500:]))

        caz_inh = make_inhibition_caz()
        caz_inh.board.lam = load
        for i in range(2000):
            caz_inh.step(1e-3, i * 1e-3)
        a_R_inh = float(np.mean(caz_inh.log_a_R[-500:]))

        print(f"  lambda={load:.2f}  SMN a_R={a_R_smn:.4f}  "
              f"INH a_R={a_R_inh:.4f}  diff={a_R_smn-a_R_inh:+.4f}")

    print()
    print("=" * 60)
    print("Signature 2: small-amplitude reversal latency")
    print("=" * 60)
    for T_halt in [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]:
        caz = make_smn_caz()
        r_smn = run_signature2(caz, T_halt=T_halt)
        caz = make_inhibition_caz()
        r_inh = run_signature2(caz, T_halt=T_halt)
        print(f"  T_halt={T_halt*1000:5.0f}ms  "
              f"SMN={r_smn['latency_ms']:6.1f}ms  "
              f"INH={r_inh['latency_ms']:6.1f}ms  "
              f"gap={r_inh['latency_ms']-r_smn['latency_ms']:+5.1f}ms  "
              f"E_R={r_smn['E_R_at_release']:.3f}")
