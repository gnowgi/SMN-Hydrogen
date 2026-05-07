# ============================================================================
# Parameter-perturbation sweeps for Registers 1 and 2.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Verifies that Registers 1 and 2 are robust to ±50% perturbations of the
#       four key haltability parameters (rho, tau_E, beta, gamma). Produces a
#       printed table; the table's qualitative conclusion (Registers remain
#       positive across all perturbation rows) is referenced in the paper.
#
# Produces: numerical output to stdout (not figures).
#
# How to run:
#   python robustness.py  →  prints robustness table to stdout.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Robustness analysis for Preprint 1.

Confirm both signatures (Signature 1: tonic load coupling, Signature 2:
resumption-latency advantage) hold across +/-50% perturbations of the
four key haltability parameters: rho, tau_E, beta (g_bias), gamma (g_gain).

This addresses the inevitable reviewer question: 'are the predicted
signatures artifacts of fine-tuned parameters?'
"""

from __future__ import annotations
import numpy as np

from caz_model import CAZ, CommunicationBoard, Haltability
from inhibition_baseline import (
    InhibitionBoard, NoAlertHaltability, make_smn_caz, make_inhibition_caz,
)


def smn_with_params(rho, tau_E, g_bias, g_gain):
    halt = Haltability(rho=rho, tau_E=tau_E, g_bias=g_bias, g_gain=g_gain)
    caz = CAZ(halt=halt)
    return caz


def signature1_for(rho, tau_E, g_bias, g_gain, lam=0.10) -> float:
    """Returns the difference SMN - INH in steady-state partner activation."""
    c_smn = smn_with_params(rho, tau_E, g_bias, g_gain)
    c_smn.board.lam = lam
    for i in range(2000):
        c_smn.step(1e-3, i*1e-3)
    smn_a_R = float(np.mean(c_smn.log_a_R[-500:]))

    c_inh = make_inhibition_caz()
    c_inh.board.lam = lam
    for i in range(2000):
        c_inh.step(1e-3, i*1e-3)
    inh_a_R = float(np.mean(c_inh.log_a_R[-500:]))
    return smn_a_R - inh_a_R


def signature2_for(rho, tau_E, g_bias, g_gain,
                   T1=1.0, T_halt=0.05, T_total=2.0,
                   lam_a=0.05, lam_b=-0.05) -> float:
    """Returns the latency-advantage of SMN over inhibition (ms)."""
    def run(c):
        n = int(T_total/1e-3)
        c.board.lam = lam_a; c.board.halt_gate = 1.0
        h_start = int(T1/1e-3); h_end = int((T1+T_halt)/1e-3)
        rel = None; cross = None
        for i in range(n):
            t = i*1e-3
            if i == h_start: c.board.halt_gate = 0.0
            if i == h_end:
                c.board.halt_gate = 1.0; c.board.lam = lam_b; rel = i
            if rel is not None and cross is None and c.theta < 0.0:
                cross = i
            c.step(1e-3, t)
        return (cross-rel)*1.0 if (cross is not None and rel is not None) else float('nan')

    smn_lat = run(smn_with_params(rho, tau_E, g_bias, g_gain))
    inh_lat = run(make_inhibition_caz())
    return inh_lat - smn_lat


# Default parameters
RHO0, TAU0, B0, G0 = 0.20, 1.5, 0.05, 1.5

print('=' * 76)
print('ROBUSTNESS ANALYSIS')
print('=' * 76)

# Sweep each parameter ±50% holding others at default
for label, key, vals in [
    ('rho     (build rate)',     'rho',    np.linspace(0.10, 0.30, 5)),
    ('tau_E   (decay tau)',      'tau_E',  np.linspace(0.75, 2.25, 5)),
    ('g_bias  (Sig.1 coupling)', 'g_bias', np.linspace(0.025, 0.075, 5)),
    ('g_gain  (Sig.2 coupling)', 'g_gain', np.linspace(0.75, 2.25, 5)),
]:
    print(f'\nVarying {label}:')
    print(f'{"value":>10}  {"Sig1 (Δ a_R)":>14}  {"Sig2 (Δ ms)":>14}')
    for v in vals:
        params = {'rho': RHO0, 'tau_E': TAU0, 'g_bias': B0, 'g_gain': G0}
        params[key] = float(v)
        s1 = signature1_for(**params)
        s2 = signature2_for(**params)
        print(f'{v:>10.3f}  {s1:>14.4f}  {s2:>14.2f}')

print()
print('=' * 76)
print('Both signatures should remain positive (SMN > INH) across all rows.')
print('=' * 76)
