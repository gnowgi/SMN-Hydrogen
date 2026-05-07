# ============================================================================
# Diagnostic script for the SMN-vs-inhibition gap (development utility).
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: A development-time utility for diagnosing why the SMN-vs-inhibition
#       difference might be small in a given parameter regime. Not part of the
#       paper's formal results; included for reproducibility.
#
# Produces: numerical output to stdout (not figures).
#
# How to run:
#   python diagnose.py  →  prints diagnostic numerical readout.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""Diagnose why the SMN-vs-inhibition gap is small."""

import numpy as np
from caz_model import CAZ
from inhibition_baseline import (make_smn_caz, make_inhibition_caz,
                                  run_protocol, sweep_halt_duration)

# Run both with a short halt and inspect.
for label, factory in [('SMN', make_smn_caz), ('INH', make_inhibition_caz)]:
    caz = factory()
    res = run_protocol(caz, T_halt=0.02)
    print(f"\n{label}: latency={res['latency']*1000:.1f}ms, "
          f"E_R={res['E_R_at_release']:.3f}")
    # Examine state at key moments
    n = len(caz.log_t)
    rel = res['halt_release_index']
    print(f"  At halt release (idx={rel}, t={caz.log_t[rel]:.3f}):")
    print(f"    theta={caz.log_theta[rel]:.3f}, "
          f"a_L={caz.log_a_L[rel]:.3f}, a_R={caz.log_a_R[rel]:.3f}")
    print(f"    F_L={caz.log_F_L[rel]:.3f}, F_R={caz.log_F_R[rel]:.3f}")
    # 50ms after release
    later = rel + 50
    if later < n:
        print(f"  50ms after release:")
        print(f"    theta={caz.log_theta[later]:.3f}, "
              f"a_L={caz.log_a_L[later]:.3f}, a_R={caz.log_a_R[later]:.3f}")
    # Check what theta does during halt
    halt_start = int(1.0 / 1e-3)
    print(f"  At halt start: theta={caz.log_theta[halt_start]:.3f}")
    print(f"  At halt end:   theta={caz.log_theta[rel]:.3f}")
