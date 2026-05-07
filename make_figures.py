# ============================================================================
# Registers 1, 2, plus single-CAZ traces and noise-robustness.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Generates the four single-CAZ figures: time-series traces, Register 1
#       (tonic load coupling), Register 2 (resumption-latency advantage), and
#       noise-robustness sweeps.
#
# Produces:
#   figures/fig1_traces.{pdf,png}
#   figures/fig2_signature1.{pdf,png}
#   figures/fig3_signature2.{pdf,png}
#   figures/fig4_noise_robustness.{pdf,png}
#
# How to run:
#   python make_figures.py  →  writes 4 figures to figures/.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Generate publication-quality figures for Preprint 1 demonstrating the
two architectural signatures of the SMN haltability operator vs. classical
inhibition.

Figures:
  Fig 1: Time-series traces of theta, F_L, F_R, a_L, a_R, E_R during a
         reach-halt-reverse protocol. Side-by-side SMN vs inhibition.
  Fig 2: Signature 1 -- partner tonic activity scales with active load.
  Fig 3: Signature 2 -- post-halt resumption latency.
  Fig 4: Bonus -- noise robustness with vs without antagonistic tension
         (the third prediction in the trilogy text).

Saves figures to ../figures/ (relative to this script), or to the
directory named by the SMN_FIGURES_DIR environment variable if set.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from caz_model import CAZ, CommunicationBoard, Haltability
from inhibition_baseline import (
    InhibitionBoard, NoAlertHaltability,
    make_smn_caz, make_inhibition_caz,
)
from experiment import run_signature2

OUT = os.environ.get(
    'SMN_FIGURES_DIR',
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  '..', 'figures')))
os.makedirs(OUT, exist_ok=True)

# Common style
plt.rcParams.update({
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.7,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'legend.frameon': False,
    'figure.dpi': 130,
})
COLOR_SMN = '#1f4e79'
COLOR_INH = '#c0392b'


# ---------------------------------------------------------------------------
# Fig 1: trace comparison
# ---------------------------------------------------------------------------

def fig1_traces():
    dt = 1e-3
    T1 = 0.6; T_halt = 0.15; T_total = 1.5
    n = int(T_total / dt)
    smn = make_smn_caz(); smn.board.lam = 0.05; smn.board.halt_gate = 1.0
    inh = make_inhibition_caz(); inh.board.lam = 0.05; inh.board.halt_gate = 1.0
    h_start = int(T1/dt); h_end = int((T1+T_halt)/dt)
    for i in range(n):
        t = i*dt
        for c in (smn, inh):
            if i == h_start: c.board.halt_gate = 0.0
            if i == h_end:
                c.board.halt_gate = 1.0
                c.board.lam = -0.05
            c.step(dt, t)

    fig, axes = plt.subplots(4, 1, figsize=(6.0, 6.5), sharex=True)
    t = np.array(smn.log_t)

    # Joint angle
    ax = axes[0]
    ax.plot(t, smn.log_theta, color=COLOR_SMN, lw=1.4, label='SMN')
    ax.plot(t, inh.log_theta, color=COLOR_INH, lw=1.4, ls='--',
            label='Classical inhibition')
    ax.axvspan(T1, T1+T_halt, color='gray', alpha=0.13)
    ax.text(T1 + T_halt/2, 0.06, 'halt', ha='center', fontsize=8,
            color='dimgray')
    ax.axhline(0, lw=0.4, color='k')
    ax.set_ylabel(r'Joint angle $\theta$ (rad)')
    ax.legend(loc='upper right', fontsize=8)

    # Activations
    ax = axes[1]
    ax.plot(t, smn.log_a_L, color=COLOR_SMN, lw=1.0,
            label=r'$a_L$ flexor (SMN)')
    ax.plot(t, smn.log_a_R, color=COLOR_SMN, lw=1.0, ls='--',
            label=r'$a_R$ extensor (SMN)')
    ax.plot(t, inh.log_a_R, color=COLOR_INH, lw=1.0, ls=':',
            label=r'$a_R$ extensor (inhibition)')
    ax.axvspan(T1, T1+T_halt, color='gray', alpha=0.13)
    ax.set_ylabel('Activation')
    ax.set_ylim(-0.02, 0.5)
    ax.legend(loc='upper left', fontsize=7)

    # Forces
    ax = axes[2]
    ax.plot(t, smn.log_F_L, color=COLOR_SMN, lw=1.0,
            label=r'$F_L$ (SMN)')
    ax.plot(t, smn.log_F_R, color=COLOR_SMN, lw=1.0, ls='--',
            label=r'$F_R$ (SMN)')
    ax.plot(t, inh.log_F_R, color=COLOR_INH, lw=1.0, ls=':',
            label=r'$F_R$ (inhibition)')
    ax.axvspan(T1, T1+T_halt, color='gray', alpha=0.13)
    ax.set_ylabel('Force (N)')
    ax.legend(loc='upper right', fontsize=7)

    # Alert energy
    ax = axes[3]
    ax.plot(t, smn.log_E_R, color=COLOR_SMN, lw=1.4, label=r'SMN: $E_R(t)$')
    ax.plot(t, inh.log_E_R, color=COLOR_INH, lw=1.4, ls=':',
            label=r'Inhibition: $E_R \equiv 0$')
    ax.axvspan(T1, T1+T_halt, color='gray', alpha=0.13)
    ax.set_ylabel('Alert energy')
    ax.set_xlabel('Time (s)')
    ax.legend(loc='upper right', fontsize=8)

    plt.suptitle('SMN haltability vs. classical inhibition: trace comparison',
                 fontsize=10, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, 'fig1_traces.png'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig1_traces.pdf'), bbox_inches='tight')
    plt.close(fig)
    print('Fig 1 saved.')


# ---------------------------------------------------------------------------
# Fig 2: Signature 1 -- partner activity vs active load
# ---------------------------------------------------------------------------

def fig2_signature1():
    loads = np.linspace(0.02, 0.30, 8)
    smn_aR = []; inh_aR = []
    smn_FL = []
    for load in loads:
        c = make_smn_caz(); c.board.lam = float(load)
        for i in range(2000):
            c.step(1e-3, i*1e-3)
        smn_aR.append(np.mean(c.log_a_R[-500:]))
        smn_FL.append(np.mean(c.log_F_L[-500:]))

        c = make_inhibition_caz(); c.board.lam = float(load)
        for i in range(2000):
            c.step(1e-3, i*1e-3)
        inh_aR.append(np.mean(c.log_a_R[-500:]))

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(smn_FL, np.array(smn_aR)*100, 'o-', color=COLOR_SMN, lw=1.5,
            ms=5, label='SMN haltability')
    ax.plot(smn_FL, np.array(inh_aR)*100, 's--', color=COLOR_INH, lw=1.5,
            ms=5, label='Classical inhibition')
    ax.set_xlabel(r'Active-zone load $F_L$ (N)')
    ax.set_ylabel('Partner zone tonic activation (%)')
    ax.set_title('Signature 1: tonic partner activity scales with active load',
                 fontsize=9.5)
    ax.legend(loc='upper left')
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig2_signature1.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig2_signature1.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    print('Fig 2 saved.')


# ---------------------------------------------------------------------------
# Fig 3: Signature 2 -- resumption latency vs halt duration
# ---------------------------------------------------------------------------

def fig3_signature2():
    durations = np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5])
    smn_lat = []; inh_lat = []
    for T_halt in durations:
        c = make_smn_caz(); r = run_signature2(c, T_halt=float(T_halt))
        smn_lat.append(r['latency_ms'])
        c = make_inhibition_caz(); r = run_signature2(c, T_halt=float(T_halt))
        inh_lat.append(r['latency_ms'])
    smn_lat = np.array(smn_lat); inh_lat = np.array(inh_lat)
    gap = inh_lat - smn_lat

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    ax = axes[0]
    ax.semilogx(durations*1000, smn_lat, 'o-', color=COLOR_SMN, lw=1.5,
                ms=5, label='SMN haltability')
    ax.semilogx(durations*1000, inh_lat, 's--', color=COLOR_INH, lw=1.5,
                ms=5, label='Classical inhibition')
    ax.set_xlabel('Halt duration (ms)')
    ax.set_ylabel('Resumption latency (ms)')
    ax.set_title('A. Latency vs halt duration', fontsize=9.5)
    ax.legend(loc='lower left')

    ax = axes[1]
    ax.semilogx(durations*1000, gap, 'D-', color='#2c6e49', lw=1.5, ms=5)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('Halt duration (ms)')
    ax.set_ylabel('SMN advantage: $\\Delta$ latency (ms)')
    ax.set_title('B. SMN advantage over inhibition', fontsize=9.5)

    plt.suptitle(
        'Signature 2: small-amplitude post-halt reversal latency',
        fontsize=10, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig3_signature2.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig3_signature2.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    print('Fig 3 saved.')


# ---------------------------------------------------------------------------
# Fig 4: noise robustness -- antagonistic tension hypothesis
# ---------------------------------------------------------------------------

def fig4_noise_robustness():
    """Test whether antagonistic CAZs are more noise-robust than
    single-pair systems with reduced antagonist gain.

    This corresponds to prediction (3) in the M1 conclusion: 'perturbation
    studies should reveal faster error correction when antagonistic
    tension is preserved vs pharmacologically reduced.'

    Protocol: hold target lam=0.02, inject force perturbations, measure
    RMS deviation. Compare full antagonism (default) vs reduced antagonist
    (extensor F_max scaled by 0.3).
    """
    rng = np.random.default_rng(42)
    dt = 1e-3
    T = 4.0
    n = int(T/dt)

    def run_with_perturbation(F_max_R: float):
        c = make_smn_caz()
        c.Z_R.F_max = F_max_R
        c.board.lam = 0.02
        c.board.halt_gate = 1.0
        # Inject random small perturbations to theta_dot
        thetas = []
        for i in range(n):
            t = i*dt
            # Random brief torque perturbations every ~200ms
            if i % 200 == 100:
                c.theta_dot += rng.normal(0, 0.4)
            c.step(dt, t)
            thetas.append(c.theta)
        thetas = np.array(thetas)
        # Skip first 0.5 s (settling)
        thetas = thetas[int(0.5/dt):]
        return float(np.sqrt(np.mean((thetas - 0.02)**2)))

    F_max_levels = np.array([10.0, 7.0, 5.0, 3.0, 1.5, 1.0, 0.5])
    rms = []
    for F in F_max_levels:
        # average over a few trials for stability
        trials = [run_with_perturbation(float(F)) for _ in range(5)]
        rms.append(np.mean(trials))
    rms = np.array(rms)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(F_max_levels, rms*1000, 'o-', color=COLOR_SMN, lw=1.5, ms=5)
    ax.set_xlabel(r'Antagonist max force $F_R^{max}$ (N)')
    ax.set_ylabel('RMS posture deviation (mrad)')
    ax.set_title(
        'Prediction 3: posture stability scales with antagonist tension',
        fontsize=9.5)
    ax.invert_xaxis()  # 'reducing' antagonism on x-axis
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig4_noise_robustness.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig4_noise_robustness.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    print('Fig 4 saved.')


if __name__ == '__main__':
    fig1_traces()
    fig2_signature1()
    fig3_signature2()
    fig4_noise_robustness()
    print('\nAll figures generated in', OUT)
