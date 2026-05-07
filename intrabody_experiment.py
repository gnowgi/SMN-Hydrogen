# ============================================================================
# Register 5 — intra-body perceptual crossing through mutual reafference.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Two CAZs in one body, each reading the other's theta as part of its own
#       world model. Demonstrates that Lenay-Auvray-Froese-style perceptual
#       crossing is happening *within* a single body, between CAZs, not just
#       between bodies.
#
# Produces:
#   figures/fig9_signature5b_intrabody.{pdf,png}
#
# How to run:
#   python intrabody_experiment.py  →  writes
#   fig9_signature5b_intrabody.{pdf,png}.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Intra-body perceptual crossing: two CAZs in one body building a
coherent perceptual model through mutual reafference.

Architectural claim:
    The same crossing dynamics that occur between two bodies
    (Lenay/Auvray/Froese paradigm) are already happening within
    one body, between CAZs. This is how a multi-CAZ body builds a
    coherent model of the world: each CAZ predicts its own sensory
    consequences, and the residuals carry information about what
    OTHER CAZs in the same body are doing. Without this mutual
    prediction, the body would be a colony of disconnected reflexes.

Concrete scenario:
    A single agent has two CAZs, idealised as:
      CAZ_1 (the 'reaching' arm): joint angle theta_1 sets the
            position of an end-effector in the agent's frame.
      CAZ_2 (the 'tracking' head/eye): joint angle theta_2 directs
            a visual transducer.
    CAZ_2's transducer reads a stimulus whose position phi_2 in
    the visual frame depends on the end-effector position
    (and hence on theta_1). To remain on target, CAZ_2 must update
    its world model in light of what CAZ_1 is doing -- but it has
    no direct access to theta_1, only to its own residual.

    This is intra-body perceptual crossing. The signature is
    structurally identical to the inter-body case (Sig 5):
    CAZ_2's residual carries CAZ_1-specific information that no
    exogenous-stimulus condition reproduces.

Why this matters:
    The trilogy (M1 Ch. 2) describes the CAZ network as
    'self-regulating through dynamical interaction of zones
    mediated by the communication board, not in an external
    supervisory controller.' The mechanism by which zones know
    about each other has been left underspecified. This simulation
    makes it explicit: zones know about each other through the same
    reafference machinery they use to know about the world, with
    the broadcast state x(t) of the multi-CAZ network serving as
    the shared substrate.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from transducer import (
    WorldStimulus, SinglePortTransducer, ReafferencePredictor,
    ReafferenceCAZ,
)

OUT = os.environ.get(
    'SMN_FIGURES_DIR',
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  '..', 'figures')))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.7,
    'legend.frameon': False,
    'figure.dpi': 130,
})

COLOR_INTRA = '#5d3a9b'
COLOR_EXO = '#888888'
COLOR_BLU = '#1f4e79'


def signature5b_intra_body_crossing():
    """
    Two CAZs in ONE body. CAZ_1's mechanical state determines the
    stimulus position seen by CAZ_2's transducer.

    We compare three conditions, parallel to inter-body Sig 5:
      A. Solitary CAZ_2 (CAZ_1 frozen). Static intra-body world.
      B. Crossing: CAZ_1 active. CAZ_2 reads CAZ_1's theta as stimulus.
      C. Decoupled exafference: CAZ_1 active but CAZ_2's transducer
         is reading an INDEPENDENT exogenous stimulus, not CAZ_1.

    Identical statistic to Sig 5: residual ~ partner-specific
    geometric signal. R^2 -> 1 in B, R^2 -> 0 in C.

    The point of this experiment is NOT to produce new numbers (the
    architecture predicts the same numbers as Sig 5). The point is
    to show that the inter-body 'two SMN agents' simulation in Sig 5
    is structurally identical to an intra-body 'two CAZs' simulation,
    so the perceptual crossing mechanism is GENERIC: it works
    wherever two coordinated reafference loops modulate a shared
    sensory substrate, whether across two bodies or within one.
    """
    dt = 5e-3
    T = 30.0
    n = int(T/dt)

    def make_caz():
        rcaz = ReafferenceCAZ()
        rcaz.auto_halt_threshold = 1e9
        rcaz.stim.phi = 0.0
        rcaz.stim_estimate.phi = 0.0
        return rcaz

    def driving_targets(seed):
        rng = np.random.default_rng(seed)
        return rng.uniform(-0.12, 0.12, size=20)

    target_dur = T / 20

    def run_condition(mode: str):
        # Two CAZs in one body. The 'body' here is just the pair.
        caz1 = make_caz()  # 'reaching' CAZ
        caz2 = make_caz()  # 'tracking' CAZ -- its transducer is
                           # affected by caz1's state.
        targets1 = driving_targets(31)
        targets2 = driving_targets(33)
        rng_exo = np.random.default_rng(99)
        exo_targets = rng_exo.uniform(-0.12, 0.12, size=20)

        caz1_thetas = []
        caz2_thetas = []

        for i in range(n):
            t = i*dt
            ti = min(int(t/target_dur), len(targets1)-1)

            if mode == 'solitary':
                # CAZ_1 frozen at zero (the body's other zone is at rest).
                caz1.caz.board.lam = 0.0
                caz2.caz.board.lam = float(targets2[ti])
                # CAZ_2's stimulus is a static intra-body landmark.
                caz2.stim.phi = 0.0
            elif mode == 'crossing':
                # CAZ_1 active. CAZ_2 reads CAZ_1's mechanical state.
                caz1.caz.board.lam = float(targets1[ti])
                caz2.caz.board.lam = float(targets2[ti])
                caz2.stim.phi = caz1.caz.theta  # intra-body crossing
            elif mode == 'decoupled':
                # CAZ_1 active, but CAZ_2's transducer reads an
                # exogenous stimulus uncorrelated with CAZ_1.
                caz1.caz.board.lam = float(targets1[ti])
                caz2.caz.board.lam = float(targets2[ti])
                caz2.stim.phi = float(exo_targets[ti])
            caz1.stim_estimate.phi = 0.0
            caz2.stim_estimate.phi = 0.0
            caz1.step(dt, t)
            caz2.step(dt, t)
            caz1_thetas.append(caz1.caz.theta)
            caz2_thetas.append(caz2.caz.theta)

        return (np.array(caz2.log_r),
                np.array(caz1_thetas),
                np.array(caz2_thetas))

    r_A, _, _ = run_condition('solitary')
    r_B, th1_B, th2_B = run_condition('crossing')
    r_C, th1_C, th2_C = run_condition('decoupled')

    sigma = ReafferenceCAZ().transducer.sigma

    # The partner-as-stimulus signal: how the residual SHOULD look if
    # CAZ_1's theta is the stimulus and the predictor assumes phi_hat=0.
    pred_signal_B = (np.exp(-((th2_B - th1_B)**2)/(sigma**2))
                      - np.exp(-(th2_B**2)/(sigma**2)))
    pred_signal_C = (np.exp(-((th2_C - th1_C)**2)/(sigma**2))
                      - np.exp(-(th2_C**2)/(sigma**2)))

    def r2(x, y):
        x = x - np.mean(x); y = y - np.mean(y)
        c = np.mean(x*y) / (np.std(x)*np.std(y) + 1e-12)
        return float(c**2)

    r2_B = r2(r_B, pred_signal_B)
    r2_C = r2(r_C, pred_signal_C)
    rms_A = float(np.sqrt(np.mean(r_A**2)))
    rms_B = float(np.sqrt(np.mean(r_B**2)))
    rms_C = float(np.sqrt(np.mean(r_C**2)))

    fig = plt.figure(figsize=(10.0, 5.6))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.45,
                          width_ratios=[1.0, 1.0, 1.0])

    # Panel A: schematic of the architecture
    ax = fig.add_subplot(gs[0, 0])
    ax.axis('off')
    ax.text(0.5, 1.0, "A. Architectural setup",
            transform=ax.transAxes, ha='center', fontsize=9.5,
            fontweight='bold')
    ax.text(0.0, 0.82, "single body with TWO CAZs:", transform=ax.transAxes,
            fontsize=8.5)
    ax.text(0.0, 0.68, r"CAZ$_1$:  state $\theta_1$", transform=ax.transAxes,
            fontsize=8.5)
    ax.text(0.05, 0.59, "(e.g. arm joint)", transform=ax.transAxes,
            fontsize=8, color='#555')
    ax.text(0.0, 0.45, r"CAZ$_2$:  state $\theta_2$", transform=ax.transAxes,
            fontsize=8.5)
    ax.text(0.05, 0.36, "(e.g. head/eye joint)", transform=ax.transAxes,
            fontsize=8, color='#555')
    ax.text(0.0, 0.22, r"CAZ$_2$ reads stim. at",
            transform=ax.transAxes, fontsize=8.5)
    ax.text(0.0, 0.13, r"$\varphi_2 = \theta_1$  (crossing)",
            transform=ax.transAxes, fontsize=8.5, color=COLOR_INTRA,
            fontweight='bold')

    # Panel B: residual time series
    ax = fig.add_subplot(gs[0, 1:])
    t_arr = np.arange(n)*dt
    show = slice(0, int(10/dt))
    ax.plot(t_arr[show], r_A[show], color=COLOR_BLU, lw=0.7,
            label='solitary (CAZ$_1$ frozen)')
    ax.plot(t_arr[show], r_B[show], color=COLOR_INTRA, lw=0.9,
            label='intra-body crossing')
    ax.plot(t_arr[show], r_C[show], color=COLOR_EXO, lw=0.7,
            label='decoupled (exogenous stim)')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('CAZ$_2$ residual $r(t)$')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title("B. CAZ$_2$'s reafference residual",
                 fontsize=9.5)

    # Panel C: RMS bar
    ax = fig.add_subplot(gs[1, 0])
    ax.bar(['Solitary', 'Crossing', 'Decoupled'],
           [rms_A, rms_B, rms_C],
           color=[COLOR_BLU, COLOR_INTRA, COLOR_EXO])
    ax.set_ylabel('RMS residual')
    ax.set_title('C. Magnitude', fontsize=9.5)

    # Panel D: R^2 — the structural signature
    ax = fig.add_subplot(gs[1, 1])
    ax.bar(['Crossing', 'Decoupled'], [r2_B, r2_C],
           color=[COLOR_INTRA, COLOR_EXO])
    ax.set_ylabel(r'$R^2$ : residual $\sim$ CAZ$_1$-as-stimulus')
    ax.set_title('D. Structural signature', fontsize=9.5)
    ax.set_ylim(0, 1.1)

    # Panel E: scatter — residual vs partner signal in crossing condition
    ax = fig.add_subplot(gs[1, 2])
    ax.scatter(pred_signal_B[::20], r_B[::20], s=3, alpha=0.4,
               color=COLOR_INTRA, label=f'crossing  $R^2$={r2_B:.3f}')
    ax.scatter(pred_signal_C[::20], r_C[::20], s=3, alpha=0.4,
               color=COLOR_EXO, label=f'decoupled  $R^2$={r2_C:.3f}')
    ax.set_xlabel('Partner-specific signal')
    ax.set_ylabel('Observed residual $r$')
    ax.legend(fontsize=7.5, loc='upper left')
    ax.set_title('E. Residual is the partner signal (in crossing)',
                 fontsize=9.5)

    plt.suptitle(
        'Signature 5b: intra-body perceptual crossing between two CAZs',
        fontsize=10.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUT, 'fig9_signature5b_intrabody.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig9_signature5b_intrabody.pdf'),
                bbox_inches='tight')
    plt.close(fig)

    print('Fig 9 saved (Signature 5b: intra-body crossing).')
    print(f'  RMS solitary:  {rms_A:.4f}')
    print(f'  RMS crossing:  {rms_B:.4f}')
    print(f'  RMS decoupled: {rms_C:.4f}')
    print(f'  R^2 intra-body crossing:   {r2_B:.3f}')
    print(f'  R^2 intra-body decoupled:  {r2_C:.3f}')
    print()
    print('  Same architectural mechanism as Sig 5 (inter-body),')
    print('  same numerical signature, but happening within ONE body')
    print('  between two CAZs that share a sensory substrate.')


if __name__ == '__main__':
    signature5b_intra_body_crossing()
