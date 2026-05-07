# ============================================================================
# Register 7 — shared intentionality through mutual adaptation (hypothesis).
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Two SMNs in mutual contact, each reading the other through reafference.
#       When both adapt their world models from residuals, mutual residuals
#       decay to noise floor — the architectural form of shared intentionality.
#       This register is explicitly a hypothesis; the simulation is an existence
#       proof, not biological validation.
#
# Produces:
#   figures/fig10_signature7_shared_intentionality.{pdf,png}
#
# How to run:
#   python shared_intentionality_experiment.py  →  writes
#   fig10_signature7_shared_intentionality.{pdf,png}.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Signature 7: shared intentionality through mutual adaptation
(hypothesis).

Architectural claim. Once both agents have functioning reafference
predictors AND adapt their world models from residuals, their mutual
crossing dynamics tend toward a stable equilibrium: each agent's
predictions become consistent with the other's actions, and the
mutual residuals decay. This stable equilibrium is the SMN's
architectural form of SHARED INTENTIONALITY: joint coordination of
two agents in mutual contact (a high-five, two children rolling a
ball, two people clapping in time).

The implementation runs three conditions:

  - 'mutual'      : both agents adapt (track_world_rate > 0 on each).
  - 'asymmetric'  : only agent 1 adapts.
  - 'neither'     : no adaptation.

The mutual condition's joint residual sqrt(r1^2 + r2^2) decays
substantially relative to the neither-adapt control. The signature is
existence-proof only; biological validation is not claimed.

A separate 'hallucination' / sustained-crossing-without-referent
register is discussed in the paper's deferred-questions section but
is not implemented here.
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

COLOR_A = '#1f4e79'
COLOR_B = '#a04000'
COLOR_BOTH = '#5d3a9b'
COLOR_GROUND = '#888888'


# ---------------------------------------------------------------------------
# Signature 7: shared intentionality through mutual adaptation
# ---------------------------------------------------------------------------

def signature7_shared_intentionality():
    """
    Two SMN agents, each with a single transducer that reads the other
    agent's joint angle as the stimulus position. Each agent has a
    reafference predictor with track_world_rate > 0, so both agents
    are continuously updating their estimate of the partner.

    Compare three conditions:
      A. Both adapt (mutual shared intentionality).
         Both predictors update their phi_hat from residual.
      B. Only agent 1 adapts (asymmetric).
         Agent 1 tracks agent 2's behaviour; agent 2 does not track.
         No mutual coordination -- agent 2 just acts.
      C. Neither adapts (no shared intentionality).
         Both predictors have track_world_rate = 0.

    Predicted: in A, the mutual residual (||r1|| + ||r2||) decays
    over time as both world-models converge. In B and C, residual
    does not decay -- the system stays surprised.

    The decay rate of the mutual residual is the empirical signature
    of shared intentionality: two agents converging on a coordinated
    representation.
    """
    dt = 5e-3
    T = 30.0
    n = int(T/dt)
    rng = np.random.default_rng(11)

    def make_agent():
        rcaz = ReafferenceCAZ()
        rcaz.auto_halt_threshold = 1e9
        rcaz.stim.phi = 0.0
        rcaz.stim_estimate.phi = 0.0
        return rcaz

    def driving_targets(seed):
        return np.random.default_rng(seed).uniform(-0.10, 0.10, size=20)

    target_dur = T / 20

    def run(condition: str):
        a1 = make_agent(); a2 = make_agent()
        if condition == 'mutual':
            a1.predictor.track_world_rate = 30.0
            a2.predictor.track_world_rate = 30.0
        elif condition == 'asymmetric':
            a1.predictor.track_world_rate = 30.0
            a2.predictor.track_world_rate = 0.0
        elif condition == 'neither':
            a1.predictor.track_world_rate = 0.0
            a2.predictor.track_world_rate = 0.0
        t1 = driving_targets(2)
        t2 = driving_targets(3)
        for i in range(n):
            t = i*dt
            ti = min(int(t/target_dur), len(t1)-1)
            a1.caz.board.lam = float(t1[ti])
            a2.caz.board.lam = float(t2[ti])
            a1.stim.phi = a2.caz.theta
            a2.stim.phi = a1.caz.theta
            a1.step(dt, t)
            a2.step(dt, t)
        return (np.array(a1.log_r), np.array(a2.log_r),
                a1.predictor, a2.predictor)

    r1_M, r2_M, _, _ = run('mutual')
    r1_A, r2_A, _, _ = run('asymmetric')
    r1_N, r2_N, _, _ = run('neither')

    # Rolling RMS of the joint residual (r1 + r2) over a 1-second window.
    win = int(1.0/dt)
    def rolling_joint_rms(r1, r2):
        joint = np.sqrt(r1**2 + r2**2)
        out = np.zeros_like(joint)
        for i in range(len(joint)):
            j0 = max(0, i-win)
            out[i] = np.mean(joint[j0:i+1])
        return out

    joint_M = rolling_joint_rms(r1_M, r2_M)
    joint_A = rolling_joint_rms(r1_A, r2_A)
    joint_N = rolling_joint_rms(r1_N, r2_N)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6))

    t_arr = np.arange(n)*dt
    ax = axes[0, 0]
    show = slice(0, n)
    ax.plot(t_arr[show], joint_N[show], color=COLOR_GROUND, lw=1.3,
            label='neither adapts')
    ax.plot(t_arr[show], joint_A[show], color=COLOR_B, lw=1.3,
            label='asymmetric (only A1)')
    ax.plot(t_arr[show], joint_M[show], color=COLOR_BOTH, lw=1.6,
            label='mutual adaptation')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Joint mutual residual $|r_1| \\oplus |r_2|$')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title('A. Mutual residual over time', fontsize=9.5)

    # B: comparison of late-time mutual residual
    ax = axes[0, 1]
    late = slice(int(20/dt), n)
    rms_M = float(np.mean(joint_M[late]))
    rms_A = float(np.mean(joint_A[late]))
    rms_N = float(np.mean(joint_N[late]))
    ax.bar(['neither', 'asymm.', 'mutual'],
           [rms_N, rms_A, rms_M],
           color=[COLOR_GROUND, COLOR_B, COLOR_BOTH])
    ax.set_ylabel('Late mutual residual')
    ax.set_title('B. Late-phase coordination', fontsize=9.5)

    # C: trajectories under mutual condition
    ax = axes[1, 0]
    a1_traj = np.zeros(n); a2_traj = np.zeros(n)
    a1 = ReafferenceCAZ(); a2 = ReafferenceCAZ()
    a1.auto_halt_threshold = 1e9; a2.auto_halt_threshold = 1e9
    a1.predictor.track_world_rate = 30.0; a2.predictor.track_world_rate = 30.0
    t1 = driving_targets(2); t2 = driving_targets(3)
    for i in range(n):
        t = i*dt
        ti = min(int(t/target_dur), len(t1)-1)
        a1.caz.board.lam = float(t1[ti])
        a2.caz.board.lam = float(t2[ti])
        a1.stim.phi = a2.caz.theta
        a2.stim.phi = a1.caz.theta
        a1.step(dt, t); a2.step(dt, t)
        a1_traj[i] = a1.caz.theta; a2_traj[i] = a2.caz.theta
    ax.plot(t_arr, a1_traj, color=COLOR_A, lw=1.0, label=r'$\theta_1$')
    ax.plot(t_arr, a2_traj, color=COLOR_B, lw=1.0, label=r'$\theta_2$')
    ax.set_xlabel('Time (s)'); ax.set_ylabel(r'Joint angle $\theta$')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title('C. Both agents continue to act independently', fontsize=9.5)

    # D: schematic
    ax = axes[1, 1]
    ax.axis('off')
    ax.text(0.5, 0.95, "D. Architectural reading", transform=ax.transAxes,
            ha='center', fontweight='bold', fontsize=10)
    ax.text(0.0, 0.78, "shared intentionality is",
            transform=ax.transAxes, fontsize=9)
    ax.text(0.0, 0.66, "a STABLE CROSSING EQUILIBRIUM",
            transform=ax.transAxes, fontsize=9, color=COLOR_BOTH,
            fontweight='bold')
    ax.text(0.0, 0.52, "between two adapting SMN agents:",
            transform=ax.transAxes, fontsize=9)
    ax.text(0.0, 0.40, " each predicts the other accurately",
            transform=ax.transAxes, fontsize=8.5)
    ax.text(0.0, 0.30, " each adapts to the other's actions",
            transform=ax.transAxes, fontsize=8.5)
    ax.text(0.0, 0.18, " mutual residual decays toward noise floor",
            transform=ax.transAxes, fontsize=8.5)
    ax.text(0.0, 0.05, "This is the inter-body limit of intra-body",
            transform=ax.transAxes, fontsize=8.5, style='italic',
            color='#444')
    ax.text(0.0, -0.04, "multisensory binding (§3.6).",
            transform=ax.transAxes, fontsize=8.5, style='italic',
            color='#444')

    plt.suptitle(
        'Signature 7: shared intentionality through mutual adaptation',
        fontsize=10.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUT, 'fig10_signature7_shared_intentionality.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig10_signature7_shared_intentionality.pdf'),
                bbox_inches='tight')
    plt.close(fig)

    print('Fig 10 saved (Signature 7: shared intentionality).')
    print(f'  Late mutual residual (mutual adapt):   {rms_M:.4f}')
    print(f'  Late mutual residual (asymmetric):     {rms_A:.4f}')
    print(f'  Late mutual residual (neither adapts): {rms_N:.4f}')
    print(f'  Reduction (mutual vs neither): {(1-rms_M/rms_N)*100:.0f}%')


# ---------------------------------------------------------------------------
# Signature 8: hallucination as crossing equilibrium without external referent
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print('=' * 60)
    print('Signature 7: shared intentionality')
    print('=' * 60)
    signature7_shared_intentionality()
