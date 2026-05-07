# ============================================================================
# Register 6 — surprise-driven auto-halt.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: An unpredicted sensory event drives the reafference residual large; the
#       same alert-energy mechanism that distinguishes SMN haltability from
#       classical inhibition (R1, R2) gates the active drive and halts the
#       action. Surprise and haltability are unified by the same operator.
#
# Produces:
#   figures/fig8_signature6_attention.{pdf,png}
#
# How to run:
#   python attention_experiment.py  →  writes
#   fig8_signature6_attention.{pdf,png}.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Signature 6: surprise-driven auto-halt.

The architectural claim: the same alert-energy mechanism that
distinguishes SMN haltability from classical inhibition (Signatures 1-2)
is also the substrate of attention. Specifically: an unpredicted
sensory event (large reafference residual) builds alert energy
above threshold, which gates the active drive and HALTS the ongoing
action.

This is what the trilogy text claims when it says (M1 Ch. 2):
'Cognitive inertia is the tendency of action patterns to continue
unattended until disrupted by a mismatch, an affordance change, or
an antagonistic intervention.' The mismatch is the residual; the
disruption is the auto-halt; alert energy is the bridge.

We compare two agents:
  - SMN with reafference + auto-halt enabled
  - Same architecture but with auto-halt disabled (residual is
    computed but never gates the action)

Both perform the same reach in the same world. At t=1.0 s, an
unexpected world event (stimulus jump) occurs. The SMN agent should
interrupt the reach; the no-halt agent continues regardless.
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

COLOR_SMN = '#1f4e79'
COLOR_NOHALT = '#a04000'
COLOR_E_R = '#2c6e49'


def signature6_attention_grab():
    dt = 1e-3
    T = 4.0
    n = int(T/dt)

    # Both agents start at theta=0 and reach toward lambda=0.20 (large reach).
    # Stimulus at phi=0.10 (in their path). At t=1.0 s, mid-reach, the
    # world surprises by jumping the stim to phi=-0.20.
    # SMN agent should detect the surprise and halt; no-halt agent
    # continues to lambda regardless.
    def make_run(auto_halt: bool):
        rcaz = ReafferenceCAZ()
        rcaz.stim.phi = 0.10
        rcaz.stim_estimate.phi = 0.10
        rcaz.predictor.track_world_rate = 0.0
        rcaz.auto_halt_threshold = 0.30 if auto_halt else 1e9
        # Slow down the reach to ensure surprise happens mid-reach.
        rcaz.caz.board.gain_p = 4.0
        rcaz.caz.board.lam = 0.20
        for i in range(n):
            t = i*dt
            if t > 1.0:
                rcaz.stim.phi = -0.20  # surprise event
            rcaz.step(dt, t)
        return rcaz

    smn = make_run(auto_halt=True)
    nohalt = make_run(auto_halt=False)

    fig, axes = plt.subplots(4, 1, figsize=(7.0, 7.0), sharex=True)
    t_arr = np.array(smn.log_t)

    ax = axes[0]
    ax.plot(t_arr, smn.log_theta, color=COLOR_SMN, lw=1.4,
            label='SMN (auto-halt enabled)')
    ax.plot(t_arr, nohalt.log_theta, color=COLOR_NOHALT, lw=1.4, ls='--',
            label='no auto-halt')
    ax.axhline(0.20, color='gray', ls=':', lw=0.6, label=r'target $\lambda$=0.20')
    ax.axvline(1.0, color='#666', ls=':', lw=1.0)
    ax.text(1.02, 0.21, 'world surprise', fontsize=8, color='#666',
            va='top')
    ax.set_ylabel(r'Joint angle $\theta$')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title('A. Joint trajectory: agent reaching toward $\\lambda=0.20$',
                 fontsize=9.5)

    ax = axes[1]
    ax.plot(t_arr, smn.log_s, color='black', lw=0.8,
            label='actual $s(t)$')
    ax.plot(t_arr, smn.log_s_hat, color=COLOR_SMN, lw=0.8, ls='--',
            label='predicted $\\hat s(t)$')
    ax.axvline(1.0, color='#666', ls=':', lw=1.0)
    ax.set_ylabel('Sensor reading')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('B. Sensor and prediction (SMN agent)', fontsize=9.5)

    ax = axes[2]
    ax.plot(t_arr, smn.log_r, color='#5d3a9b', lw=1.0)
    ax.axhline(smn.auto_halt_threshold, color='red', ls=':', lw=0.8,
               label=f'halt threshold = $\\pm${smn.auto_halt_threshold:.2f}')
    ax.axhline(-smn.auto_halt_threshold, color='red', ls=':', lw=0.8)
    ax.axvline(1.0, color='#666', ls=':', lw=1.0)
    ax.set_ylabel('Residual $r(t)$')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('C. Reafference residual (surprise)', fontsize=9.5)

    ax = axes[3]
    ax_left = ax
    ax.plot(t_arr, smn.log_E_R, color=COLOR_E_R, lw=1.4, label='alert $E_R$')
    ax.set_ylabel('Alert energy $E_R$', color=COLOR_E_R)
    ax.tick_params(axis='y', labelcolor=COLOR_E_R)
    ax_right = ax.twinx()
    ax_right.spines.top.set_visible(False)
    ax_right.plot(t_arr, smn.log_halt, color='red', lw=1.0,
                  label='halt gate')
    ax_right.set_ylabel('Halt gate', color='red')
    ax_right.tick_params(axis='y', labelcolor='red')
    ax_right.set_ylim(-0.05, 1.1)
    ax_left.axvline(1.0, color='#666', ls=':', lw=1.0)
    ax_left.set_xlabel('Time (s)')
    ax_left.set_title('D. Alert energy spikes; halt gate engages',
                      fontsize=9.5)
    # Combined legend
    lines1, labels1 = ax_left.get_legend_handles_labels()
    lines2, labels2 = ax_right.get_legend_handles_labels()
    ax_left.legend(lines1 + lines2, labels1 + labels2,
                    loc='center right', fontsize=8)

    plt.suptitle(
        'Signature 6: surprise-driven attention and auto-halt',
        fontsize=10.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, 'fig8_signature6_attention.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig8_signature6_attention.pdf'),
                bbox_inches='tight')
    plt.close(fig)

    # Quantify
    after_event = slice(int(1.0/dt), n)
    halt_engaged = float(np.mean(np.array(smn.log_halt)[after_event] < 0.5))
    print(f'Fig 8 saved (Signature 6: attention).')
    print(f'  Time spent halted after surprise:  {halt_engaged*100:.0f}% '
          f'(SMN with auto-halt)')
    print(f'  Time spent halted after surprise:    0% (no-halt control)')
    final_theta_smn = float(smn.log_theta[-1])
    final_theta_no = float(nohalt.log_theta[-1])
    print(f'  Final theta SMN:     {final_theta_smn:.4f}  (halted mid-reach)')
    print(f'  Final theta no-halt: {final_theta_no:.4f}  (continued to target)')


if __name__ == '__main__':
    signature6_attention_grab()
