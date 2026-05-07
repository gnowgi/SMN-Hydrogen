# ============================================================================
# Registers 3, 4, 5 (reafference, contingency mastery, intra-body crossing).
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Three reafference-based registers: self-vs-world distinction (R3),
#       sensorimotor contingency mastery (R4), and the intra-body version of
#       perceptual crossing (R5).
#
# Produces:
#   figures/fig5_signature3_reafference.{pdf,png}
#   figures/fig6_signature4_contingency.{pdf,png}
#   figures/fig7_signature5_crossing.{pdf,png}
#
# How to run:
#   python reafference_experiment.py  →  writes 3 figures to figures/.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Reafference experiments for Preprint 1.

Three signatures, each addressing a distinct claim of the SMN architecture:

  Signature 3 (reafference / self vs. world):
      When the agent moves through a static world, the transducer
      reading changes but the prediction tracks it -- residual stays
      low, alert energy stays at the load-driven baseline. When the
      world moves while the agent holds still, the same change in
      transducer reading produces a large residual -- alert energy
      spikes, surprise is registered, and (if surprise is large
      enough) the action is halted.
      This is the von Holst principle realised in the architecture.

  Signature 4 (sensorimotor contingency / mastery):
      As the agent acts in a stable world, the prediction error
      systematically falls. The agent has 'mastered the contingency'
      (O'Regan & Noe 2001): it knows what its own actions do to the
      sensory field. Mastery is measurable as the autocorrelation
      of the residual approaching zero.

  Signature 5 (perceptual crossing):
      Two SMN agents in a shared sensory field: each agent's transducer
      reads a stimulus whose position is the OTHER agent's joint angle.
      Each agent has a model of its own action -> sensory consequence
      but no model of the other agent. The cross-modulation
      structure (each agent's movements cause the other's sensory
      surprise) creates a signature that emerges only when both agents
      are mobile and moving on the same time scale.

Saves figure outputs to ../figures/ (relative to this script), or to
the directory named by the SMN_FIGURES_DIR environment variable if set.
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
from caz_model import CAZ, CommunicationBoard, Haltability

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

COLOR_SELF = '#1f4e79'
COLOR_WORLD = '#a04000'
COLOR_RES = '#5d3a9b'
COLOR_E_R = '#2c6e49'


# ---------------------------------------------------------------------------
# Signature 3: self-generated vs. world-generated change
# ---------------------------------------------------------------------------

def signature3_self_vs_world():
    """
    Two epochs of identical sensor change, one self-generated, one
    world-generated. The architecture should distinguish them via the
    reafference residual.
    """
    dt = 1e-3
    T = 4.0
    n = int(T/dt)

    rcaz = ReafferenceCAZ()
    rcaz.stim.phi = 0.0
    rcaz.stim_estimate.phi = 0.0
    # Disable auto-halt for this signature so we can see the residual
    # without it triggering a halt cascade.
    rcaz.auto_halt_threshold = 1e9

    # Epoch 1 (0 - 2 s): agent moves to lambda = 0.15. World static.
    # The transducer reading rises and falls as theta sweeps through phi.
    # Residual should remain small -- prediction tracks.
    # Epoch 2 (2 - 4 s): agent holds at lambda = 0.15. World moves the
    # stimulus from phi=0 to phi=0.15. Same trajectory of sensor reading
    # in agent's frame, but residual is large because predictor's
    # stim_estimate is wrong.

    for i in range(n):
        t = i*dt
        if t < 2.0:
            rcaz.caz.board.lam = 0.15
            # No world motion in epoch 1.
            rcaz.stim.phi = 0.0
        else:
            # Hold position.
            rcaz.caz.board.lam = 0.15
            # World pushes stimulus.
            # We move it on a sine to get a comparable sensor profile.
            rcaz.stim.phi = 0.15 * (1 - np.cos(np.pi*(t-2.0)/2.0)) / 2
            # Agent's model of the world is OUTDATED -- it still thinks
            # the stim is at 0. This is what creates the residual.
            rcaz.stim_estimate.phi = 0.0

        rcaz.step(dt, t)

    t_arr = np.array(rcaz.log_t)
    s = np.array(rcaz.log_s)
    s_hat = np.array(rcaz.log_s_hat)
    r = np.array(rcaz.log_r)
    theta = np.array(rcaz.log_theta)
    E_R = np.array(rcaz.log_E_R)

    fig, axes = plt.subplots(4, 1, figsize=(7.0, 6.4), sharex=True)

    ax = axes[0]
    ax.plot(t_arr, theta, color=COLOR_SELF, lw=1.4, label='joint angle θ')
    ax.plot(t_arr, [rcaz.stim.position(tt) for tt in t_arr],
            color=COLOR_WORLD, lw=1.4, ls='--', label='stimulus φ(t)')
    ax.axvspan(0, 2.0, color='#e8f0e8', alpha=0.6)
    ax.axvspan(2.0, 4.0, color='#fff0e8', alpha=0.6)
    ax.text(1.0, 0.18, 'AGENT MOVES\n(self-generated)',
            ha='center', fontsize=9, color='dimgray', fontweight='bold')
    ax.text(3.0, 0.18, 'WORLD MOVES\n(other-generated)',
            ha='center', fontsize=9, color='dimgray', fontweight='bold')
    ax.set_ylabel('Configuration (rad)')
    ax.legend(loc='center right', fontsize=8)
    ax.set_ylim(-0.05, 0.25)

    ax = axes[1]
    ax.plot(t_arr, s, color='black', lw=1.0, label='actual s(t)')
    ax.plot(t_arr, s_hat, color=COLOR_SELF, lw=1.0, ls='--',
            label=r'predicted $\hat s(t)$')
    ax.axvspan(0, 2.0, color='#e8f0e8', alpha=0.6)
    ax.axvspan(2.0, 4.0, color='#fff0e8', alpha=0.6)
    ax.set_ylabel('Sensor reading')
    ax.legend(loc='upper right', fontsize=8)

    ax = axes[2]
    ax.plot(t_arr, r, color=COLOR_RES, lw=1.2)
    ax.axhline(0, color='k', lw=0.4)
    ax.axvspan(0, 2.0, color='#e8f0e8', alpha=0.6)
    ax.axvspan(2.0, 4.0, color='#fff0e8', alpha=0.6)
    ax.set_ylabel(r'Residual $s - \hat s$')

    ax = axes[3]
    ax.plot(t_arr, E_R, color=COLOR_E_R, lw=1.4)
    ax.axvspan(0, 2.0, color='#e8f0e8', alpha=0.6)
    ax.axvspan(2.0, 4.0, color='#fff0e8', alpha=0.6)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Alert energy $E_R$')

    plt.suptitle(
        'Signature 3: self-generated vs. world-generated sensory change',
        fontsize=10.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, 'fig5_signature3_reafference.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig5_signature3_reafference.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    print('Fig 5 saved (Signature 3: reafference).')

    # Quantify the difference.
    epoch1_mask = (t_arr < 2.0) & (t_arr > 0.5)  # skip transient
    epoch2_mask = (t_arr >= 2.0) & (t_arr < 4.0)
    rms1 = float(np.sqrt(np.mean(r[epoch1_mask]**2)))
    rms2 = float(np.sqrt(np.mean(r[epoch2_mask]**2)))
    print(f'  RMS residual epoch 1 (self):  {rms1:.4f}')
    print(f'  RMS residual epoch 2 (world): {rms2:.4f}')
    print(f'  Ratio (world/self): {rms2/rms1:.1f}x')


# ---------------------------------------------------------------------------
# Signature 4: sensorimotor contingency mastery
# ---------------------------------------------------------------------------

def signature4_contingency_mastery():
    """
    The agent learns the contingency between its action and the sensor
    by adapting its internal world model. We compare two predictors:
    one with track_world_rate = 0 (no learning), one with > 0 (learns
    a moving stimulus).

    The world periodically jumps the stimulus. A learning predictor
    will gradually adapt phi_hat and reduce residual; a non-learning
    one stays surprised forever.
    """
    dt = 5e-3
    T = 30.0
    n = int(T/dt)

    def run_with_learning_rate(rate):
        rcaz = ReafferenceCAZ()
        rcaz.predictor.track_world_rate = rate
        rcaz.stim.phi = 0.0
        rcaz.stim_estimate.phi = 0.0
        rcaz.auto_halt_threshold = 1e9
        rng = np.random.default_rng(7)

        # Drive the agent through small reaches that bring theta near
        # the stimulus position (so the residual is informative).
        targets = rng.uniform(-0.05, 0.20, size=15)
        target_dur = T / len(targets)

        # Move the world to a new position every 6 s.
        world_schedule = [(0.0, 0.10), (6.0, 0.20), (12.0, 0.05),
                          (18.0, 0.15), (24.0, 0.0)]

        for i in range(n):
            t = i*dt
            ti = min(int(t/target_dur), len(targets)-1)
            rcaz.caz.board.lam = float(targets[ti])
            for (t_event, phi_new) in reversed(world_schedule):
                if t >= t_event:
                    rcaz.stim.phi = phi_new
                    break
            rcaz.step(dt, t)
        return rcaz

    no_learn = run_with_learning_rate(0.0)
    with_learn = run_with_learning_rate(50.0)

    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.6), sharex=True)

    t_arr = np.array(no_learn.log_t)
    # Mark world-jump events.
    world_events = [6.0, 12.0, 18.0, 24.0]

    ax = axes[0]
    ax.plot(t_arr, no_learn.log_r, color=COLOR_WORLD, lw=0.7,
            label='no learning')
    ax.plot(t_arr, with_learn.log_r, color=COLOR_SELF, lw=0.7,
            label='with learning')
    for tev in world_events:
        ax.axvline(tev, color='gray', ls=':', lw=0.5)
    ax.axhline(0, color='k', lw=0.4)
    ax.set_ylabel(r'Residual $r(t)$')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('A. Reafference residual (world jumps marked)',
                 fontsize=9.5)

    ax = axes[1]
    # Rolling RMS over 1 s windows.
    win = int(1.0/dt)
    def rolling_rms(x):
        x = np.array(x)
        out = np.zeros_like(x)
        for i in range(len(x)):
            j0 = max(0, i-win)
            out[i] = np.sqrt(np.mean(x[j0:i+1]**2))
        return out
    ax.plot(t_arr, rolling_rms(no_learn.log_r), color=COLOR_WORLD, lw=1.4,
            label='no learning')
    ax.plot(t_arr, rolling_rms(with_learn.log_r), color=COLOR_SELF, lw=1.4,
            label='with learning')
    for tev in world_events:
        ax.axvline(tev, color='gray', ls=':', lw=0.5)
    ax.set_ylabel('Rolling RMS residual')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('B. Mastery: residual decays after each world jump (with learning)',
                 fontsize=9.5)

    ax = axes[2]
    ax.plot(t_arr, no_learn.log_phi, color='black', lw=1.4,
            label=r'true $\varphi(t)$')
    ax.plot(t_arr, with_learn.log_phi_hat, color=COLOR_SELF, lw=1.2,
            label=r'$\hat\varphi(t)$ (with learning)')
    ax.plot(t_arr, no_learn.log_phi_hat, color=COLOR_WORLD, lw=1.0,
            ls='--', label=r'$\hat\varphi(t)$ (no learning)')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel(r'Stimulus position $\varphi$')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title(r'C. World schedule and predictor estimates $\hat\varphi$',
                 fontsize=9.5)
    for tev in world_events:
        ax.axvline(tev, color='gray', ls=':', lw=0.5)

    plt.suptitle(
        'Signature 4: sensorimotor contingency mastery via world-model adaptation',
        fontsize=10.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, 'fig6_signature4_contingency.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig6_signature4_contingency.pdf'),
                bbox_inches='tight')
    plt.close(fig)

    # Quantify: compare RMS in the second half.
    second_half = slice(int(15.0/dt), n)
    rms_no = float(np.sqrt(np.mean(np.array(no_learn.log_r)[second_half]**2)))
    rms_yes = float(np.sqrt(np.mean(np.array(with_learn.log_r)[second_half]**2)))
    print(f'Fig 6 saved (Signature 4: contingency mastery).')
    print(f'  RMS residual no-learning  (last 15s): {rms_no:.4f}')
    print(f'  RMS residual with-learning(last 15s): {rms_yes:.4f}')
    print(f'  Reduction with learning: {(1-rms_yes/rms_no)*100:.0f}%')


# ---------------------------------------------------------------------------
# Signature 5: perceptual crossing between two SMN agents
# ---------------------------------------------------------------------------

def signature5_perceptual_crossing():
    """
    Two SMN agents in a shared sensory field. Each agent's transducer
    reads a stimulus whose position is the OTHER agent's theta. Each
    agent has a forward model of its own action -> sensory effect, but
    not of the other agent's action.

    Compare three conditions:
      A. Solitary. Agent 1 acts in a static world. Residual ~ 0.
      B. Crossing. Two agents both moving and reading each other.
         Cross-modulation produces sustained residual whose structure
         reflects the OTHER agent's movements.
      C. Decoupled. Two agents moving but reading INDEPENDENT external
         stimuli. Residual is also large but uncorrelated with the
         partner's actions.

    The 'perceptual crossing' signature: in B, the residual carries
    information about the partner's behaviour; in C, it does not.
    We measure this in two ways:

      (i) Cross-correlation between agent's |residual| and partner's
          |velocity|. In B, the agent's surprise should peak when the
          partner moves; in C, no temporal coupling.

      (ii) Predictability: how well a simple linear regression on the
           partner's theta predicts the agent's residual. R^2 should
           be high in B, low in C.
    """
    dt = 5e-3
    T = 30.0
    n = int(T/dt)

    def make_agent():
        rcaz = ReafferenceCAZ()
        rcaz.auto_halt_threshold = 1e9
        rcaz.stim.phi = 0.0
        rcaz.stim_estimate.phi = 0.0
        return rcaz

    def driving_targets(seed):
        rng = np.random.default_rng(seed)
        return rng.uniform(-0.12, 0.12, size=20)

    target_dur = T / 20

    sigma = ReafferenceCAZ().transducer.sigma  # default

    def run_condition(setup):
        a1 = make_agent(); a2 = make_agent()
        t1 = driving_targets(setup['s1']); t2 = driving_targets(setup['s2'])
        a1_th, a2_th = [], []
        rng_stim = np.random.default_rng(setup.get('seed_stim', 0))
        stim_targets = rng_stim.uniform(-0.12, 0.12, size=20)
        for i in range(n):
            t = i*dt
            ti = min(int(t/target_dur), len(t1)-1)
            si = min(int(t/target_dur), len(stim_targets)-1)
            a1.caz.board.lam = float(t1[ti])
            a2.caz.board.lam = float(t2[ti])
            if setup['mode'] == 'crossing':
                a1.stim.phi = a2.caz.theta
                a2.stim.phi = a1.caz.theta
            elif setup['mode'] == 'decoupled':
                a1.stim.phi = float(stim_targets[si])
                a2.stim.phi = float(stim_targets[(si+7) % len(stim_targets)])
            else:  # 'solitary'
                a1.stim.phi = 0.0; a2.stim.phi = 0.0
            a1.stim_estimate.phi = 0.0
            a2.stim_estimate.phi = 0.0
            a1.step(dt, t); a2.step(dt, t)
            a1_th.append(a1.caz.theta); a2_th.append(a2.caz.theta)
        return (np.array(a1.log_r), np.array(a1_th), np.array(a2_th))

    # Three conditions with independent driving-target seeds.
    r_A, th1_A, th2_A = run_condition({'mode':'solitary', 's1':1,'s2':1})
    r_B, th1_B, th2_B = run_condition({'mode':'crossing', 's1':2,'s2':3})
    r_C, th1_C, th2_C = run_condition({'mode':'decoupled','s1':4,'s2':5,
                                       'seed_stim': 99})

    # Statistic: how much does theta_PARTNER explain the residual,
    # given theta_SELF?
    # Compute predicted s assuming stim_estimate at 0:
    s_hat_zero_B = np.exp(-(th1_B**2)/(sigma**2))
    s_hat_zero_C = np.exp(-(th1_C**2)/(sigma**2))
    # Residual = actual_s - s_hat_zero. Where actual_s in B is the
    # crossing reading (f(th1, th2)), in C is the exogenous reading.
    # If we can predict r from th2 (controlling for th1), that means
    # the residual carries information about the partner.

    # Simple test: correlation between r and (predicted reading from
    # partner-as-stim) - (predicted reading from zero).
    pred_signal_B = (np.exp(-((th1_B - th2_B)**2)/(sigma**2))
                      - np.exp(-(th1_B**2)/(sigma**2)))
    pred_signal_C = (np.exp(-((th1_C - th2_C)**2)/(sigma**2))
                      - np.exp(-(th1_C**2)/(sigma**2)))

    def r2_(x, y):
        x = x - np.mean(x); y = y - np.mean(y)
        c = np.mean(x*y) / (np.std(x)*np.std(y) + 1e-12)
        return float(c**2)
    r2_B_partner = r2_(r_B, pred_signal_B)
    r2_C_partner = r2_(r_C, pred_signal_C)

    # (i) Cross-correlation of |r| and |partner velocity|.
    a2_v_B = np.gradient(th2_B, dt)
    a2_v_C = np.gradient(th2_C, dt)

    def cc_signed(x, y, dt, lag_max=0.5):
        x = (x - np.mean(x)) / (np.std(x) + 1e-12)
        y = (y - np.mean(y)) / (np.std(y) + 1e-12)
        L = int(lag_max/dt)
        cc = []
        for lag in range(-L, L+1):
            if lag < 0:
                cc.append(np.mean(x[:lag] * y[-lag:]))
            elif lag > 0:
                cc.append(np.mean(x[lag:] * y[:-lag]))
            else:
                cc.append(np.mean(x*y))
        return np.array(cc), np.arange(-L, L+1)*dt

    cc_B, lags_B = cc_signed(np.abs(r_B), np.abs(a2_v_B), dt)
    cc_C, lags_C = cc_signed(np.abs(r_C), np.abs(a2_v_C), dt)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6))

    ax = axes[0, 0]
    t_arr = np.arange(n)*dt
    show = slice(0, int(10/dt))
    ax.plot(t_arr[show], r_A[show], color=COLOR_SELF, lw=0.7,
            label='solitary')
    ax.plot(t_arr[show], r_B[show], color=COLOR_WORLD, lw=0.9,
            label='crossing')
    ax.plot(t_arr[show], r_C[show], color='#888', lw=0.7,
            label='decoupled')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Residual $r(t)$')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title('A. Residual time-series (first 10 s)', fontsize=9.5)

    ax = axes[0, 1]
    rms_A = float(np.sqrt(np.mean(r_A**2)))
    rms_B = float(np.sqrt(np.mean(r_B**2)))
    rms_C = float(np.sqrt(np.mean(r_C**2)))
    bars = ax.bar(['Solitary', 'Crossing', 'Decoupled'],
                  [rms_A, rms_B, rms_C],
                  color=[COLOR_SELF, COLOR_WORLD, '#888'])
    ax.set_ylabel('RMS residual')
    ax.set_title('B. RMS residual by condition', fontsize=9.5)

    ax = axes[1, 0]
    ax.plot(lags_B, cc_B, color=COLOR_WORLD, lw=1.4, label='crossing')
    ax.plot(lags_C, cc_C, color='#888', lw=1.4, label='decoupled')
    ax.axvline(0, color='k', lw=0.4)
    ax.axhline(0, color='k', lw=0.4)
    ax.set_xlabel('Lag (s)')
    ax.set_ylabel('|r| × |partner v| corr.')
    ax.set_title('C. Temporal coupling of residual to partner motion',
                 fontsize=9.5)
    ax.legend(fontsize=8, loc='upper right')

    ax = axes[1, 1]
    ax.bar(['Crossing', 'Decoupled'],
           [r2_B_partner, r2_C_partner],
           color=[COLOR_WORLD, '#888'])
    ax.set_ylabel(r'$R^2$ : residual ~ partner-as-stimulus')
    ax.set_title('D. Crossing signature: residual carries\n'
                 "partner-specific information",
                 fontsize=9.5)
    ax.set_ylim(0, max(r2_B_partner, r2_C_partner)*1.3 + 0.05)

    plt.suptitle(
        'Signature 5: perceptual crossing between two SMN agents',
        fontsize=10.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, 'fig7_signature5_crossing.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig7_signature5_crossing.pdf'),
                bbox_inches='tight')
    plt.close(fig)

    print('Fig 7 saved (Signature 5: perceptual crossing).')
    print(f'  RMS residual solitary:  {rms_A:.4f}')
    print(f'  RMS residual crossing:  {rms_B:.4f}')
    print(f'  RMS residual decoupled: {rms_C:.4f}')
    print(f'  R^2 crossing  (partner-specific signal explains residual): {r2_B_partner:.3f}')
    print(f'  R^2 decoupled (partner-specific signal explains residual): {r2_C_partner:.3f}')


if __name__ == '__main__':
    print('=' * 60)
    print('Signature 3: reafference (self vs. world)')
    print('=' * 60)
    signature3_self_vs_world()
    print()
    print('=' * 60)
    print('Signature 4: contingency mastery')
    print('=' * 60)
    signature4_contingency_mastery()
    print()
    print('=' * 60)
    print('Signature 5: perceptual crossing')
    print('=' * 60)
    signature5_perceptual_crossing()
