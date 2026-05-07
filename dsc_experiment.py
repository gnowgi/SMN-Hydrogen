# ============================================================================
# Register 8 — the dual-signal contrast across three configurations.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: The architectural fact behind the SMAP/world distinction. Three
#       configurations: (a) self-contact with both efferent partners in the SMN;
#       (b) world-contact with no SMN-internal partner; (c) inter-subjective
#       contact with the partner in another SMN. DSI-internal saturates at 1 in
#       (a), goes to 0 in (b), is intermediate in (c). The contrast is
#       structural, not learnable.
#
# Produces:
#   figures/fig12_signature9_dsc.{pdf,png}
#
# How to run:
#   python dsc_experiment.py  →  writes fig12_signature9_dsc.{pdf,png}.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Signature 9: the dual-signal structure of SMAPs and the three
contrast cases.

This simulation demonstrates the architectural fact that the SMN
admits a structural distinction between sensory streams that have a
counterpart efferent signal within the SMN (dual-signal SMAPs) and
those that do not (single-signal world-contact). It also shows the
intermediate case of inter-subjective contact, where the second
efferent stream lives in another SMN.

We use the existing CAZ + transducer machinery and add only one
piece: the predictor's access regime. In a SMAP the predictor has
BROADCAST access to the partner CAZ's veridical theta, modelled here
as a fast first-order filter (the broadcast operator Pi of section
5.2). In world-contact no such partner exists. In inter-subjective
contact the partner exists but is in a different SMN, so no
broadcast access; the predictor must adapt from residuals alone.

In all three cases the predictor starts from a cold-start estimate
phi_estimate = 0; the architectural distinction is in HOW that
estimate gets updated.

The Dual-Signal Index (DSI) we compute is:

    DSI = corr( s_predicted_from_veridical, predictor_output_s_hat )

over the late phase of the run, after transients have settled.
'predicted_from_veridical' is the prediction the architecture would
make if it had veridical access to both ends of the contact.
DSI = 1 means the predictor matches the veridical baseline; DSI = 0
means it is uncorrelated with it.

Three runs:
  Case A (self-contact / SMAP):
      Two CAZs in one SMN. CAZ_2's transducer reads CAZ_1's theta.
      The broadcast operator routes CAZ_1's veridical theta into
      CAZ_2's predictor through a fast first-order filter
      (tau_broadcast << target-update period). After the broadcast
      settles, the predictor tracks the actual sensor; DSI -> ~1.
      The saturation is EMERGENT from the broadcast dynamics, not
      structural identity: it depends on tau_broadcast being short
      relative to target bandwidth.

  Case B (world-contact):
      CAZ_1 acts; the touched object has no efferent stream the
      SMN can access. The predictor must adapt from residuals
      alone (track_world_rate > 0). The object schedule is faster
      than the predictor can adapt, so DSI -> low.

  Case C (inter-subjective contact):
      Two SMNs (two separate bodies). Body_A's CAZ reads Body_B's
      CAZ as the stimulus. Body_A has no broadcast access to
      Body_B's theta -- the contact's second stream is in a
      different SMN. Body_A adapts via residuals only. DSI is
      intermediate: there is structure to be inferred from the
      residual but no direct broadcast.

The simulation grounds the architectural claim of §3.6: the dual-
signal property is a fact about the wiring of the SMN, and its
presence or absence is structurally observable.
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

COLOR_SELF = '#1f4e79'
COLOR_WORLD = '#a04000'
COLOR_OTHER = '#2c6e49'


def _make_caz():
    rcaz = ReafferenceCAZ()
    rcaz.auto_halt_threshold = 1e9
    rcaz.stim.phi = 0.0
    rcaz.stim_estimate.phi = 0.0
    return rcaz


def _driving_targets(seed):
    return np.random.default_rng(seed).uniform(-0.10, 0.10, size=20)


def signature9_dsc():
    dt = 5e-3
    T = 30.0
    n = int(T/dt)

    # All cases share the same target schedule for fairness.
    target_dur = T / 20

    sigma = ReafferenceCAZ().transducer.sigma

    def predict_from_veridical(theta_self, theta_partner_or_phi):
        """The prediction the architecture would make if it had
        veridical access to both ends of the contact."""
        return np.exp(-((theta_self - theta_partner_or_phi)**2)/(sigma**2))

    # ============ Case A: self-contact / SMAP ============
    # Two CAZs in one SMN. CAZ_2 reads CAZ_1's theta as stimulus.
    # The predictor's stim_estimate is updated through a BROADCAST
    # OPERATOR (Pi in the paper) that delivers CAZ_1's veridical
    # theta to CAZ_2's board.
    #
    # We model the broadcast as a first-order filter with a short
    # time constant tau_broadcast (the broadcast is fast but not
    # instantaneous): the predictor's estimate evolves toward the
    # partner's true theta. Starting from a cold-start phi_estimate=0,
    # after roughly 5*tau_broadcast the estimate has settled and the
    # predictor's output tracks the actual sensor reading.
    #
    # The DSI saturating near 1 is therefore EMERGENT from the
    # broadcast dynamics, not a tautology of the wiring: it depends
    # on the broadcast time constant being short relative to the
    # target-update bandwidth (here tau_broadcast=0.05 s and the
    # target updates every T/20 = 1.5 s).
    tau_broadcast = 0.05  # 50 ms broadcast time constant
    a1 = _make_caz(); a2 = _make_caz()
    # Cold start: predictor has no information about the partner yet.
    a2.stim_estimate.phi = 0.0
    t1 = _driving_targets(2); t2 = _driving_targets(3)
    th1_A, th2_A, s_A, sh_A, phi_hat_A = [], [], [], [], []
    for i in range(n):
        t = i*dt
        ti = min(int(t/target_dur), len(t1)-1)
        a1.caz.board.lam = float(t1[ti])
        a2.caz.board.lam = float(t2[ti])
        # CAZ_2's stimulus is CAZ_1's theta (self-contact).
        a2.stim.phi = a1.caz.theta
        # Broadcast operator: first-order filter from a1.theta to
        # a2.stim_estimate.phi. This is the predictor's only access
        # to the partner; it must process the broadcast, not magically
        # have it.
        a2.stim_estimate.phi += (dt/tau_broadcast) * (
            a1.caz.theta - a2.stim_estimate.phi)
        a1.step(dt, t)
        a2.step(dt, t)
        th1_A.append(a1.caz.theta); th2_A.append(a2.caz.theta)
        s_A.append(a2.log_s[-1])
        sh_A.append(a2.log_s_hat[-1])
        phi_hat_A.append(a2.stim_estimate.phi)
    th1_A = np.array(th1_A); th2_A = np.array(th2_A)
    s_A = np.array(s_A); sh_A = np.array(sh_A)
    phi_hat_A = np.array(phi_hat_A)

    # The "veridical-prediction" baseline: what the architecture would
    # predict if it had access to both ends. In case A this is exactly
    # what the predictor *did* produce.
    veridical_pred_A = predict_from_veridical(th2_A, th1_A)

    # ============ Case B: world-contact ============
    # CAZ_1 acts; an external object provides transducer-only feedback.
    # Crucially: the OBJECT has no efferent stream that the SMN can
    # access. The architecture has CAZ_1's veridical theta, but
    # there is no "partner theta" to read because there's no
    # partner CAZ. The predictor must estimate the object's
    # position from history alone.
    #
    # We deliberately make the object's position vary on a fast
    # schedule that is independent of the agent. This is what
    # any unpredictable external object looks like (a swaying crib,
    # a moving prey item, the wind on the leaves). The agent's
    # predictor, lacking broadcast access to the object's state,
    # cannot catch up via residual-driven adaptation alone.
    a1 = _make_caz()
    rng_obj = np.random.default_rng(33)
    # Faster object schedule: 60 segments instead of 20.
    obj_targets = rng_obj.uniform(-0.10, 0.10, size=60)
    t1 = _driving_targets(2)
    obj_dur = T / len(obj_targets)
    th1_B, phi_obj_B, s_B, sh_B, phi_hat_B = [], [], [], [], []
    for i in range(n):
        t = i*dt
        ti = min(int(t/target_dur), len(t1)-1)
        oi = min(int(t/obj_dur), len(obj_targets)-1)
        a1.caz.board.lam = float(t1[ti])
        a1.stim.phi = float(obj_targets[oi])
        # Modest adaptation rate: the predictor can refine its phi
        # estimate over time but cannot catch fast object motion.
        a1.predictor.track_world_rate = 1.0
        a1.step(dt, t)
        th1_B.append(a1.caz.theta)
        phi_obj_B.append(float(obj_targets[oi]))
        s_B.append(a1.log_s[-1])
        sh_B.append(a1.log_s_hat[-1])
        phi_hat_B.append(a1.stim_estimate.phi)
    th1_B = np.array(th1_B); phi_obj_B = np.array(phi_obj_B)
    s_B = np.array(s_B); sh_B = np.array(sh_B)
    phi_hat_B = np.array(phi_hat_B)

    # Veridical-prediction baseline for case B: the prediction the
    # agent would make IF its predictor had broadcast access to the
    # object's actual position. Architecturally it doesn't, so DSI
    # measures the gap between the agent's actual prediction and
    # this veridical baseline.
    veridical_pred_B = predict_from_veridical(th1_B, phi_obj_B)

    # ============ Case C: inter-subjective contact ============
    # Two SEPARATE bodies. Body_A and Body_B. Body_A's CAZ reads
    # Body_B's CAZ as stimulus -- but Body_A's SMN has no broadcast
    # access to Body_B's theta because they are not in the same SMN.
    # Body_A's predictor must infer phi from residuals over time.
    # Adaptation can extract structure but not match the broadcast
    # case.
    bA = _make_caz(); bB = _make_caz()
    bA.predictor.track_world_rate = 1.0  # modest adaptation
    t_a = _driving_targets(2); t_b = _driving_targets(3)
    th_A_C, th_B_C, s_C, sh_C, phi_hat_C = [], [], [], [], []
    for i in range(n):
        t = i*dt
        ti = min(int(t/target_dur), len(t_a)-1)
        bA.caz.board.lam = float(t_a[ti])
        bB.caz.board.lam = float(t_b[ti])
        bA.stim.phi = bB.caz.theta  # B's body produces the stimulus.
        # Body_A has NO broadcast access to body_B's theta. Predictor
        # uses its own estimate, which it must update from residuals.
        # (We do NOT set bA.stim_estimate.phi = bB.caz.theta.)
        bA.step(dt, t)
        bB.step(dt, t)
        th_A_C.append(bA.caz.theta); th_B_C.append(bB.caz.theta)
        s_C.append(bA.log_s[-1])
        sh_C.append(bA.log_s_hat[-1])
        phi_hat_C.append(bA.stim_estimate.phi)
    th_A_C = np.array(th_A_C); th_B_C = np.array(th_B_C)
    s_C = np.array(s_C); sh_C = np.array(sh_C)
    phi_hat_C = np.array(phi_hat_C)

    veridical_pred_C = predict_from_veridical(th_A_C, th_B_C)

    # ----------------- DSI: how close is the predictor's output to
    # what it would be with veridical access to both ends? -----------
    # We compute this on the late phase (after any transient) so the
    # adaptation regimes have settled.
    def dsi(s_hat, veridical):
        """DSI = 1 if predictor matches veridical-prediction, 0 if not."""
        late = slice(int(15.0/5e-3), len(s_hat))
        x = s_hat[late]; y = veridical[late]
        x = x - np.mean(x); y = y - np.mean(y)
        if np.std(x) * np.std(y) < 1e-12:
            return 0.0
        return float(np.mean(x*y) / (np.std(x) * np.std(y)))

    DSI_A = dsi(sh_A, veridical_pred_A)
    DSI_B = dsi(sh_B, veridical_pred_B)
    DSI_C = dsi(sh_C, veridical_pred_C)

    # Also report the residual structure for context.
    r_A = s_A - sh_A
    r_B = s_B - sh_B
    r_C = s_C - sh_C
    rms_A = float(np.sqrt(np.mean(r_A**2)))
    rms_B = float(np.sqrt(np.mean(r_B**2)))
    rms_C = float(np.sqrt(np.mean(r_C**2)))

    # Plot.
    fig = plt.figure(figsize=(10.5, 6.5))
    gs = fig.add_gridspec(3, 3, hspace=0.7, wspace=0.4,
                          height_ratios=[1.0, 1.0, 1.0])

    t_arr = np.arange(n)*dt
    show = slice(0, int(10/dt))

    # Top row: time series of sensor and prediction in each case.
    for col, (label, color, s, sh) in enumerate([
        ('A. Self-contact (SMAP)', COLOR_SELF, s_A, sh_A),
        ('B. World-contact', COLOR_WORLD, s_B, sh_B),
        ('C. Inter-subjective contact', COLOR_OTHER, s_C, sh_C),
    ]):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(t_arr[show], s[show], color='black', lw=0.6, alpha=0.85,
                label='actual $s$')
        ax.plot(t_arr[show], sh[show], color=color, lw=1.1,
                label='predicted $\\hat s$')
        ax.set_xlabel('Time (s)'); ax.set_ylabel('Signal')
        ax.legend(fontsize=7.5, loc='lower right')
        ax.set_title(label, fontsize=9.5)
        ax.set_ylim(-0.05, 1.05)

    # Middle row: scatter of predicted vs veridical-baseline.
    for col, (label, color, sh, vp, dsival) in enumerate([
        ('A. self', COLOR_SELF, sh_A, veridical_pred_A, DSI_A),
        ('B. world', COLOR_WORLD, sh_B, veridical_pred_B, DSI_B),
        ('C. other', COLOR_OTHER, sh_C, veridical_pred_C, DSI_C),
    ]):
        ax = fig.add_subplot(gs[1, col])
        late = slice(int(15.0/dt), n)
        ax.scatter(vp[late][::20], sh[late][::20], s=4, alpha=0.5,
                    color=color)
        lims = [0, 1.05]
        ax.plot(lims, lims, color='gray', ls='--', lw=0.7)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel('veridical-baseline prediction')
        ax.set_ylabel(r'predictor output $\hat s$')
        ax.set_title(f'{label}: DSI = {dsival:.3f}', fontsize=9.5)

    # Bottom row: summary bars.
    ax = fig.add_subplot(gs[2, 0])
    ax.bar(['A self', 'B world', 'C other'],
           [DSI_A, DSI_B, DSI_C],
           color=[COLOR_SELF, COLOR_WORLD, COLOR_OTHER])
    ax.set_ylabel('Dual-Signal Index')
    ax.set_title('DSI across three cases', fontsize=9.5)
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0, color='k', lw=0.4)

    ax = fig.add_subplot(gs[2, 1])
    ax.bar(['A self', 'B world', 'C other'],
           [rms_A, rms_B, rms_C],
           color=[COLOR_SELF, COLOR_WORLD, COLOR_OTHER])
    ax.set_ylabel('RMS residual')
    ax.set_title('Residual magnitude', fontsize=9.5)

    # Schematic in last panel
    ax = fig.add_subplot(gs[2, 2])
    ax.axis('off')
    ax.text(0.0, 0.95, 'Architectural reading',
            transform=ax.transAxes, fontweight='bold', fontsize=9.5)
    ax.text(0.0, 0.80, 'A. dual efferent streams,',
            transform=ax.transAxes, fontsize=8.5, color=COLOR_SELF)
    ax.text(0.0, 0.71, '   broadcast-coupled. DSI~1.',
            transform=ax.transAxes, fontsize=8.5, color=COLOR_SELF)
    ax.text(0.0, 0.55, 'B. one efferent stream,',
            transform=ax.transAxes, fontsize=8.5, color=COLOR_WORLD)
    ax.text(0.0, 0.46, '   no SMN-internal partner.',
            transform=ax.transAxes, fontsize=8.5, color=COLOR_WORLD)
    ax.text(0.0, 0.37, '   DSI=0.',
            transform=ax.transAxes, fontsize=8.5, color=COLOR_WORLD)
    ax.text(0.0, 0.21, 'C. partner exists, but in',
            transform=ax.transAxes, fontsize=8.5, color=COLOR_OTHER)
    ax.text(0.0, 0.12, '   another SMN. DSI between.',
            transform=ax.transAxes, fontsize=8.5, color=COLOR_OTHER)

    plt.suptitle('Signature 9: dual-signal structure across three contrast cases',
                 fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, 'fig12_signature9_dsc.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig12_signature9_dsc.pdf'),
                bbox_inches='tight')
    plt.close(fig)

    print('Fig 12 saved (Signature 9: dual-signal structure).')
    print(f'  Case A (self-contact / SMAP):           DSI = {DSI_A:.3f}')
    print(f'  Case B (world-contact):                 DSI = {DSI_B:.3f}')
    print(f'  Case C (inter-subjective contact):      DSI = {DSI_C:.3f}')
    print(f'  RMS residual:  A = {rms_A:.4f}  B = {rms_B:.4f}  C = {rms_C:.4f}')


if __name__ == '__main__':
    signature9_dsc()
