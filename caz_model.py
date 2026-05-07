# ============================================================================
# Coordinated Action Zone (CAZ) — single-CAZ dynamical model.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Library module imported by experiment scripts. Implements the
#       antagonistic Sensation Modulator pair, communication board, haltability
#       operator, and alert energy. This is the smallest formalism that exhibits
#       the architectural distinction between SMN haltability and classical
#       inhibition.
#
# Produces: nothing on its own — imported by other scripts.
#
# How to run:
#   Not run directly — imported by other scripts.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Coordinated Action Zone (CAZ): a minimum viable dynamical model.

This module implements a single CAZ as an antagonistic pair of
Sensation Modulators (SMs) coupled by a communication board, with a
haltability operator that distinguishes 'alert equilibrium' from
classical inhibition.

The model is intended to be the smallest formalism that:
  (i) instantiates the sense+act property of each SM through one substrate,
 (ii) implements antagonistic coupling without direct mechanical link,
(iii) gives a precise definition of the haltability operator H, including
      the 'alert energy' E_R that is left undefined in the trilogy text,
 (iv) produces measurable signatures distinguishing SMN haltability from
      classical inhibition.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ---------------------------------------------------------------------------
# Sensation Modulator
# ---------------------------------------------------------------------------

@dataclass
class SensationModulator:
    """A pull-only contractile element with embedded proprioception.

    The Sensation Modulator (SM) is the architecture's elementary
    unit: a tissue complex that both senses and acts through one
    substrate. It has two interfaces:
      - mechanical interface: state (ell, v, F)
      - messaging interface: receives activation a, emits afferent s

    State variables (mechanical interface):
        ell   : current length (rest = ell0)
        v     : length rate of change
        F     : tension (>= 0, pull-only)

    Control input (messaging interface, efferent):
        a in [0, 1] : activation level set by the communication board

    Sensory output (messaging interface, afferent):
        s = (ell, v, F) -- proprioceptive report

    The mechanics use a Hill-type contractile element in parallel with a
    series-elastic component. This is the simplest formalism that captures
    the two key properties: pull-only force generation, and force that
    depends on both activation AND current length/velocity.
    """
    ell0: float = 1.0          # rest length
    k_pe: float = 5.0          # parallel elastic stiffness
    F_max: float = 10.0        # maximum isometric force at full activation
    b: float = 0.5             # damping coefficient
    ell: float = 1.0
    v: float = 0.0

    def force(self, a: float) -> float:
        """Tension developed at the mechanical interface. Pull-only."""
        # Active force: simplest force-length curve, peaks at ell0.
        fl = max(0.0, 1.0 - 2.0 * (self.ell - self.ell0) ** 2)
        active = a * self.F_max * fl
        # Passive force: only resists stretch beyond rest length.
        passive = self.k_pe * max(0.0, self.ell - self.ell0)
        return max(0.0, active + passive)

    def afferent(self) -> np.ndarray:
        """Proprioceptive signal returned to the communication board."""
        return np.array([self.ell, self.v, self.force(0.0)])


# ---------------------------------------------------------------------------
# Communication board
# ---------------------------------------------------------------------------

@dataclass
class CommunicationBoard:
    """Routes signals between two antagonistic modulators.

    The board does not generate force or motion; it sets the activation
    levels (a_L, a_R) of the two modulators based on:
      - a target reference for the joint state (the lambda-parameter)
      - the current proprioceptive signals from both modulators
      - a haltability-gate input (see Haltability below)

    This implements the SMN claim: 'the antagonistic zones are coupled
    not by a mechanical link but by a communication board that routes,
    gates, and integrates their signals.' (M1 Ch. 2)
    """
    lam: float = 0.0           # reference joint position (Feldman lambda)
    gain_p: float = 8.0        # proportional gain on position error
    gain_d: float = 1.5        # derivative gain on velocity
    co_contraction: float = 0.05  # baseline co-activation (alert tone)
    halt_gate: float = 1.0     # 1.0 = full transmission, 0.0 = halted

    def commands(self, theta: float, theta_dot: float,
                 alert_bias: float, alert_gain: float) -> tuple[float, float]:
        """Compute activations a_L, a_R for the two zones.

        Args:
            theta: current joint angle (positive => flexion).
            theta_dot: current joint angular velocity.
            alert_bias: additive contribution to partner's activation
                while it is the alert (inactive) zone.
            alert_gain: multiplicative bonus on partner's own drive
                signal (>= 1, equals 1 when no alert).

        Returns:
            (a_L, a_R) in [0, 1]^2.
        """
        # During halt: both zones return to baseline co-contraction.
        # No drive transmitted from board; no alert-derived drive. The
        # alert energy itself persists in the Haltability object and
        # decays passively (see Haltability.step). On halt release the
        # accumulated alert energy biases the partner's responsiveness.
        if self.halt_gate < 0.5:
            return self.co_contraction, self.co_contraction
        err = self.lam - theta
        # Raw drive from position-velocity error.
        drive = self.gain_p * err - self.gain_d * theta_dot
        if drive >= 0:
            # Flexor active. Extensor is the alert partner.
            a_L = float(np.clip(drive, 0.0, 1.0))
            a_R = float(np.clip(self.co_contraction + alert_bias,
                                0.0, 1.0))
        else:
            # Extensor active. Apply alert gain to its drive (this is
            # what makes resumption fast: the partner drive is amplified
            # by accumulated alert energy at the moment it becomes the
            # active zone).
            a_R = float(np.clip(-drive * alert_gain, 0.0, 1.0))
            a_L = float(np.clip(self.co_contraction + alert_bias,
                                0.0, 1.0))
        return a_L, a_R


# ---------------------------------------------------------------------------
# Haltability operator: precise definition of 'alert energy'
# ---------------------------------------------------------------------------

@dataclass
class Haltability:
    """The haltability operator H_alpha.

    The trilogy text says (M1 Ch. 2):
        'when one zone is active, its partner is in a state of heightened
        alert ... readiness is actively maintained, not passively absent.'

    It writes Z_L active, Z_R alert with d/dt E[Z_R] > 0, but does not
    define E. This class makes E precise.

    Definition. The alert energy of the partner zone is the metabolic
    cost the system pays to maintain that zone in a *fast-resumption*
    state. It accumulates while the active zone is loaded and decays
    passively when not actively driven:

        dE_R/dt  =  rho * F_L(t) * 1[building]  -  E_R / tau_E

    Mechanism by which alert energy accelerates resumption.
    Alert is realised as a *tonic excitatory drive* on the partner that
    decays with time constant tau_E. Two separable contributions:

       (i) BIAS: alert raises the partner's baseline activation slightly
           above co_contraction during the active phase, so a small
           movement is detectable in EMG (Signature 1).

      (ii) GAIN: alert raises the partner's gain on its own drive signal
           during a window after halt release, so the partner's force
           develops faster (Signature 2).

    Both contributions vanish when alert energy decays. Only the
    architecture that maintains them produces the predicted signatures.
    """
    rho: float = 0.20          # rate at which load drives alert build-up
    tau_E: float = 1.5         # alert-energy time constant (seconds)
    g_bias: float = 0.05       # bias contribution to a_partner
    g_gain: float = 1.5        # multiplicative gain bonus on partner drive
    E_R: float = 0.0

    def step(self, F_L: float, dt: float) -> float:
        dE = self.rho * F_L - self.E_R / self.tau_E
        self.E_R = max(0.0, self.E_R + dE * dt)
        return self.E_R

    def alert_bias(self) -> float:
        """Bias added to partner activation when active (Signature 1)."""
        return self.g_bias * self.E_R

    def alert_gain(self) -> float:
        """Multiplicative gain bonus on partner drive (Signature 2)."""
        return 1.0 + self.g_gain * self.E_R


# ---------------------------------------------------------------------------
# A single CAZ: two modulators + communication board + haltability
# ---------------------------------------------------------------------------

@dataclass
class CAZ:
    """Single Coordinated Action Zone (joint-level).

    Geometry: a one-DOF joint with two antagonistic modulators
    (flexor Z_L, extensor Z_R) attached at moment arm r on either side.
    Joint angle theta moves the modulators in opposite directions:

        ell_L = ell0 - r * theta     (flexor shortens as theta increases)
        ell_R = ell0 + r * theta     (extensor lengthens as theta increases)

    The joint torque is tau = r * (F_L - F_R), and joint dynamics:

        I * theta_dot_dot = r * (F_L - F_R) - b_joint * theta_dot
    """
    Z_L: SensationModulator = field(default_factory=SensationModulator)
    Z_R: SensationModulator = field(default_factory=SensationModulator)
    board: CommunicationBoard = field(default_factory=CommunicationBoard)
    halt: Haltability = field(default_factory=Haltability)

    r: float = 0.05            # moment arm (m)
    I: float = 0.02            # joint inertia
    b_joint: float = 0.10      # joint damping
    theta: float = 0.0
    theta_dot: float = 0.0

    # Diagnostic logs
    log_t: list[float] = field(default_factory=list)
    log_theta: list[float] = field(default_factory=list)
    log_F_L: list[float] = field(default_factory=list)
    log_F_R: list[float] = field(default_factory=list)
    log_a_L: list[float] = field(default_factory=list)
    log_a_R: list[float] = field(default_factory=list)
    log_E_R: list[float] = field(default_factory=list)
    log_halt: list[float] = field(default_factory=list)

    def step(self, dt: float, t: float) -> None:
        # 1. Update modulator lengths from joint geometry.
        self.Z_L.ell = self.Z_L.ell0 - self.r * self.theta
        self.Z_R.ell = self.Z_R.ell0 + self.r * self.theta
        self.Z_L.v = -self.r * self.theta_dot
        self.Z_R.v = self.r * self.theta_dot

        # 2. Communication board sets activations from current state +
        #    partner alert energy (bias and gain components).
        a_L, a_R = self.board.commands(self.theta, self.theta_dot,
                                        self.halt.alert_bias(),
                                        self.halt.alert_gain())

        # 3. Compute forces.
        F_L = self.Z_L.force(a_L)
        F_R = self.Z_R.force(a_R)

        # 4. Update alert energy of the partner. Alert only BUILDS when
        #    the zone is being actively driven by the board (halt_gate=1).
        #    During halt the alert decays passively. By default we treat
        #    Z_R as the partner of Z_L when Z_L is more active, and
        #    vice-versa. Use the larger activation as 'active'.
        building = self.board.halt_gate >= 0.5
        if a_L >= a_R:
            self.halt.step(F_L if building else 0.0, dt)
        else:
            self.halt.step(F_R if building else 0.0, dt)

        # 5. Joint dynamics.
        tau = self.r * (F_L - F_R) - self.b_joint * self.theta_dot
        theta_ddot = tau / self.I
        self.theta_dot += theta_ddot * dt
        self.theta += self.theta_dot * dt

        # 6. Log.
        self.log_t.append(t)
        self.log_theta.append(self.theta)
        self.log_F_L.append(F_L)
        self.log_F_R.append(F_R)
        self.log_a_L.append(a_L)
        self.log_a_R.append(a_R)
        self.log_E_R.append(self.halt.E_R)
        self.log_halt.append(self.board.halt_gate)
