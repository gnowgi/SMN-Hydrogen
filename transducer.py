# ============================================================================
# Single-port transducer, reafference predictor, residual.
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Library module imported by experiment scripts. Implements the world-side
#       sensory channel: a transducer that reads (theta - phi) through a
#       Gaussian receptive field, a predictor that estimates s-hat from internal
#       state, and a residual r = s - s-hat that drives surprise-related
#       dynamics.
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
Single-port transducers and reafference for the SMN.

This module extends the CAZ architecture with the missing half: the
sensation side of sensation-modulating networks.

Architectural commitments (following M1 Ch. 2 and the von Holst /
Jekely / Crapse-Sommer literature):

  1. A transducer S (the classical sense organ) converts a physical
     perturbation in the agent's environment into a neural signal
     s(t) -- read-only, no mechanical write-back. (M1 Ch. 2.)

  2. The transducer's reading depends on the agent's geometric
     configuration. When the agent acts (modulates), the reading
     changes -- this is reafference. When the world changes, the
     reading also changes -- this is exafference. The architecture's
     job is to distinguish these.

  3. The reafference predictor in the communication board uses an
     efference copy of the modulator activations to predict the
     transducer reading. Prediction error = actual - predicted is
     the reafference residual.

  4. Reafference residual modulates the haltability operator's alert
     energy. This is what gives 'unexpected sensory change' its
     attention-grabbing property: the same E_R that distinguishes
     SMN haltability from inhibition is the substrate of attention.

References (in our bib):
  von Holst & Mittelstaedt 1950 (Reafferenzprinzip)
  Crapse & Sommer 2008 (Corollary discharge across the animal kingdom)
  Cullen 2019; Cullen et al. 2009 (vestibular reafference suppression)
  Jekely, Godfrey-Smith & Keijzer 2021 (reafference and the self)
  O'Regan & Noe 2001 (sensorimotor contingencies)
  Froese & Di Paolo 2011 (perceptual crossing in enaction)
  Adams, Shipp & Friston 2013 (predictions not commands)
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ---------------------------------------------------------------------------
# The world: stimuli that the transducer can detect
# ---------------------------------------------------------------------------

@dataclass
class WorldStimulus:
    """A simple stimulus source in the agent's world.

    The stimulus is parameterised by an angular position phi (in the
    same coordinate frame as the joint angle theta) and an intensity I.
    The stimulus may move under an external schedule (a function of
    time), which gives us 'exafferent' change to contrast with the
    'reafferent' change produced by the agent's own movement.
    """
    phi: float = 0.30          # angular position in joint frame
    intensity: float = 1.0
    motion: callable = None    # optional time-varying phi(t)

    def position(self, t: float) -> float:
        if self.motion is None:
            return self.phi
        return self.phi + self.motion(t)


# ---------------------------------------------------------------------------
# Single-port transducer
# ---------------------------------------------------------------------------

@dataclass
class SinglePortTransducer:
    """A read-only transducer with a Gaussian receptive field.

    The transducer reads s(t) = I * exp(-(theta - phi(t))^2 / sigma^2)
    where theta is the agent's joint angle and phi(t) is the stimulus
    angular position. The Gaussian receptive field is the simplest
    non-trivial form: a tuning curve. The structural commitment is
    that s is a function of BOTH the agent's configuration and the
    world state, so any change in s is ambiguous between reafferent
    (theta changed) and exafferent (phi changed) origin.
    """
    sigma: float = 0.10        # receptive field width
    noise: float = 0.01        # additive sensory noise

    def read(self, theta: float, stim: WorldStimulus, t: float,
             rng: np.random.Generator | None = None) -> float:
        delta = theta - stim.position(t)
        s_clean = stim.intensity * np.exp(-(delta**2) / (self.sigma**2))
        if rng is None or self.noise == 0:
            return float(s_clean)
        return float(s_clean + rng.normal(0, self.noise))


# ---------------------------------------------------------------------------
# Reafference predictor in the communication board
# ---------------------------------------------------------------------------

@dataclass
class ReafferencePredictor:
    """Predicts the transducer reading from proprioception + world model.

    The predictor implements a forward model: given the agent's CURRENT
    joint angle theta (observable proprioceptively, from the modulators
    of the same CAZ) and the agent's INTERNAL ESTIMATE of the world
    state (here, the stimulus position phi_hat), it predicts the
    transducer reading

        s_hat = transducer.read(theta, stim_estimate, t)

    Crucially:

      - theta is directly observable -- proprioception is veridical for
        the agent's own configuration.
      - phi_hat (the agent's estimate of the world) is NOT directly
        observable. It must be inferred from history, and its accuracy
        is what determines whether the agent can predict
        world-generated changes.

    This split is the core of the reafference principle:

      - Self-generated change (agent moves, world static):
        theta updates, phi_hat correctly stays put, s_hat tracks s.
        Residual ~ 0.

      - World-generated change (agent still, world moves):
        theta is stable, phi_hat is outdated, s changes but s_hat does
        not. Residual is large.

    The predictor optionally adapts phi_hat through prediction error
    (a simple Kalman-like update). When it does, it 'masters the
    contingency' for that stimulus.

    Internal state:
        s_hat       : predicted transducer reading
        phi_hat     : estimate of stimulus position
        track_world : if True, slowly update phi_hat from residual
    """
    s_hat: float = 0.0
    track_world_rate: float = 0.0   # 0 = ignore world motion; >0 = adapt
    last_residual_history: list = field(default_factory=list)

    def predict(self, theta: float, transducer: SinglePortTransducer,
                stim_estimate: WorldStimulus, t: float, dt: float) -> float:
        # Predict at the actual theta (proprioception is veridical) and
        # at the current estimate of stim position.
        self.s_hat = transducer.read(theta, stim_estimate, t, rng=None)
        return self.s_hat

    def update_world_model(self, residual: float, theta: float,
                           transducer: SinglePortTransducer,
                           stim_estimate: WorldStimulus,
                           t: float, dt: float) -> None:
        """Optionally adapt phi_hat using prediction error.

        We use a simple gradient: if the agent is currently sensitive
        to stimulus position (i.e., the receptive field has nonzero
        slope), residual carries information about phi error.
        """
        if self.track_world_rate <= 0:
            return
        delta = theta - stim_estimate.phi
        # ds/dphi at current configuration:
        # s = I exp(-(theta - phi)^2 / sigma^2)
        # ds/dphi = s * 2*(theta-phi)/sigma^2
        # If residual > 0, actual s > predicted, meaning phi is closer
        # to theta than predicted (or stronger I, but assume I fixed).
        # We move phi_hat in the direction that reduces residual.
        ds_dphi = self.s_hat * 2 * delta / (transducer.sigma**2)
        if abs(ds_dphi) > 1e-6:
            # Newton-like step: phi_hat += residual / ds_dphi (clipped)
            update = residual / ds_dphi
            update = float(np.clip(update, -0.05, 0.05))
            stim_estimate.phi += self.track_world_rate * update * dt


# ---------------------------------------------------------------------------
# Reafference-augmented CAZ
# ---------------------------------------------------------------------------

# We keep the existing CAZ machinery (caz_model.py) intact and provide a
# wrapper that composes it with a transducer + predictor and routes the
# reafference residual into the haltability operator.

from caz_model import (
    SensationModulator, CommunicationBoard, Haltability, CAZ
)


@dataclass
class ReafferenceCAZ:
    """A CAZ augmented with a transducer + reafference.

    Key extension: the reafference residual r(t) = s(t) - s_hat(t)
    drives an additional contribution to the alert energy E_R. Large
    unpredicted sensory change builds alert independently of the
    active zone's load -- and this alert can in turn HALT the ongoing
    action. The architecture thus realises the trilogy's claim that
    'differentiation of difference is the valid condition for
    cognitive awareness' (Bateson) as a measurable mechanism.
    """
    caz: CAZ = field(default_factory=CAZ)
    transducer: SinglePortTransducer = field(default_factory=SinglePortTransducer)
    predictor: ReafferencePredictor = field(default_factory=ReafferencePredictor)
    stim: WorldStimulus = field(default_factory=WorldStimulus)
    stim_estimate: WorldStimulus = field(default_factory=WorldStimulus)

    # Coupling from reafference residual into alert energy.
    # rho_r > 0 means: sensory surprise builds alert. This is the
    # mechanism by which unpredicted sensory change becomes
    # attention-grabbing.
    rho_r: float = 5.0

    # Auto-halt threshold: when the residual exceeds this, the board
    # gates the active drive. This formalises the trilogy's claim
    # that HAPs are triggered by perceptual predicates (M1 Ch. 4).
    auto_halt_threshold: float = 0.30
    auto_halt: bool = False

    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(0))

    # Diagnostic logs
    log_t: list[float] = field(default_factory=list)
    log_s: list[float] = field(default_factory=list)
    log_s_hat: list[float] = field(default_factory=list)
    log_r: list[float] = field(default_factory=list)
    log_E_R: list[float] = field(default_factory=list)
    log_theta: list[float] = field(default_factory=list)
    log_halt: list[float] = field(default_factory=list)
    log_phi_hat: list[float] = field(default_factory=list)
    log_phi: list[float] = field(default_factory=list)

    def step(self, dt: float, t: float) -> None:
        # Read the transducer at the current theta.
        s = self.transducer.read(self.caz.theta, self.stim, t, self.rng)
        # Predict what the transducer SHOULD read given proprioception
        # plus the agent's CURRENT estimate of the world.
        s_hat = self.predictor.predict(self.caz.theta, self.transducer,
                                        self.stim_estimate, t, dt)
        # Reafference residual.
        r = s - s_hat

        # Step the underlying CAZ dynamics.
        self.caz.step(dt, t)

        # Inject the residual into the haltability operator. The
        # absolute residual builds alert energy proportional to surprise.
        self.caz.halt.E_R += self.rho_r * abs(r) * dt

        # Optionally adapt the world model.
        self.predictor.update_world_model(r, self.caz.theta,
                                          self.transducer,
                                          self.stim_estimate, t, dt)

        # Auto-halt: if surprise exceeds threshold, gate the board.
        if abs(r) > self.auto_halt_threshold:
            self.caz.board.halt_gate = 0.0
            self.auto_halt = True
        elif self.auto_halt and abs(r) < 0.5 * self.auto_halt_threshold:
            self.caz.board.halt_gate = 1.0
            self.auto_halt = False

        # Log.
        self.log_t.append(t)
        self.log_s.append(s)
        self.log_s_hat.append(s_hat)
        self.log_r.append(r)
        self.log_E_R.append(self.caz.halt.E_R)
        self.log_theta.append(self.caz.theta)
        self.log_halt.append(self.caz.board.halt_gate)
        self.log_phi_hat.append(self.stim_estimate.phi)
        self.log_phi.append(self.stim.phi)
