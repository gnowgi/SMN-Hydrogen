# SMN-Hydrogen — Reference simulations for the Sensation Modulating Network

> **The Hydrogen atom of the SMN.** This repository is the *zeroth model* of the Sensation Modulating Network architecture: the smallest possible code that exhibits each of the architecture's predicted empirical contrasts. We name it after the Hydrogen atom because, like the Hydrogen atom in physics, it isn't the full story — it's the simplest instance that already exposes the structural commitments. Richer instances are coming; this one is the reference point against which they will be tested.

Companion code for the paper *The Sensation Modulating Network: Haltability as the architectural ground for object-directed phenomenology* by G. Nagarjuna and Durgaprasad Karnam ([preprint forthcoming](#citation)).

## What this repository provides

Existence proofs for the eight architectural **registers** catalogued in the paper. Each register is a quantitative empirical contrast the architecture predicts; each script in this repo realises one or more of them in the smallest way the equations allow. The simulations are **reference implementations**: they demonstrate that the specified equations can generate the predicted contrasts. They are **not** complete biological models, **not** optimised for performance, and **not** the end of the architectural story.

Numerical method throughout: explicit Euler with fixed step (`dt = 1e-3 s` for fast mechanical experiments, `dt = 5e-3 s` for slower reafference / crossing experiments). All randomness is seeded; figures are bit-reproducible across runs.

## License

GPL v3. See `LICENSE`. In short: you can use, modify, and redistribute this code, but derivative works must also be GPL v3, and you must preserve copyright/attribution. If you use this code in published work, please cite the accompanying paper (see [Citation](#citation) below).

## What the registers are and which scripts produce them

| Register | What it shows | Script | Figure |
|---|---|---|---|
| R1 | Tonic load coupling: partner zone activation scales with active load | `make_figures.py` | `fig2_signature1` |
| R2 | Resumption-latency advantage of SMN haltability over classical inhibition | `make_figures.py` | `fig3_signature2` |
| R3 | Reafference / self-vs-world: residual stays at noise floor under self-modulation, jumps under exafference | `reafference_experiment.py` | `fig5_signature3_reafference` |
| R4 | Sensorimotor contingency mastery: predictor learns the agent's contingency law | `reafference_experiment.py` | `fig6_signature4_contingency` |
| R5 | Intra-body SMAP / dual-signal residual: two CAZs in one body sharing a SMAP show structural residual decay | `reafference_experiment.py` and `intrabody_experiment.py` | `fig7_signature5_crossing`, `fig9_signature5b_intrabody` |
| R6 | Surprise-driven attention and auto-halt | `attention_experiment.py` | `fig8_signature6_attention` |
| R7 | Shared intentionality through mutual adaptation (hypothesis) | `shared_intentionality_experiment.py` | `fig10_signature7_shared_intentionality` |
| R8 | Dual-signal contrast across three configurations (self / world / other) | `dsc_experiment.py` | `fig12_signature9_dsc` |

In addition:

| | What it shows | Script | Figure |
|---|---|---|---|
| | Single-CAZ time-traces | `make_figures.py` | `fig1_traces` |
| | Robustness to sensor noise | `make_figures.py` | `fig4_noise_robustness` |
| | Single-CAZ architecture schematic | `architecture_figure.py` | `fig0_caz_architecture` |
| | Layered SMN architecture (matplotlib version, see note below) | `smn_architecture_figure.py` | `smn_layered_architecture` |

## File map

**Library modules** (imported by the experiment scripts; not normally run on their own):

- `caz_model.py` — the single-CAZ dynamical model (Sensation Modulators, communication board, haltability operator, alert energy)
- `transducer.py` — transducer (read-only sense organ), reafference predictor, residual

**Entry points** (run these to reproduce the figures):

- `make_figures.py` — Registers 1, 2, plus single-CAZ traces and noise robustness
- `inhibition_baseline.py` — SMN-vs-classical-inhibition comparison protocol (used by other scripts)
- `experiment.py` — small-amplitude reversal protocol where alert energy is detectable
- `robustness.py` — parameter-perturbation sweeps for Registers 1 and 2
- `reafference_experiment.py` — Registers 3, 4, 5
- `intrabody_experiment.py` — Register 5 in the intra-body configuration
- `attention_experiment.py` — Register 6
- `shared_intentionality_experiment.py` — Register 7 (hypothesis)
- `dsc_experiment.py` — Register 8 (the dual-signal contrast)
- `architecture_figure.py` — single-CAZ schematic
- `smn_architecture_figure.py` — layered SMN architecture (matplotlib version)
- `diagnose.py` — debugging script for the SMN-vs-inhibition contrast (development utility)

## Note on the architecture diagram

The layered SMN architecture diagram (`smn_layered_architecture.pdf`) referenced from the paper is **hand-edited in Inkscape** and lives with the paper repository, not this code repository. The matplotlib script `smn_architecture_figure.py` here produces an earlier programmatic version of the same diagram and is preserved for reference and reproducibility — it is not the version printed in the paper.

## How to run

Dependencies (also listed in `requirements.txt`):
- Python 3.8+
- numpy >= 1.20
- matplotlib >= 3.3

Install with:

```
pip install -r requirements.txt
```

To reproduce all figures used in the paper, run from this directory:

```
python make_figures.py
python reafference_experiment.py
python intrabody_experiment.py
python attention_experiment.py
python shared_intentionality_experiment.py
python dsc_experiment.py
python architecture_figure.py
```

Each entry-point script has its own header documenting what it does, what it produces, and how to interpret the output. By default the scripts write figures to `../figures/` (i.e. a `figures/` directory next to the `simulations/` directory in the project tree); the directory is created if missing. To redirect output to a different location, set the `SMN_FIGURES_DIR` environment variable, e.g.:

```
SMN_FIGURES_DIR=/tmp/smn-figs python make_figures.py
```

To verify robustness of Registers 1 and 2 across parameter perturbations:

```
python robustness.py
```

This produces a table of perturbation results, not a figure. The table is referenced in the paper's discussion of robustness.

## Reproducibility notes

- The simulations use fixed-step Euler integration with `dt = 1e-3 s` for fast mechanical experiments and `dt = 5e-3 s` for the longer reafference / crossing experiments. Total simulation time is 1.5–30 seconds depending on the protocol.
- All randomness is seeded with `numpy.random.default_rng(<integer>)` at the call site; the seeds are pinned in each script (e.g. `default_rng(7)` in `reafference_experiment.py`, `default_rng(33)` in `dsc_experiment.py`). Figures are bit-reproducible across runs on a given numpy version. There is no GPU or accelerator dependency.
- For the dual-signal contrast (Register 8): Case A's DSI saturates close to 1 because the broadcast operator (modelled as a fast first-order filter with `tau_broadcast=0.05 s`) is much faster than the target-update bandwidth (segments of `T/20=1.5 s`). The saturation is emergent from the broadcast dynamics rather than tautological — slowing `tau_broadcast` toward the target period would degrade DSI. Case B's near-zero DSI depends on the object schedule (60 segments) being faster than the predictor's `track_world_rate=1.0` adaptation budget. Case C's intermediate DSI similarly depends on the same learning rate.
- The numerical values reported in the paper (DSI close to 1 in self-contact, residual reduction of ~92% in mutual adaptation, etc.) are reproducible to about 3–4 significant figures across reasonable numpy versions. Differences beyond that may indicate a regression in the simulation; report to the authors.

## Reproducing a specific register

If a reviewer wants to reproduce only one register, run only the corresponding script. The scripts are independent — each loads its own copy of the relevant library modules and writes only its own figures. There is no shared mutable state between scripts.

The exception is `inhibition_baseline.py`, which is both a script in its own right and a library imported by `experiment.py`, `make_figures.py`, `robustness.py`, and `diagnose.py`. Reading `inhibition_baseline.py` first is the easiest way to understand the SMN-vs-classical-inhibition protocol, since it's the cleanest implementation of that core comparison.

## Citation

If you use this code in published work, please cite the accompanying paper:

```bibtex
@unpublished{Nagarjuna2026SMN,
  author    = {Nagarjuna, G. and Karnam, Durgaprasad},
  title     = {The {S}ensation {M}odulating {N}etwork: Haltability as
               the architectural ground for object-directed phenomenology},
  year      = {2026},
  note      = {Preprint. Code at \url{https://github.com/gnowgi/SMN-Hydrogen}.}
}
```

## Why "Hydrogen"

The Hydrogen atom of physics has only one proton and one electron. It is not the full periodic table. But it is the simplest instance of an atom, and it already exposes the structural commitments — orbitals, energy levels, spectral lines — that any larger atom shares. You learn the architecture of matter from Hydrogen first.

This repository is the same kind of object for the SMN architecture. Two zones, one CAZ, one transducer, one predictor, one haltability operator. No multi-CAZ network, no broadcast operator, no NAP/TAP layer. It is the smallest system that already exhibits the eight registers; it is the reference point against which richer instances will be compared.

## Contributing

Bug reports, parameter-sweep contributions, and suggestions for additional registers are welcome. Please open issues / pull requests on GitHub. Larger contributions (new register protocols, biophysical realisations of $\Phi/\Psi$, multi-CAZ extensions) are best discussed in an issue first.

Contributions are accepted under the same GPL v3 license as the existing code. By submitting a contribution you are licensing it under GPL v3.

## Contact

- Author (this repository): G. Nagarjuna ([nagarjuna@iiserpune.ac.in](mailto:nagarjuna@iiserpune.ac.in)).
- Repository: <https://github.com/gnowgi/SMN-Hydrogen>
- Issues / questions: please use the GitHub issue tracker.
