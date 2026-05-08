# ============================================================================
# Single-CAZ block diagram (Figure 2 in the paper).
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Generates the single-CAZ architectural schematic showing the
#       antagonistic zone pair, mechanical and messaging interfaces, communication
#       board, and haltability operator. Pure schematic; no simulation.
#
# Produces:
#   figures/fig0_caz_architecture.{pdf,png}
#
# How to run:
#   python architecture_figure.py  →  writes
#   fig0_caz_architecture.{pdf,png}.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Generate architectural schematic for Preprint 1: the CAZ block diagram
showing Sensation Modulators, communication board, and signal flow.

This is the load-bearing figure of the architecture section.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.patches import ConnectionPatch

OUT = os.environ.get(
    'SMN_FIGURES_DIR',
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  '..', 'figures')))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.size': 10,
    'figure.dpi': 130,
})


def fig_caz_block():
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis('off')

    # Communication board (top center)
    cb = FancyBboxPatch((3.0, 5.3), 4.0, 1.0,
                        boxstyle='round,pad=0.05,rounding_size=0.15',
                        facecolor='#dde7ef', edgecolor='#1f4e79', lw=1.5)
    ax.add_patch(cb)
    ax.text(5.0, 5.93, 'Communication Board',
            ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(5.0, 5.55, 'routes / gates / integrates / broadcasts',
            ha='center', va='center', fontsize=9, color='#444')

    # Z+ modulator (left)
    zL = FancyBboxPatch((0.4, 2.7), 2.6, 1.5,
                        boxstyle='round,pad=0.04,rounding_size=0.12',
                        facecolor='#ffe9d6', edgecolor='#c0392b', lw=1.5)
    ax.add_patch(zL)
    ax.text(1.7, 3.85, r'$Z_+$  (e.g. flexor)',
            ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(1.7, 3.45, 'Sensation Modulator', ha='center', fontsize=8.5,
            color='#444')
    ax.text(1.7, 3.15, '(senses + acts)', ha='center', fontsize=8.5,
            color='#444', style='italic')

    # Z- modulator (right)
    zR = FancyBboxPatch((7.0, 2.7), 2.6, 1.5,
                        boxstyle='round,pad=0.04,rounding_size=0.12',
                        facecolor='#ffe9d6', edgecolor='#c0392b', lw=1.5)
    ax.add_patch(zR)
    ax.text(8.3, 3.85, r'$Z_-$  (e.g. extensor)',
            ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(8.3, 3.45, 'Sensation Modulator', ha='center', fontsize=8.5,
            color='#444')
    ax.text(8.3, 3.15, '(senses + acts)', ha='center', fontsize=8.5,
            color='#444', style='italic')

    # Transducers (sense organs, bottom)
    sp = FancyBboxPatch((3.0, 0.55), 4.0, 0.8,
                        boxstyle='round,pad=0.04,rounding_size=0.12',
                        facecolor='#eaf3df', edgecolor='#3a6b35', lw=1.2)
    ax.add_patch(sp)
    ax.text(5.0, 0.95, 'Transducers (sense organs)',
            ha='center', va='center', fontsize=9.5, fontweight='bold')

    # No-direct-mechanical-link dashed line between Z+ and Z-
    ax.plot([3.0, 7.0], [3.45, 3.45], ls='--', color='#777', lw=1.2)
    ax.text(5.0, 3.0, 'no direct mechanical link', ha='center',
            fontsize=8, color='#666', style='italic')

    # Bidirectional arrows: Z+ <-> Communication Board
    arrL_up = FancyArrowPatch((1.3, 4.2), (3.6, 5.3),
                               arrowstyle='->', mutation_scale=14,
                               color='#1f4e79', lw=1.4)
    arrL_down = FancyArrowPatch((4.0, 5.3), (1.7, 4.2),
                                 arrowstyle='->', mutation_scale=14,
                                 color='#1f4e79', lw=1.4)
    ax.add_patch(arrL_up); ax.add_patch(arrL_down)
    ax.text(2.0, 4.85, 'afferent', fontsize=8, color='#1f4e79',
            rotation=27)
    ax.text(3.0, 4.55, 'efferent', fontsize=8, color='#1f4e79',
            rotation=27)

    # Bidirectional arrows: Z- <-> Communication Board
    arrR_up = FancyArrowPatch((8.7, 4.2), (6.4, 5.3),
                               arrowstyle='->', mutation_scale=14,
                               color='#1f4e79', lw=1.4)
    arrR_down = FancyArrowPatch((6.0, 5.3), (8.3, 4.2),
                                 arrowstyle='->', mutation_scale=14,
                                 color='#1f4e79', lw=1.4)
    ax.add_patch(arrR_up); ax.add_patch(arrR_down)
    ax.text(7.4, 4.85, 'afferent', fontsize=8, color='#1f4e79',
            rotation=-27)
    ax.text(6.4, 4.55, 'efferent', fontsize=8, color='#1f4e79',
            rotation=-27)

    # Transducer -> Communication Board
    arr_sp = FancyArrowPatch((5.0, 1.35), (5.0, 5.3),
                              arrowstyle='->', mutation_scale=14,
                              color='#3a6b35', lw=1.2)
    ax.add_patch(arr_sp)
    ax.text(5.15, 3.7, 'sensory input', fontsize=8, color='#3a6b35',
            rotation=90)

    # Mechanical interaction with habitat (curved arrows from modulators
    # down to a habitat strip)
    habitat = Rectangle((0.0, 0.0), 10.0, 0.35, facecolor='#f0f0f0',
                        edgecolor='none')
    ax.add_patch(habitat)
    ax.text(5.0, 0.18, 'habitat (world)', ha='center', fontsize=8.5,
            color='#444', style='italic')

    arr_zL_h = FancyArrowPatch((1.3, 2.7), (1.3, 0.35),
                                arrowstyle='<->', mutation_scale=10,
                                color='#c0392b', lw=0.8)
    arr_zR_h = FancyArrowPatch((8.7, 2.7), (8.7, 0.35),
                                arrowstyle='<->', mutation_scale=10,
                                color='#c0392b', lw=0.8)
    ax.add_patch(arr_zL_h); ax.add_patch(arr_zR_h)
    ax.text(0.45, 1.6, 'mech.\ncoupling', fontsize=7.5, color='#c0392b',
            ha='center')
    ax.text(9.55, 1.6, 'mech.\ncoupling', fontsize=7.5, color='#c0392b',
            ha='center')

    # Title
    ax.text(5.0, 6.7, 'A Coordinated Action Zone (CAZ)',
            ha='center', va='center', fontsize=12, fontweight='bold')

    plt.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig0_caz_architecture.png'),
                bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig0_caz_architecture.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    print('Architecture figure saved.')


if __name__ == '__main__':
    fig_caz_block()
