# ============================================================================
# Layered SMN architecture diagram (matplotlib version — see CAUTION).
# ============================================================================
#
# Part of the SMN Preprint 1 reference simulation:
#   "The Sensation Modulating Network: An architecture for self/world
#    distinction grounded in opponency at every layer of the body"
#
# Role: Generates a matplotlib version of the layered-SMN architecture diagram.
#       CAUTION: this is NOT the canonical version. The canonical figure is the
#       hand-edited PDF in figures/ (see SMN_DIAGRAM_NOTE.md). Running this
#       script overwrites the canonical PDF with the matplotlib version, which
#       lacks the layout refinements made in Inkscape (axial layer as inner
#       oval, label positions, transducers in the legend, etc.). Run only if you
#       specifically want the matplotlib-generated baseline.
#
# Produces:
#   figures/smn_layered_architecture.{pdf,png,svg}
#
# How to run:
#   python smn_architecture_figure.py  →  WARNING: overwrites the canonical
#   hand-edited diagram. Back it up first if you intend to compare.
#
# Dependencies: Python 3.8+, numpy, matplotlib.
# See README.md for the full guide.
# ============================================================================

"""
Generate the layered SMN architecture diagram for §2.

Shows:
- Autonomic core (visceral CAZs) at the centre
- Axial layer (postural/locomotor CAZs) wrapping it
- Appendicular layer (limbs, oral, ocular CAZs) at the periphery
- Habitat envelope outside, with transducers at the boundary
- Broadcast network shown as fine connecting lines linking layers
- Opponent pair indicators within each layer
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Wedge

OUT = os.environ.get(
    'SMN_FIGURES_DIR',
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  '..', 'figures')))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.bottom': False,
    'axes.spines.left': False,
    'figure.dpi': 130,
})

fig, ax = plt.subplots(figsize=(9.0, 7.5))
ax.set_xlim(-5.5, 5.5)
ax.set_ylim(-5, 5)
ax.set_aspect('equal')
ax.axis('off')

# Colours
COLOR_AUTON = '#c9a96e'  # tan (autonomic)
COLOR_AXIAL = '#5b8a72'  # green (axial)
COLOR_APPEND = '#5278a3' # blue (appendicular)
COLOR_HABITAT = '#ddd'   # very pale grey
COLOR_BROADCAST = '#b8538a'  # magenta-ish, broadcast network lines
COLOR_TRANSDUCER = '#7a3a3a'  # dark red-brown, transducers

# Habitat envelope (outermost) -- shaded
habitat = Wedge((0,0), 5.0, 0, 360, color=COLOR_HABITAT, alpha=0.4)
ax.add_patch(habitat)
ax.text(0, 4.55, 'habitat (world)', ha='center', va='center',
        fontsize=10, style='italic', color='#444')

# Body envelope -- a circle representing "the body"
body_outline = Circle((0, 0), 4.2, fill=False, edgecolor='#777', lw=1.0,
                      linestyle='--')
ax.add_patch(body_outline)

# Appendicular layer (4 arms reaching out: 2 limbs, 1 oral, 1 ocular)
# We use ellipses suggesting limbs at NE, NW, S
def caz_pair(ax, cx, cy, dx=0.4, dy=0.0, color='#000', size=0.22, label=''):
    """Draw a pair of opponent Sensation Modulators as two small circles."""
    c1 = Circle((cx-dx/2, cy-dy/2), size, color=color, ec='black', lw=0.7)
    c2 = Circle((cx+dx/2, cy+dy/2), size, color=color, ec='black', lw=0.7)
    ax.add_patch(c1); ax.add_patch(c2)
    # Show opponent coupling between them
    ax.plot([cx-dx/2, cx+dx/2], [cy-dy/2, cy+dy/2], color='black', lw=0.8,
            zorder=1)
    if label:
        ax.text(cx, cy - max(0.5, abs(dy/2)+0.4),
                label, ha='center', va='top', fontsize=7.5, color='#333')

# --- Appendicular layer (4 CAZs around the periphery) ---
# left arm
caz_pair(ax, -3.2, 1.4, dx=0.7, dy=0.0, color=COLOR_APPEND, label='left arm CAZ')
# right arm
caz_pair(ax,  3.2, 1.4, dx=0.7, dy=0.0, color=COLOR_APPEND, label='right arm CAZ')
# left leg
caz_pair(ax, -2.0, -3.2, dx=0.0, dy=0.7, color=COLOR_APPEND, label='left leg CAZ')
# right leg
caz_pair(ax,  2.0, -3.2, dx=0.0, dy=0.7, color=COLOR_APPEND, label='right leg CAZ')
# oral
caz_pair(ax,  0.0,  3.4, dx=0.6, dy=0.0, color=COLOR_APPEND, label='oral CAZ')
# ocular pair
caz_pair(ax, -1.2,  2.7, dx=0.0, dy=0.4, color=COLOR_APPEND, size=0.16)
caz_pair(ax,  1.2,  2.7, dx=0.0, dy=0.4, color=COLOR_APPEND, size=0.16)
ax.text(-2.55, 2.85, 'ocular CAZ pair', ha='center', va='center',
        fontsize=7.5, color='#333')

ax.text(-4.5, 3.6, 'appendicular layer', ha='left', va='center', fontsize=9,
        color=COLOR_APPEND, fontweight='bold')

# --- Axial layer (postural/trunk, bilateral CAZs) ---
# We draw a vertical chain of bilateral pairs along the trunk.
trunk_xs = [(-0.6, 0.6)]*4
trunk_ys = [1.5, 0.3, -0.9, -2.1]
labels = ['cervical CAZ', 'thoracic CAZ', 'lumbar CAZ', 'sacral CAZ']
for i, ((xL, xR), y) in enumerate(zip(trunk_xs, trunk_ys)):
    cl = Circle((xL, y), 0.20, color=COLOR_AXIAL, ec='black', lw=0.6)
    cr = Circle((xR, y), 0.20, color=COLOR_AXIAL, ec='black', lw=0.6)
    ax.add_patch(cl); ax.add_patch(cr)
    ax.plot([xL, xR], [y, y], color='black', lw=0.7, zorder=1)
    if i == 0 or i == 3:
        ax.text(0, y - 0.45 if i == 3 else y + 0.4, labels[i],
                ha='center', va='center', fontsize=7,
                color='#333')

# rostral-caudal coupling between axial CAZs (anti-phase)
for i in range(len(trunk_ys)-1):
    yL, yU = trunk_ys[i+1], trunk_ys[i]
    ax.plot([0, 0], [yL+0.20, yU-0.20], color='black', lw=0.5, ls=':',
            zorder=1)

ax.text(-3.5, -1.5, 'axial layer\n(bilateral opponency)', ha='center',
        va='center', fontsize=9, color=COLOR_AXIAL, fontweight='bold')

# --- Autonomic core (visceral CAZs) ---
# Two opponent pairs: cardiac (sympathetic vs parasympathetic) and
# respiratory (inspiratory vs expiratory)
caz_pair(ax, 0, 0, dx=0.0, dy=0.55, color=COLOR_AUTON, size=0.18)
ax.text(0.40, 0, 'cardiac\n(symp./parasymp.)', ha='left', va='center',
        fontsize=7, color='#333')

ax.text(2.0, -0.8, 'autonomic core', ha='center',
        va='center', fontsize=9, color=COLOR_AUTON, fontweight='bold')

# --- Single-port transducers at the body--habitat boundary ---
# Show as small triangle markers
trans_positions = [
    (-3.6, 1.95), ( 3.6, 1.95),       # tactile, arms
    (-2.45, -3.6), ( 2.45, -3.6),       # tactile, legs
    (0, 3.85),                            # gustatory/oral
    (-1.2, 3.05), ( 1.2, 3.05),       # visual
    (-0.7, 4.10), ( 0.7, 4.10),       # auditory
]
for tx, ty in trans_positions:
    tri = plt.Polygon([(tx, ty+0.18), (tx-0.16, ty-0.08), (tx+0.16, ty-0.08)],
                       facecolor=COLOR_TRANSDUCER, edgecolor='black', lw=0.5)
    ax.add_patch(tri)

# --- Broadcast network: lines connecting layers ---
# Draw thin magenta lines from autonomic core to each appendicular CAZ
broadcast_targets = [(-3.2, 1.4), (3.2, 1.4), (-2.0, -3.2),
                     (2.0, -3.2), (0, 3.4),
                     (-0.6, 1.5), (0.6, 1.5),
                     (-0.6, 0.3), (0.6, 0.3),
                     (-0.6, -0.9), (0.6, -0.9),
                     (-0.6, -2.1), (0.6, -2.1),
                     (-1.2, 2.7), (1.2, 2.7)]
for tx, ty in broadcast_targets:
    ax.plot([0, tx], [0, ty], color=COLOR_BROADCAST, lw=0.5, alpha=0.45,
            zorder=0)

# Legend (lower right)
legend_x = -5.2
legend_y = -4.55
le_elements = [
    ('CAZ (opponent pair)',
     [Circle((legend_x, legend_y), 0.13, color=COLOR_APPEND, ec='black', lw=0.5),
      Circle((legend_x+0.30, legend_y), 0.13, color=COLOR_APPEND, ec='black',
             lw=0.5)]),
]
# Render legend manually
ax.scatter([legend_x, legend_x+0.30], [legend_y]*2, s=70, c=[COLOR_APPEND]*2,
            edgecolors='black', linewidths=0.5)
ax.plot([legend_x, legend_x+0.30], [legend_y]*2, color='black', lw=0.7)
ax.text(legend_x+0.55, legend_y, 'CAZ (opponent pair)',
        ha='left', va='center', fontsize=8)

ax.plot([legend_x, legend_x+0.40], [legend_y-0.4, legend_y-0.4],
        color=COLOR_BROADCAST, lw=1.0)
ax.text(legend_x+0.55, legend_y-0.4, 'broadcast network',
        ha='left', va='center', fontsize=8, color='#333')

tri_legend = plt.Polygon([(legend_x+0.20, legend_y-0.65),
                          (legend_x+0.05, legend_y-0.85),
                          (legend_x+0.35, legend_y-0.85)],
                          facecolor=COLOR_TRANSDUCER, edgecolor='black',
                          lw=0.5)
ax.add_patch(tri_legend)
ax.text(legend_x+0.55, legend_y-0.78, 'transducer',
        ha='left', va='center', fontsize=8)

# Title
ax.text(0, 4.85, 'Layered organisation of the SMN',
        ha='center', va='center', fontsize=11, fontweight='bold')

# Caption note about opponency
ax.text(5.0, -4.7,
        'every coloured pair = opponent CAZ;\n'
        'every cross-layer link = SMAP-coupled by default',
        ha='right', va='center', fontsize=7.5, style='italic',
        color='#555')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'smn_layered_architecture.png'),
            bbox_inches='tight', dpi=130)
plt.savefig(os.path.join(OUT, 'smn_layered_architecture.pdf'),
            bbox_inches='tight')
plt.savefig(os.path.join(OUT, 'smn_layered_architecture.svg'),
            bbox_inches='tight')
plt.close(fig)

print(f'SMN layered architecture diagram saved to {OUT}')
