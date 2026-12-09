"""Shared figure style: one palette, thin lines, recessive axes."""
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, YELLOW, GRAY, INK = '#257de0', '#f47230', '#00b894', '#f2a600', '#6b7280', '#1f2937'
SERIES = [BLUE, ORANGE, GREEN, YELLOW]


def style():
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': GRAY, 'axes.labelcolor': INK, 'xtick.color': GRAY,
                         'ytick.color': GRAY, 'legend.frameon': False, 'lines.linewidth': 2,
                         'figure.dpi': 110, 'savefig.bbox': 'tight'})


def save(fig, name, folder=None):
    """Save to the guide's figure folder when it exists, so the notebooks also build the guide."""
    import os
    folder = folder or os.path.join(os.path.dirname(__file__), '..', 'guide', 'figures')
    if os.path.isdir(folder):
        fig.savefig(os.path.join(folder, name + '.pdf'), bbox_inches='tight')
