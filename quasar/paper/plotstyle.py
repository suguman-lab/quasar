"""Unified *editorial* figure style for QUASAR figures.

An FT/Economist-flavoured look: a warm off-white canvas, a serif display font
for titles, a humanist sans for labels, de-spined axes with a faint horizontal
grid, and a curated qualitative palette. Call :func:`use_magazine_style` once per
script; use :func:`serif_title` for axis titles and
``PALETTE`` / ``STATE_COLORS`` / ``CMAP`` for explicit colours.

Deliberately light: pure matplotlib rcParams (+ seaborn only to register the
``mako`` colormap), so it composes with any plotting code.
"""

from __future__ import annotations

# Curated qualitative palette: teal, ochre, brick, slate, olive, plum, charcoal.
PALETTE = ["#1B6D72", "#C8842B", "#9E3A26", "#3F5A7A", "#6F7B3A", "#7D4A6E", "#3A3A3A"]

# Categorical node colours for the MDP diagram (muted to match the palette).
STATE_COLORS = {"goal": "#8FBF9F", "fail": "#CF8B86", "default": "#8AA9C9"}

# Perceptually-uniform sequential colormap for heatmaps (registered by seaborn).
CMAP = "mako"

CANVAS = "#FBFAF7"


def use_magazine_style() -> list[str]:
    """Apply the editorial style globally (idempotent). Returns ``PALETTE``."""
    import matplotlib as mpl

    try:  # seaborn registers 'mako'/'rocket'/... colormaps on import
        import seaborn as sns

        sns.set_palette(PALETTE)
    except Exception:
        pass

    mpl.rcParams.update(
        {
            "figure.facecolor": CANVAS,
            "axes.facecolor": CANVAS,
            "savefig.facecolor": CANVAS,
            "savefig.bbox": "tight",
            "axes.edgecolor": "#3A3A3A",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#9A9A9A",
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "axes.prop_cycle": mpl.cycler(color=PALETTE),
            "axes.titlelocation": "left",
            "axes.titlepad": 10.0,
            "axes.titlesize": 13,
            "axes.titleweight": "regular",
            "axes.labelsize": 11,
            "axes.labelcolor": "#222222",
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.serif": ["Charter", "PT Serif", "Palatino", "Georgia", "DejaVu Serif"],
            "font.size": 11,
            "text.color": "#222222",
            "xtick.color": "#444444",
            "ytick.color": "#444444",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.dpi": 110,
            # TrueType, not Type 3: publishers (AAAI among them) reject Type 3 fonts.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return PALETTE


def serif_title(ax, text: str, **kwargs):
    """Set an axis title in the editorial serif display font."""
    return ax.set_title(text, fontfamily="serif", **kwargs)
