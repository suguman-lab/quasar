"""The unified editorial figure style."""

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

from quasar.paper.plotstyle import CMAP, PALETTE, serif_title, use_magazine_style


def test_use_magazine_style_sets_rcparams_palette_and_cmap():
    pal = use_magazine_style()
    assert pal == PALETTE
    assert mpl.rcParams["axes.spines.top"] is False
    assert mpl.rcParams["axes.spines.right"] is False
    cycle_colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    assert cycle_colors[0] == PALETTE[0]
    # 'mako' is registered by seaborn (imported inside use_magazine_style).
    plt.get_cmap(CMAP)  # raises if not registered


def test_serif_title_uses_serif_family():
    use_magazine_style()
    fig, ax = plt.subplots()
    t = serif_title(ax, "hello")
    fams = t.get_fontfamily()
    assert "serif" in fams or any("serif" in str(f).lower() for f in fams)
    plt.close(fig)
