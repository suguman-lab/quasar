# QUASAR — instructions for Claude

Domain glossary lives in [CONTEXT.md](CONTEXT.md); architectural decisions in
[docs/adr/](docs/adr/). Read the relevant entries before renaming concepts or
re-deciding settled questions.

## Figures

There are no notebooks in this repo. Anything a reader runs is a script:
`examples/quickstart.py` (one run end to end), `scripts/reproduce_paper.py` (every
paper figure and table from `results/`), and `experiments/*.py`.

Every figure MUST use the house plotting style, never hand-rolled matplotlib defaults:

```python
from analysis.plotstyle import use_magazine_style, PALETTE, serif_title

use_magazine_style()   # idempotent and global; call once before plotting
```

- Use `PALETTE` / `STATE_COLORS` / `CMAP` for explicit colours.
- Shared plotting helpers belong in `analysis/`; generalize there rather than
  duplicating plot code inside a script.

## Benchmarks

`mdps/` is built by Storm (`python -m generators.build`, needs the `build` extra) and
committed. Storm is the source of truth for V* and for end components; the in-house
value iteration and MEC detector are cross-checks only (`tests/test_storm_build.py`).
