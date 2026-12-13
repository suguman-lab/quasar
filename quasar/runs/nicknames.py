"""Human-readable nicknames for run_ids.

The hash from `RunConfig.run_id()` is still the source of truth for
content-addressed runs (see quasar/core/config.py). This module attaches a
deterministic human nickname to each hash so folder names like

    runs/laozi_0112c866eb51d018/

are recognizable at an `ls` line, without ever changing what the hash means.

Determinism: `nickname_for_hash(h)` seeds `random.Random(h)` and picks from
`NAMES`. The same hash always maps to the same nickname *given the same
NAMES list*. If you later add a name, mappings for some hashes may shift;
existing folders on disk are unaffected because the runner looks them up by
hash suffix, not by recomputing the nickname.

Collisions: with N names and uniform pick-by-hash, two distinct hashes
collide on nickname with probability ~1/N per pair. Cosmetic only; the
hash is still unique.
"""

from __future__ import annotations

import random
import re
import unicodedata


# TODO(user): fill in the NAMES list. Aim for ~40-60 names across the six
# categories below. Names are stored exactly as you'd write them in prose;
# `_slug()` handles the filesystem-safe normalization.
#
# Categories to cover:
#   - Western philosophers       (e.g. "Plato", "Kant", "Hume", "Wittgenstein")
#   - Mathematicians             (e.g. "Gauss", "Euler", "Noether", "Ramanujan")
#   - Computer scientists        (e.g. "Turing", "Dijkstra", "Hopper", "Knuth")
#   - Physicists                 (e.g. "Maxwell", "Feynman", "Dirac", "Curie")
#   - Eastern philosophers       (e.g. "Laozi", "Zhuangzi", "Nagarjuna", "Dogen")
#   - Chinese ancient figures    (e.g. "Zhuge Liang", "Sima Qian", "Wang Yangming")
#
# Trade-off: more names => lower collision rate but more cognitive load.
# Recommend ~50.
NAMES: list[str] = [
    # Western philosophers
    "Plato",
    "Aristotle",
    "Immanuel Kant",
    "David Hume",
    "Ludwig Wittgenstein",
    "Friedrich Nietzsche",
    "René Descartes",
    "John Locke",
    
    # Mathematicians
    "Carl Friedrich Gauss",
    "Leonhard Euler",
    "Emmy Noether",
    "Srinivasa Ramanujan",
    "Ada Lovelace",
    "Euclid",
    "Pierre de Fermat",
    "Henri Poincaré",
    "David Hilbert",
    
    # Computer scientists
    "Alan Turing",
    "Edsger W. Dijkstra",
    "Grace Hopper",
    "Donald Knuth",
    "John von Neumann",
    "Claude Shannon",
    "Margaret Hamilton",
    "Tim Berners-Lee",
    "Linus Torvalds",
    
    # Physicists
    "Albert Einstein",
    "James Clerk Maxwell",
    "Richard Feynman",
    "Paul Dirac",
    "Marie Curie",
    "Niels Bohr",
    "Werner Heisenberg",
    "Galileo Galilei",
    "Isaac Newton",
    
    # Eastern philosophers
    "Laozi",
    "Zhuangzi",
    "Nagarjuna",
    "Dogen",
    "Confucius",
    "Mencius",
    "Sun Tzu",
    "Bodhidharma",
    
    # Chinese ancient figures
    "Zhuge Liang",
    "Sima Qian",
    "Wang Yangming",
    "Qin Shi Huang",
    "Emperor Wu of Han",
    "Li Bai",
    "Du Fu",
    "Su Shi",
]


def _slug(name: str) -> str:
    """Filesystem-safe slug: ASCII lowercase, spaces -> hyphens.

    "Zhuge Liang" -> "zhuge-liang"
    "Nāgārjuna"   -> "nagarjuna"
    "Erdős"       -> "erdos"
    """
    # Normalize unicode to closest ASCII (strips diacritics).
    normalized = unicodedata.normalize("NFKD", name)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    lower = ascii_only.lower().strip()
    # Spaces, underscores, and other separators -> single hyphen.
    hyphenated = re.sub(r"[\s_]+", "-", lower)
    # Drop anything that isn't [a-z0-9-].
    cleaned = re.sub(r"[^a-z0-9-]", "", hyphenated)
    # Collapse repeated hyphens and trim.
    return re.sub(r"-+", "-", cleaned).strip("-")


def nickname_for_hash(run_id: str) -> str:
    """Deterministic, filesystem-safe nickname for a run_id hash.

    Seeds an RNG by the hash string itself so the same hash always maps to
    the same nickname (given the same NAMES list).
    """
    if not NAMES:
        raise ValueError("NAMES list is empty; populate quasar/runs/nicknames.py")
    rng = random.Random(run_id)
    return _slug(rng.choice(NAMES))


def nicknamed_run_id(run_id: str) -> str:
    """Return `{nickname}_{run_id}`, the prefixed folder name for new runs."""
    return f"{nickname_for_hash(run_id)}_{run_id}"


def run_id_from_folder(name: str) -> str:
    """Recover the run_id hash from a run folder name.

    Inverse of :func:`nicknamed_run_id`: folders are either the legacy hash-only
    layout (``{run_id}``) or the nicknamed layout (``{nickname}_{run_id}``); the
    hash is always the trailing ``_``-delimited component. This is the one place
    that decodes the folder-naming contract -- callers that need the hash
    (``quasar.runs.paths.resolve_run_path``, and the fetch tooling) go through here rather
    than re-deriving the split, so changing the scheme touches a single module.
    """
    return name.rsplit("_", 1)[-1] if "_" in name else name
