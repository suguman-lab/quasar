#!/usr/bin/env bash
#
# download_jani_benchmarks.sh — fetch the JANI MDP benchmarks used by the upstream PAC-learner
# experiments into mdp_models/.
#
# Source: the Quantitative Verification Benchmark Set (QVBS), the canonical home
# of the PRISM benchmark suite, mirrored at github.com/ahartmanns/qcomp. The
# upstream files are named e.g. `ij.3.jani`; the upstream code expects the local
# convention `<model>.v<version>.jani` (see env/main.py:201 and the `version`
# column of env/mdp_benchmark_dispatcher.py:BENCHMARK_CONFIGS — pacman is v2, the
# rest v1), so each file is renamed on download.
#
# The 9 models below are exactly those in BENCHMARK_CONFIGS — the SLURM dispatcher
# that submits the upstream benchmark jobs.
#
# Usage:
#   scripts/download_jani_benchmarks.sh [DEST_DIR]
# DEST_DIR defaults to <repo-root>/mdp_models. Idempotent: existing, non-empty
# targets are skipped. Re-run safely.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$REPO_ROOT/mdp_models}"
BASE_URL="https://raw.githubusercontent.com/ahartmanns/qcomp/master/benchmarks/mdp"

# "qcomp-relative-source-path  local-target-filename"
MODELS=(
  "consensus/consensus.2.jani                 consensus.2.v1.jani"
  "csma/csma.2-2.jani                         csma.2-2.v1.jani"
  "firewire_abst/firewire_abst.jani           firewire_abst.v1.jani"
  "ij/ij.3.jani                               ij.3.v1.jani"
  "ij/ij.10.jani                              ij.10.v1.jani"
  "pacman/pacman.jani                         pacman.v2.jani"
  "philosophers-mdp/philosophers-mdp.3.jani   philosophers-mdp.3.v1.jani"
  "rabin/rabin.3.jani                         rabin.3.v1.jani"
  "zeroconf/zeroconf.jani                     zeroconf.v1.jani"
)

mkdir -p "$DEST"

for entry in "${MODELS[@]}"; do
  # shellcheck disable=SC2086
  set -- $entry
  src="$1"; dst="$2"
  out="$DEST/$dst"
  if [[ -s "$out" ]]; then
    echo "skip  $dst (exists)"
    continue
  fi
  echo "fetch $src -> $dst"
  curl -fsSL "$BASE_URL/$src" -o "$out.tmp"
  # Validate it actually parsed-down to JSON (a 404 or HTML body would fail here).
  python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$out.tmp"
  mv "$out.tmp" "$out"
done

# Four QVBS instance files leave constants OPEN (no value), so the upstream converter
# (which resolves constant references from the file) hits None and crashes. QVBS
# records the intended values in each model's index.json; we pin each to the
# *smallest* documented instance — the only one tractable for an explicit-state
# converter (pacman's larger instances are 38-79M states) and thus the set the paper
# ran. State counts these reproduce: consensus.2=272, firewire_abst=611,
# pacman=498, zeroconf=670. Done in-place so re-running stays idempotent.
python3 - "$DEST" <<'PYEOF'
import json, sys
from pathlib import Path

dest = Path(sys.argv[1])
PINS = {
    "consensus.2.v1.jani": {"K": 2},
    "firewire_abst.v1.jani": {"delay": 3},
    "pacman.v2.jani": {"MAXSTEPS": 5},
    "zeroconf.v1.jani": {"reset": True, "N": 20, "K": 2},
}
for fname, values in PINS.items():
    path = dest / fname
    if not path.exists():
        continue
    data = json.loads(path.read_text())
    changed = False
    for const in data.get("constants", []):
        name = const.get("name")
        if name in values and const.get("value") != values[name]:
            const["value"] = values[name]
            changed = True
    if changed:
        path.write_text(json.dumps(data, indent=2))
        print(f"pin   {fname}: " + ", ".join(f"{k}={v}" for k, v in values.items()))
PYEOF

# The upstream env/ code reads ./mdp_models relative to env/. Point it at the same
# single copy via a symlink (gitignored, never committed).
ENV_LINK="$(dirname "$DEST")/env/mdp_models"
if [[ -d "$(dirname "$ENV_LINK")" && ! -e "$ENV_LINK" ]]; then
  ln -s "../$(basename "$DEST")" "$ENV_LINK"
  echo "link  $ENV_LINK -> ../$(basename "$DEST")"
fi

echo
echo "Done. $DEST now contains:"
ls -1 "$DEST" | grep -E '\.jani$' || true
