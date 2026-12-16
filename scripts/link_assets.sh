#!/usr/bin/env bash
# Link RoboLab's standard assets (robots, fixtures, materials, backgrounds, object libraries) into
# robolab/assets. The ChromaBind scenes and the digit blocks (assets/scenes, assets/objects/numblock)
# ship with this repository and are left untouched.
#
#   scripts/link_assets.sh /path/to/RoboLab/assets
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$(cd "${1:?path to an upstream RoboLab assets directory}" && pwd)
DST="$ROOT/robolab/assets"
for d in robots fixtures materials backgrounds; do
  [ -e "$SRC/$d" ] || { echo "missing $SRC/$d"; exit 1; }
  ln -sfn "$SRC/$d" "$DST/$d"
done
for o in "$SRC"/objects/*; do
  n=$(basename "$o"); [ "$n" = numblock ] && continue
  ln -sfn "$o" "$DST/objects/$n"
done
echo "linked RoboLab assets from $SRC"
