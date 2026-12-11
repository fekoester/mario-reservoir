#!/bin/bash
# Optional, ~2x faster emulation for training: builds stable-retro's snes9x core with
#  - a switch that skips drawing the picture and synthesizing audio when nobody looks or listens
#    (third_party/snes9x_render_switch.patch; the sound CPU still runs, so the game is unchanged),
#  - -O3 -march=native -flto, and
#  - profile-guided optimization (PGO) from a short play session, if the ROM is already imported,
# and installs it in ~/.cache/mario-reservoir/snes_core, where src/mario_reservoir/smw/env.py picks it
# up automatically. RAM, save-states and all results are identical to the stock core (tests/test_smw.py).
# Needs git, make and g++; takes a few minutes.
#   ./scripts/build_snes_core.sh                 # PGO=0 to skip the PGO step, PYTHON=... other interpreter
#   MARIO_RESERVOIR_SNES_CORE= python ...        # empty value: use the stock core
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$REPO/.venv/bin/python}"
VERSION="$("$PY" -c 'import importlib.metadata as m; print(m.version("stable-retro"))')"
DEST="${MARIO_RESERVOIR_SNES_CORE:-$HOME/.cache/mario-reservoir/snes_core}"
CORE_INFO="$("$PY" -c 'import stable_retro, os; print(os.path.join(os.path.dirname(stable_retro.__file__), "cores", "snes9x.json"))')"
OPT="${OPT:--O3 -march=native -flto}"
JOBS="${JOBS:-$(nproc)}"
# checked here, before cd-ing into the source tree (whose stable_retro package is not built)
ROM_OK="$("$PY" -c 'import stable_retro as r
try:
    print(int(r.data.get_romfile_path("SuperMarioWorld-Snes-v0", r.data.Integrations.ALL) is not None))
except FileNotFoundError:
    print(0)')"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
git -c advice.detachedHead=false clone -q --depth 1 --branch "v$VERSION" \
  https://github.com/Farama-Foundation/stable-retro.git "$WORK/stable-retro"
cd "$WORK/stable-retro"
git apply "$REPO/third_party/snes9x_render_switch.patch"
MK=cores/snes/libretro

build() {  # extra compiler/linker flags
  make -C $MK clean > /dev/null 2>&1 || true
  git checkout -q -- $MK/Makefile
  sed -i "s|^\(\s*\)CFLAGS += -O2 -DNDEBUG|\1CFLAGS += $OPT $1 -DNDEBUG|; s|^\(\s*\)CXXFLAGS += -O2 -DNDEBUG|\1CXXFLAGS += $OPT $1 -DNDEBUG|" $MK/Makefile
  make -C $MK -j"$JOBS" LDFLAGS="$OPT $1" > "$WORK/build.log" 2>&1 || { tail -20 "$WORK/build.log"; exit 1; }
}

if [ "${PGO:-1}" = 1 ] && [ "$ROM_OK" = 1 ]; then
  echo "building an instrumented core and collecting a profile (about a minute) ..."
  build "-fprofile-generate=$WORK/pgo -fprofile-update=single"
  mkdir -p "$WORK/core_gen"
  cp $MK/snes9x_libretro.so "$CORE_INFO" "$WORK/core_gen/"
  (cd "$REPO" && MARIO_RESERVOIR_SNES_CORE="$WORK/core_gen" OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore \
     "$PY" scripts/pgo_workload.py)
  build "-fprofile-use=$WORK/pgo -fprofile-correction -Wno-missing-profile"
  KIND="PGO"
else
  [ "$ROM_OK" = 1 ] || echo "ROM not imported yet: building without profile-guided optimization"
  build ""
  KIND="no PGO"
fi
mkdir -p "$DEST"
cp $MK/snes9x_libretro.so "$DEST/"
cp "$CORE_INFO" "$DEST/"
echo "installed $DEST/snes9x_libretro.so (stable-retro v$VERSION + render switch, $OPT, $KIND)"
