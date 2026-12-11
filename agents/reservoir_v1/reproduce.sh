#!/bin/bash
# Exact commands behind the three saved runs in weights/ (originally run on 2026-11-20 in
# EchoMario, commit bec6645). Each run uses every CPU thread and ~2 GB RAM; results do not depend on
# the number of workers or on the fast core (scripts/build_snes_core.sh).
#   ./agents/reservoir_v1/reproduce.sh focus|rescue|rescue_tall
# Results go to runs/<name>/ (ignored by git). Compare with weights/<name>/train.log.
set -e
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
TRAIN=YoshiIsland1,YoshiIsland2,DonutPlains1,Forest1,DonutPlains5,YoshiIsland4,DonutPlains4
TEST=Forest5,VanillaDome3,VanillaDome5,ChocolateIsland2,Bridges2,Forest3,YoshiIsland3
COMMON=(--alphas 1e-2,1e-1,1 --train-levels "$TRAIN" --test-levels "$TEST")
case "$1" in
  # plain DAgger, 3 rounds (the first student to finish Yoshi's Island 2)
  focus)       python agents/reservoir_v1/train.py --out runs/focus --iters 3 "${COMMON[@]}" ;;
  # DAgger with rescues: after a student death, rewind 2 s and let the teacher steer past it
  rescue)      python agents/reservoir_v1/train.py --out runs/rescue --iters 8 --rescues 8 "${COMMON[@]}" ;;
  # same with a taller and wider tile window (22 x 24, feet at row 12, column 6): the best run
  rescue_tall) python agents/reservoir_v1/train.py --out runs/rescue_tall --grid 22,24,12,6 --iters 8 --rescues 8 "${COMMON[@]}" ;;
  *) echo "usage: $0 focus|rescue|rescue_tall"; exit 1 ;;
esac
