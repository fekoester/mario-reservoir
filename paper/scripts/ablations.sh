#!/bin/bash
# Fair comparison for the paper: what does the reservoir contribute? All runs use the best setup
# (DAgger + rescues, 22x24 view, 8 rounds) and identical data protocols; only the feature map or the
# sample weighting changes. Reference: weights/rescue_tall + weights/seeds/rescue_tall_s1..4.
#   input    readout on the observation itself (no reservoir; seed-independent, one run)
#   norec    reservoir without recurrent connections (spectral radius 0): leaky integration only
#   nomem    no recurrence and leak 1: a random nonlinear feature map without memory
#   homleak  recurrent reservoir with one leak rate (0.5) instead of the spread 0.05..1
#   weighted the proposed reservoir with the intended sample weighting (spread over tried actions)
# One run at a time, low CPU priority; ~13 min per run on a 16-thread desktop.
set -e
cd "$(dirname "$0")/../.."
mkdir -p runs/ablations
TRAIN=YoshiIsland1,YoshiIsland2,DonutPlains1,Forest1,DonutPlains5,YoshiIsland4,DonutPlains4
TEST=Forest5,VanillaDome3,VanillaDome5,ChocolateIsland2,Bridges2,Forest3,YoshiIsland3
job() {  # name seed
  local n=$1 s=$2 extra=""
  case $n in
    input) extra="--mode input" ;;
    norec) extra="--spectral-radius 0" ;;
    nomem) extra="--spectral-radius 0 --leak 1" ;;
    homleak) extra="--leak 0.5" ;;
    weighted) extra="--critical-over tried" ;;
  esac
  local out=runs/ablations/${n}_s$s
  [ -f "$out/readout_iter7.npy" ] && { echo "skip $out"; return; }
  OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore nice -n 10 env -u HSA_OVERRIDE_GFX_VERSION .venv/bin/python \
    agents/reservoir_v1/train.py --out "$out" --seed "$s" --iters 8 --alphas 1e-2,1e-1,1 --rescues 8 \
    --grid 22,24,12,6 $extra --train-levels "$TRAIN" --test-levels "$TEST" > "$out.log" 2>&1
  echo "done $out $(tail -1 "$out.log")"
}
export -f job
export TRAIN TEST
{ echo "input 0"; for s in 0 1 2 3 4; do for n in norec nomem homleak weighted; do echo "$n $s"; done; done; } \
  > runs/ablations/queue.txt
xargs -P 1 -L 1 bash -c 'job "$0" "$1"' < runs/ablations/queue.txt
echo "ALL ABLATIONS DONE"
