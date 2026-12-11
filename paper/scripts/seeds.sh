#!/bin/bash
# Reservoir realizations for the training figure: the three DAgger variants with reservoir seeds 1-4
# (seed 0 = the saved runs). One run at a time (each run uses every CPU thread for the teacher's
# look-ahead), at low CPU priority. ~2 GB RAM; a few hours in total on a 16-thread desktop with the
# fast core (scripts/build_snes_core.sh).
#   ./paper/scripts/seeds.sh            # results in runs/seeds/<variant>_s<seed>/
set -e
cd "$(dirname "$0")/../.."
mkdir -p runs/seeds
TRAIN=YoshiIsland1,YoshiIsland2,DonutPlains1,Forest1,DonutPlains5,YoshiIsland4,DonutPlains4
TEST=Forest5,VanillaDome3,VanillaDome5,ChocolateIsland2,Bridges2,Forest3,YoshiIsland3
job() {  # variant seed
  local v=$1 s=$2 extra=""
  case $v in
    dagger) extra="" ;;
    rescue) extra="--rescues 8" ;;
    rescue_tall) extra="--rescues 8 --grid 22,24,12,6" ;;
  esac
  local out=runs/seeds/${v}_s$s
  [ -f "$out/readout_iter7.npy" ] && { echo "skip $out"; return; }
  OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore nice -n 10 env -u HSA_OVERRIDE_GFX_VERSION .venv/bin/python \
    agents/reservoir_v1/train.py --out "$out" --seed "$s" --iters 8 --alphas 1e-2,1e-1,1 \
    $extra --train-levels "$TRAIN" --test-levels "$TEST" > "$out.log" 2>&1
  echo "done $out $(tail -1 "$out.log")"
}
export -f job
export TRAIN TEST
for s in 1 2 3 4; do echo "dagger $s"; done > runs/seeds/queue.txt
for s in 1 2 3 4; do echo "rescue $s"; echo "rescue_tall $s"; done >> runs/seeds/queue.txt
xargs -P 1 -L 1 bash -c 'job "$0" "$1"' < runs/seeds/queue.txt
echo "ALL SEEDS DONE"
