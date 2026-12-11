# mario-reservoir

Agents that play **Super Mario World** (SNES, in the stable-retro emulator) using reservoir
computing: a fixed random recurrent network turns what Mario sees into a rich state, and only a
small readout on top is trained.

The first agent, [`agents/reservoir_v1`](agents/reservoir_v1/README.md), is a 3000-neuron echo
state network with a linear readout fitted by ridge regression to the labels of a look-ahead
teacher. It finishes **Yoshi's Island 2** on its own, without reward and without backpropagation.

<p align="center">
  <img src="docs/media/reservoir_v1_YoshiIsland2.gif" width="256" alt="The reservoir agent finishing Yoshi's Island 2">
</p>

**▶ [Full video (1280×720, 35 s)](https://github.com/fekoester/mario-reservoir/releases/download/v0.1.0/reservoir_v1_YoshiIsland2.mp4)**
of the run above: the game next to the tile grid the reservoir reads, all 3000 neurons, a trace of
the key neurons and the readout's score for each button combination. This is the first student
(the `focus` run, 3 DAgger rounds). The [release page](https://github.com/fekoester/mario-reservoir/releases/tag/v0.1.0)
also has the later `rescue` run on the same level.

| agent | idea | best result |
|---|---|---|
| [`reservoir_v1`](agents/reservoir_v1/README.md) | frozen ESN on a RAM tile grid + ridge readout, DAgger from a save-state planner | finishes Yoshi's Island 2 (every reservoir with rescues); 0.38 ± 0.06 mean progress on 7 trained levels over 5 reservoirs, best 0.48 (bunny-hop 0.35); ~0.10 on unseen levels |

**Paper:** [paper/main.pdf](paper/main.pdf), *Reservoir computing plays Super Mario World: a frozen
echo state network trained by imitating a save-state planner* (LaTeX source and the scripts that
make every figure are in [`paper/`](paper/README.md)).

Each agent lives in its own folder under `agents/` with its scripts, saved weights and write-up.
Shared code (game interface, teacher, reservoir, readout) is in `src/mario_reservoir/`.

## Install

Python 3.10+ on Linux (stable-retro also has macOS wheels).

```bash
git clone https://github.com/fekoester/mario-reservoir && cd mario-reservoir
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # numpy, scipy, gymnasium, stable-retro; opencv for videos
./scripts/build_snes_core.sh     # optional, recommended: ~2.7x faster emulator (git, make, g++)
```

## The game ROM (not included)

No ROM or save-state is in this repository, and none is downloaded. (The only game footage is
the preview GIF above and the videos attached to the release.) You need a dump of a Super Mario
World cartridge you own:

- the US release, headerless, SHA-1 `6b47bb75d16514b6a476aa0c73a683a2a4c18765`;
- a `.smc` dump with a 512-byte copier header can be stripped with
  `tail -c 524288 game.smc > smw.sfc`.

Import it once into stable-retro (it copies the ROM into the installed package, outside the repo):

```bash
python -m stable_retro.import /path/to/folder/with/the/sfc
pytest                             # the game tests are skipped while the ROM is missing
```

stable-retro ships save-states at the start of the levels; the agents start from those.

## Quick start

Let the saved agent play Yoshi's Island 2 (about a minute on one core):

```bash
python agents/reservoir_v1/play.py --run agents/reservoir_v1/weights/rescue_tall --levels YoshiIsland2
# YoshiIsland2       trained  progress 0.95  FINISHED        845 steps
```

Render the run as a video (game, tile grid, reservoir neurons, readout scores) to `outputs/`:

```bash
python agents/reservoir_v1/video.py --run agents/reservoir_v1/weights/rescue_tall \
    --level YoshiIsland2 --out outputs/student_YoshiIsland2.mp4
```

Retrain from scratch (about 2 GB RAM; uses every CPU thread, see *Speed* below):

```bash
./agents/reservoir_v1/reproduce.sh rescue_tall
python agents/reservoir_v1/play.py --run runs/rescue_tall --workers 4
```

The emulator and the reservoir are deterministic, so `play.py` on the saved readouts gives exactly
the numbers in `agents/reservoir_v1/weights/*/results.json`.

## Speed

Almost all of the training time is emulation: the teacher simulates about 1600 frames for every
decision it labels. The following make it fast; none of them changes a single result (the tests
check it, and a training run gives bit-identical readouts with and without them).

| | speed-up |
|---|---:|
| **fast core** (`scripts/build_snes_core.sh`): no drawing and no audio synthesis when nobody looks or listens, `-O3 -march=native -flto`, profile-guided optimization | 2.7x per emulated frame |
| continuations of the teacher's plans that start the same way are simulated once | 1.1x |
| **rollout pool**: the six candidate actions of a decision are scored in parallel processes shared by all levels | up to 6x per level, all cores busy |

Measured side by side on a 16-thread desktop: stock core 2.8 ms per step and 1.8 s per teacher
decision, fast core 1.0 ms and 0.67 s, fast core with six rollout processes about 0.15 s.

- **Fast core.** Build it once with `./scripts/build_snes_core.sh` (git, make, g++; a few minutes;
  import the ROM first so the profile-guided step can run). It is installed in
  `~/.cache/mario-reservoir/snes_core` and picked up automatically; videos still draw.
  `MARIO_RESERVOIR_SNES_CORE=` (empty) switches back to the stock core. The sound CPU keeps running:
  skipping it would be another 1.7x, but the game talks to it, and its RAM changes.
- **Rollout pool.** `train.py` plays all levels of a round at once and sends the teacher's
  look-ahead to a shared pool of processes (`--rollout-procs`, default: one per CPU thread).
- **Reservoir.** One step is a sparse matrix-vector product (1 % recurrent connectivity, ~10 %
  non-zero inputs), about 0.1 ms. The weights are built once and shared with all worker processes.

## Layout

```text
src/mario_reservoir/
  smw/env.py        Super Mario World as a gymnasium env: RAM -> tile grid + scalars (observation v1)
  smw/teacher.py    look-ahead teacher that plans with emulator save-states
  smw/rollouts.py   process pool that runs the teacher's look-ahead in parallel
  reservoir.py      frozen echo state network (local input patches, multi-timescale leaks)
  readout.py        reservoir features, q targets, ridge accumulator
agents/reservoir_v1/
  train.py          DAgger + ridge training (with optional rescues)
  play.py           evaluate a saved readout on levels
  video.py          explanatory video of the student or the teacher
  baselines.py      constant-action floors (hold right, bunny-hop)
  reproduce.sh      exact commands of the saved runs
  weights/          readouts, results and logs of the three runs
tests/              reservoir checks (no ROM needed) and game tests (need the ROM)
scripts/            build_snes_core.sh (optional fast emulator core)
third_party/        the patch for that core
paper/              the article, its figures and the scripts that make them
```

## Plans

More agents will be added in their own folders, e.g. the imitation transformer and object world
model work from EchoMario, and a new reservoir agent that uses what was learned since (richer
object input, more levels, better teacher labels).

## Origin

This code comes from [EchoMario](https://github.com/fekoester/EchoMario), which started as a
frozen-reservoir PPO study on a toy platformer and moved on to the real game. `reservoir_v1` is
the state of EchoMario commit `bec6645` (2026-11-20), cut down to what this agent needs.
