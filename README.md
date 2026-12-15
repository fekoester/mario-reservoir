# mario-reservoir

**A frozen random recurrent network (echo state network) with a ridge-regression readout finishes a Super Mario World level: no reward, no backpropagation.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![arXiv](https://img.shields.io/badge/arXiv-2612.21265-b31b1b.svg)](https://arxiv.org/abs/2612.21265)
[![Emulator: stable-retro](https://img.shields.io/badge/emulator-stable--retro-6f42c1.svg)](https://github.com/Farama-Foundation/stable-retro)
[![Release v0.1.0](https://img.shields.io/badge/release-v0.1.0-green.svg)](https://github.com/fekoester/mario-reservoir/releases/tag/v0.1.0)

<p align="center">
  <a href="https://github.com/fekoester/mario-reservoir/releases/download/v0.1.0/reservoir_v1_YoshiIsland2.mp4">
    <img src="paper/figures/frame_yi2_finish_full.png" width="760" alt="The reservoir agent finishing Yoshi's Island 2, with its tile-grid input, 3000 reservoir neurons, key-neuron traces and readout scores">
  </a>
  <br>
  <em>Last frame of the agent's run through Yoshi's Island 2: the game, the tile grid the reservoir reads from RAM,
  all 3000 neurons, the 48 neurons with the largest readout weights, and the readout's score for each button
  combination. Click for the full video.</em>
</p>

Agents that play **Super Mario World** (SNES, in the stable-retro emulator) using reservoir
computing: a fixed random recurrent network turns what Mario sees into a rich state, and only a
small readout on top is trained.

Reservoir computing keeps the recurrent network frozen and fits only a
linear readout, in closed form. It is fast to train, works with physical systems as the reservoir,
and has mostly been studied on time-series prediction. Here it has to control an agent in a real,
fast game where one wrong jump ends the episode, learning only from the labels of a planning
teacher: no reinforcement-learning reward, no backpropagation.

The first agent, [`agents/reservoir_v1`](agents/reservoir_v1/README.md), is a 3000-neuron echo
state network with a linear readout fitted by ridge regression to the labels of a look-ahead
teacher. It finishes **Yoshi's Island 2** on its own, without reward and without backpropagation.

https://github.com/user-attachments/assets/e27a4f4f-7a28-453b-abd4-33731f31c3c4

The reservoir agent finishing Yoshi's Island 2: the game next to the tile grid the reservoir reads,
all 3000 neurons, a trace of the key neurons and the readout's score for each button combination
(1280×720, 37 s; [download](https://github.com/fekoester/mario-reservoir/releases/download/v0.1.0/reservoir_v1_YoshiIsland2.mp4)).
This is the first student (the `focus` run, 3 DAgger rounds). The
[release page](https://github.com/fekoester/mario-reservoir/releases/tag/v0.1.0) also has the later
`rescue` run on the same level.

| agent | idea | best result |
|---|---|---|
| [`reservoir_v1`](agents/reservoir_v1/README.md) | frozen ESN on a RAM tile grid + ridge readout, DAgger from a save-state planner | finishes Yoshi's Island 2 (every reservoir with rescues); 0.38 ± 0.06 mean progress on 7 trained levels over 5 reservoirs, best 0.48 (bunny-hop 0.35); ~0.10 on unseen levels |

**Paper:** [arXiv:2612.21265](https://arxiv.org/abs/2612.21265), *Reservoir computing plays Super Mario World: a frozen
echo state network trained by imitating a save-state planner* (PDF also at [paper/main.pdf](paper/main.pdf); LaTeX source and the scripts that
make every figure are in [`paper/`](paper/README.md)).

## Main findings

- The frozen reservoir with a linear readout learns to play: it runs, times jumps over gaps and
  enemies, and finishes Yoshi's Island 2, with every one of five random reservoirs trained with
  rescues.
- On the seven training levels the best variant reaches 0.38 ± 0.06 of a level (best reservoir
  0.48), on par with a surprisingly strong bunny-hopping baseline (0.35). Per level it beats
  bunny-hopping on five of seven.
- Rewinding after the student's deaths ("rescues") gives three times more labels but only a small
  gain; a taller view helps more. The random reservoir matters as much as the training variant.
- A fair comparison of feature maps suggests the reservoir's benefit, if any, is its fading memory,
  not its recurrent connections (0.36-0.38 with memory, 0.32 without; not significant with five
  reservoirs).
- Nothing transfers to unseen levels (~0.10), and from slightly shifted starts every policy,
  bunny-hopping included, loses progress.

<p align="center">
  <img src="docs/media/fig_levels.png" width="800" alt="Progress per level for the three students, the teacher and the bunny-hop baseline">
  <br>
  <em>Progress per level for the three students: mean over five random reservoirs (best round of each),
  error bars ± one standard deviation, dots the single reservoirs. Gray: the bunny-hop baseline; black ticks:
  the look-ahead teacher playing alone. Left: the seven training levels; right: seven held-out levels.
  From the paper.</em>
</p>

<p align="center">
  <img src="docs/media/fig_training.png" width="800" alt="Progress against teacher labels for three DAgger variants, and a comparison of feature maps">
  <br>
  <em>(a) Progress on the training levels against the number of teacher labels, for plain DAgger, DAgger with
  rescues, and rescues with a taller 22×24 view (means over five reservoirs, dashed: held-out levels).
  (b) Fair comparison of feature maps, grouped by whether the features carry a memory of past inputs.
  From the paper.</em>
</p>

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
the preview video and frame above, the paper's figures and the videos attached to the release.) You need a dump of a Super Mario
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
  weights/          readouts, results and logs: the original runs, seeds/ (5 reservoirs per
                    variant) and ablations/ (the comparison of feature maps)
tests/              reservoir checks (no ROM needed) and game tests (need the ROM)
scripts/            build_snes_core.sh (optional fast emulator core)
third_party/        the patch for that core
paper/              the article, its figures and the scripts that make them
```

## Plans

More agents will be added in their own folders, e.g. the imitation transformer and object world
model work from EchoMario, and a new reservoir agent that uses what was learned since (richer
object input, more levels, better teacher labels).

## Citing

If you use this code or the results, please cite the paper
([arXiv:2612.21265](https://arxiv.org/abs/2612.21265)); for the code alone, the repository. GitHub shows a "Cite this repository" button from [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{koester2026mario,
  author        = {K{\"o}ster, Felix},
  title         = {Reservoir computing plays {S}uper {M}ario {W}orld: a frozen echo state network
                   trained by imitating a save-state planner},
  year          = {2026},
  eprint        = {2612.21265},
  archivePrefix = {arXiv},
  primaryClass  = {cs.NE},
  url           = {https://arxiv.org/abs/2612.21265}
}
```

## License

MIT (see [`LICENSE`](LICENSE)), except [`third_party/snes9x_render_switch.patch`](third_party/README.md),
which modifies snes9x and falls under the snes9x license (non-commercial). Super Mario World is a
trademark of Nintendo; this project is not affiliated with Nintendo, and no ROM or game data is
included.

## Related projects

- [EchoMario](https://github.com/fekoester/EchoMario): where this started: frozen-reservoir PPO and imitation on an original procedural platformer.
- [AERes](https://github.com/fekoester/AERes): attention-enhanced reservoir computing library ([arXiv:2312.16503](https://arxiv.org/abs/2312.16503)).
- [MC_calc](https://github.com/fekoester/MC_calc): nonlinear memory capacity of a reservoir from its recorded states.
- [Shakespeare_Res](https://github.com/fekoester/Shakespeare_Res): reservoirs vs attention-enhanced reservoirs vs Transformers as character-level language models.

## Origin

This code comes from [EchoMario](https://github.com/fekoester/EchoMario), which started as a
frozen-reservoir PPO study on a toy platformer and moved on to the real game. `reservoir_v1` is
the state of EchoMario commit `bec6645` (2026-11-20), cut down to what this agent needs.
