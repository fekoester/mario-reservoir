# reservoir_v1: frozen reservoir + ridge readout, taught by a look-ahead teacher

The first agent: a random, untrained recurrent network (an echo state network of 3000 neurons)
watches a tile grid read from the game's RAM. Only a linear readout on top of it is trained, by
ridge regression on the labels of a teacher that plans with emulator save-states. No reward and
no backpropagation. It finishes **Yoshi's Island 2** on its own.

Built on 2026-11-20 as part of [EchoMario](https://github.com/fekoester/EchoMario) (commit
`bec6645`, branch `v0.4-real-mario`). The code here is that code with the toy-platformer and PPO
parts removed. The saved readouts reproduce the original results exactly (checked: `play.py` gives
the same per-level numbers as `weights/*/results.json`).

## How it works

**Input (1604 numbers, 30 times a second).** `SMWEnv` (`src/mario_reservoir/smw/env.py`) reads RAM
after every step (2 frames):
- a 16 × 20 grid of 16-pixel tiles around Mario (feet at row 10, column 4), one-hot over 5
  channels: solid, platform (stand on, jump through), coin, enemy, item. Tiles come from the
  level's Map16 table, sprites from the 12 sprite slots;
- 4 scalars: horizontal speed, vertical speed, on ground, powered up.

The `rescue_tall` run uses a 22 × 24 grid (12 rows above the feet, 6 columns behind; 2644 inputs).

**Reservoir.** 3000 leaky tanh neurons, 1 % recurrent connectivity, spectral radius 0.9. Each
neuron sees one random 5 × 5 patch of the grid (like a random convolution filter) plus the
scalars. Leak rates are spread log-uniformly over 0.05–1, so some neurons react within a frame and
others remember the last second or so. Seed 0; nothing in it is trained.

**Teacher.** `SMWPlanner` (`src/mario_reservoir/smw/teacher.py`) saves the emulator state, tries 6
first actions for 4 steps, then 5 continuation macros for 30 steps (run, hop, long jump,
wait-then-hop, run-up), and scores each first action by its best continuation: pixels of progress,
−2000 for dying, −300 for losing a power-up, +3000 for the goal. A plan that ends falling with no
ground below counts as death. It costs about 1600 emulated frames per decision.

**Readout.** 8 button combinations (idle, right, right+run, jump, right+jump, right+run+jump, left,
left+jump). Targets are "q" scores: 1 for the teacher's best action, falling to 0 for actions 32
pixels worse or deadly. Moments where the choice matters (some action is deadly) get up to 5×
weight. Ridge regression, alpha
chosen per round from {0.01, 0.1, 1} by closed-loop progress on the training levels.

**DAgger.** Round 0 the teacher plays; in later rounds the student drives (teacher share halves each
round) and the teacher labels every 4th step. The student decides every 4 steps and holds the
choice, like the teacher (SMW's jump height depends on how long B is held).

**Rescues** (`--rescues N`). When the student dies in a labelled episode, rewind 2 s (emulator and
reservoir state), let the teacher drive 80 steps, then hand back. Without this the student dies
early and each round only adds labels from the first tenth of every level.

## Saved runs (`weights/`)

7 training levels (Yoshi's Island 1, 2, 4, Donut Plains 1, 4, 5, Forest of Illusion 1) and
7 held-out levels (Forest 3, 5, Vanilla Dome 3, 5, Chocolate Island 2, Bridges 2, Yoshi's Island 3).
`readout.npy` is the round with the best training progress; `train.log` is the original log.

| run | what | rounds | labels | trained levels | held-out levels | finished |
|---|---|---:|---:|---:|---:|---|
| `focus` | plain DAgger | 3 | 2.6k | 0.275 | 0.090 | Yoshi's Island 2 |
| `rescue` | DAgger + rescues | 8 | 16k | 0.400 | 0.085 | Yoshi's Island 2 |
| `rescue_tall` | DAgger + rescues, 22 × 24 view | 8 | 16k | **0.481** | 0.093 | Yoshi's Island 2 |
| bunny-hop | constant run + jump | – | – | 0.35 | 0.12 | Yoshi's Island 2 |
| hold right + run | constant | – | – | 0.09 | 0.08 | none |
| teacher | look-ahead planner | – | – | ~0.80 | – | 4 of 7 trained |

Numbers are mean progress (fraction of the level). Per level, `rescue_tall`: Yoshi's Island 1 0.43,
Yoshi's Island 2 finished, Donut Plains 1 0.60, Forest 1 0.30, Donut Plains 5 0.31,
Yoshi's Island 4 0.61, Donut Plains 4 0.17.

What this says:
- The reservoir plays the real game from RAM tiles with only a linear readout trained. It runs,
  times jumps over gaps and enemies, and finishes Yoshi's Island 2.
- With the taller view it beats bunny-hopping on the levels it was trained on (0.48 vs 0.35).
  In a high jump Mario leaves the 16-row window and the reservoir loses sight of where it lands.
- It does not transfer: on unseen levels it stays at ~0.09, below bunny-hopping. It learns these
  levels, not yet the game. (Later EchoMario work traced this to too few levels and noisy teacher
  labels.)
- The teacher is the other limit: its 1-second look-ahead fails on moving platforms and walls of
  turn blocks, and finishes only 4 of the 7 training levels.

## Commands

From the repository root, with the venv active and the ROM imported (see the main README):

```bash
python agents/reservoir_v1/play.py --run agents/reservoir_v1/weights/rescue_tall --levels YoshiIsland2
python agents/reservoir_v1/play.py --run agents/reservoir_v1/weights/rescue_tall --workers 4   # all 14 levels
python agents/reservoir_v1/video.py --run agents/reservoir_v1/weights/rescue_tall --level YoshiIsland2 \
    --out outputs/student_YoshiIsland2.mp4
python agents/reservoir_v1/video.py --teacher --level YoshiIsland2 --out outputs/teacher_YoshiIsland2.mp4
./agents/reservoir_v1/reproduce.sh rescue_tall      # retrain (uses all CPU threads)
python agents/reservoir_v1/baselines.py 4            # constant-action floors (13/6 level split)
```

The video shows the game next to the tile grid the reservoir reads, all 3000 neurons as a heat map,
a 5-second trace of the 48 neurons with the largest readout weights, and the readout's score for
each button combination. Rendered videos go to `outputs/`, which git ignores. The original
renders from 2026-11-20 are attached to the
[v0.1.0 release](https://github.com/fekoester/mario-reservoir/releases/tag/v0.1.0):
`reservoir_v1_YoshiIsland2.mp4` (`focus` readout, 1051 steps, finished) and
`reservoir_v1_YoshiIsland2_rescue.mp4` (`rescue` readout, 926 steps, finished). Both match
`play.py` step for step.

`train.py` options worth knowing: `--grid rows,cols,rows_above,cols_behind`, `--rescues N`,
`--size` (neurons), `--seed` (reservoir), `--mode input` (readout on the raw grid, no reservoir),
`--plan-every`, `--q-clip`, `--critical-weight`.

Resources: one emulator per process (stable-retro allows only one), about 2 GB RAM for a training
run. See *Speed* in the main README for the fast core and the parallel look-ahead.
The teacher manages about 2 game steps per second per core; the student alone runs much faster.
