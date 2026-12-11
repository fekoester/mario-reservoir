# Paper: Reservoir computing plays Super Mario World

`main.tex` (REVTeX 4.2, two-column), `references.bib` and `figures/` build the article:

```bash
cd paper && make            # main.pdf  (needs texlive-publishers for revtex4-2)
make arxiv                  # arxiv.tar.gz for submission
```

## Regenerating the data and figures

Every number and figure comes from the saved readouts in `agents/reservoir_v1/weights` and the
scripts in `paper/scripts`. With the ROM imported (see the main README):

```bash
python paper/scripts/collect.py baselines --workers 4   # constant-action baselines   (~1 min)
python paper/scripts/collect.py record --workers 4      # student episodes             (~2 min)
python paper/scripts/collect.py teacher --workers 5     # teacher alone, 14 levels     (~15 min)
python paper/scripts/figures.py                         # all figures -> paper/figures (~5 min)
```

`collect.py` writes `paper/data/` (game-derived recordings, not in git). The video frames in
`figures/` are cut from the original 2026-11-20 render of the focus run
(`reservoir_v1_YoshiIsland2.mp4` in release v0.1.0); point `VIDEO=` at it to cut them again.
