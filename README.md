# How precisely must a snooker break be struck? Code and data

The simulator, the data behind the six figures, and the exact strokes of the paper:

> A. Kantor, "How precisely must a snooker break be struck?" arXiv:2612.45297 (2026). https://arxiv.org/abs/2612.45297

Version 1.0. To cite this repository, see `CITATION.cff`.

```
pip install -r requirements.txt      # Python 3.13; tested on Windows 11 and Linux
python make_figures.py               # the six figures, from figure_data.npz (about 2 min the first time, while it compiles)
python replay_strokes.py             # replays the ten exact strokes at several time steps (about 2 min the first time)
```

| File | What it is |
|---|---|
| `realsim.py` | the simulator |
| `simtrace*.py` | the same simulator with recording, generated from `realsim.py`: `simtrace.py` is used by the pool search, `simtrace2.py` for paths and collision counts (Fig. 6), `simtrace3.py` and `simtrace4.py` by the growth and margin runs of `core_run.py` |
| `core_run.py` | the snooker break types, the human errors, and the pocket margins, growth and plain breaks of Sections IV to VI |
| `precision_run.py` | the precision curves and gains (Figs. 2 and 3b, Sections IV and V): 3,000 breaks for each of five strokes |
| `info_run.py`, `rare_src.py` | bits of the outcome (Section IV D), subset simulation (Section VI A) |
| `sens_extra.py`, `sens_run.py` | changed parameters (Section IV C): `sens_extra.py` for snooker, which uses `sens_run.py`; `sens_run.py` alone, with `GAME_MOD=pool_run`, for pool |
| `run_search.py`, `pool_run.py`, `pool_search.py` | search for exact strokes; the pool table and racks (Section VII) |
| `pt_init.py`, `pt_run.py` | the same breaks in pooltool 1.0.1 (Section IV B); needs `requirements_pooltool.txt` in its own environment |
| `figure_data.npz` | the numbers behind the figures; array names start with the figure (`fig2_front14_O`); `sec5_*` are the gain and the two aim windows of 200 breaks per stroke (Section V A) |
| `strokes.json` | the exact strokes in hexadecimal (Table VI, Section VII, supplement S11) |

In `figure_data.npz`, outcomes (`_B` unshifted, `_O` shifted) are bit masks: bit *i* is set if ball *i* is potted. Ball 0 is the cue ball, 1–6 are yellow, green, brown, blue, pink and black, and 7–21 are the reds from the apex. The paper counts object balls only, so remove the cue-ball bit before comparing: `(O & ~1) != (B & ~1)`. The `sec5_*_log10_window` values are the grid points of the scan at which the outcome first changes; Section V C uses the lower edge of the grid cell, 1/8 decade below.

Each run script takes a seed and explains its arguments at the top. For the snooker set of the paper, set the environment variable `REALSIM_PSET=sourced` (the sensitivity scripts set their own parameters and ignore it). The simulator resolves the aim to about 10⁻¹³ rad (Section III D), and an individual break also depends on the contact time step.

The figures and tables come from the last version of the simulator, in which every ball moves during a contact; Fig. 1 shows two earlier versions (Section III B). One known flaw is left in the pool table: a slot of about 0.03 mm at the side-pocket jaws, through which 2 of about 250,000 pool breaks lost a ball (supplement S10.4).

**Not included.** The raw runs and the scripts behind the tables; they are available from the author on reasonable request. The earlier idealized model and its proof are a separate work (arXiv:2607.12995).

License: MIT.
