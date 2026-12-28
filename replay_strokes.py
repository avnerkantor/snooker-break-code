"""replay_strokes.py -- replay the exact strokes of Table VI and Section VII from their hexadecimal numbers (strokes.json).
Prints the balls potted at the contact time steps of the paper (human breaks 8, 4, 2, 1 x 1e-7 s, H5 to H8 also finer;
searched strokes 4, 2, 1, 0.5 x 1e-7 s) and compares them with the paper.
Run:  python replay_strokes.py      (about a minute, first run compiles)"""
import json, os, sys
os.environ["REALSIM_PSET"] = "sourced"; os.environ.pop("REALSIM_EC", None); os.environ["POOL_TABLE"] = "wpa"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
FOUR = (4e-7, 2e-7, 1e-7, 5e-8); NINE = (8e-7, 4e-7, 3e-7, 2e-7, 1e-7, 7e-8, 5e-8, 2.5e-8, 1.25e-8)
DT = {"H1": (8e-7, 4e-7, 2e-7, 1e-7), "H5": (8e-7, 4e-7, 3e-7, 2e-7, 1e-7, 7e-8, 5e-8, 2.5e-8), "H6": (8e-7, 4e-7, 2e-7, 1e-7, 5e-8), "H7": NINE, "H8": NINE, "S4": FOUR, "P5": FOUR, "P7": FOUR}   # the steps used in the paper
DT["H2"] = DT["H3"] = DT["H1"]
SN = ["cue", "yellow", "green", "brown", "blue", "pink", "black"] + [f"red {k}" for k in range(1, 16)]
PAPER = {"H1": "red 2", "H2": "red 2, red 11", "H3": "red 2, red 11, red 12", "H5": "red 2, red 7, red 12, red 13, red 14", "H6": "black, red 4, red 7, red 11, red 12, red 13",
         "H7": "black, red 1, red 5, red 6, red 7, red 12, red 14", "H8": "black, red 1, red 4, red 5, red 6, red 7, red 12, red 14",
         "S4": "red 1, red 6, red 11, red 15", "P5": "1, 2, 3, 4, 6", "P7": "1, 3, 4, 6, 7, 14, 15"}

STROKES = json.load(open(os.path.join(HERE, "strokes.json")))
def numbers(name): return np.array([float.fromhex(h) for h in STROKES[name]])

def human(name):
    import realsim as RS, core_run as CR
    z = numbers(name); cfg = np.array(CR.CFGS["front14"]); LN, AR, PK = RS.snooker_table()
    for dt in DT[name]:
        m = CR.run_plain(z, np.zeros(6), RS.params(R=CR.R, solver=1, dt=dt), LN, AR, PK, cfg)
        yield dt, [SN[i] for i in range(22) if m >> i & 1]

def searched(name):
    p = numbers(name)
    if name[0] == "S":
        import realsim as RS, run_search as M
        T = RS.snooker_table(); n = 22; mk = lambda dt: RS.params(dt=dt, solver=1, **M.PRM); extra = (); lab = SN
    else:
        os.environ["POOL_RACK"] = {"P5": "9", "P7": "15"}[name]; sys.modules.pop("pool_search", None)
        import pool_search as M
        T = M.table(); n = M.NB; mk = M.mkP; extra = (M.RP,); lab = ["cue"] + [str(k) for k in range(1, n)]
    S = np.zeros((n, 13)); pot = np.zeros(n, np.int64); st = np.zeros(4)
    for dt in DT[name]:
        M.evalp(p, 0.0, mk(dt), *T, S, pot, st, *extra); yield dt, [lab[i] for i in range(n) if pot[i] > 0]

bad = 0
for name, want in PAPER.items():
    got = [", ".join(b) for _, b in (human if name[0] == "H" else searched)(name)]
    ok = all(g == want for g in got); bad += not ok
    print(f"{name}: {got[0]} | same at all time steps: {len(set(got)) == 1} | as in the paper: {ok}", flush=True)
sys.exit(bad)
