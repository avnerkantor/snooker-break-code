r"""pt_init.py N SEED OUT [CFG] -- initial states of the sensitivity breaks (CFG, default front14), for running the same
breaks in pooltool. States: [break, k, ball, 13]; k = 0 unshifted, 1..4 aim shifts GDEL, 5.. aim replays (EPS x NR,
same draws as sens_run). Game module from GAME_MOD (core_run = snooker, default; pool_run = pool)."""
import importlib, os, sys
import numpy as np
import sens_run as SR

C = importlib.import_module(os.environ.get("GAME_MOD", "core_run"))
N, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cfg = np.array(C.CFGS[sys.argv[4] if len(sys.argv) > 4 else "front14"]); P = C.make_P()
nb = C.NB(cfg) if hasattr(C, "NB") else 22; nz = C.NZ(cfg) if hasattr(C, "NZ") else 36
rng = np.random.default_rng(seed); arng = np.random.default_rng(seed + 7777)
nk = 1 + len(C.GDEL) + len(SR.EPS) * SR.NR
ST = np.zeros((N, nk, nb, 13)); SHIFT = np.zeros((N, nk)); S = np.zeros((nb, 13)); sh = np.zeros(6)
for b in range(N):
    z = rng.standard_normal(nz); u = arng.uniform(-1, 1, (len(SR.EPS), SR.NR))
    shifts = [0.0] + list(C.GDEL) + [u[e, r] * SR.EPS[e] for e in range(len(SR.EPS)) for r in range(SR.NR)]
    for k, d in enumerate(shifts):
        sh[:] = 0; sh[2] = d; C.setup(z, sh, S, P, cfg); ST[b, k] = S; SHIFT[b, k] = d
np.savez_compressed(out, ST=ST, SHIFT=SHIFT, EPS=SR.EPS, NR=SR.NR, DEL=C.GDEL, TG=C.TG, P=P)
print("saved", ST.shape)
