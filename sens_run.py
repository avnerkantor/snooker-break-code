r"""
sens_run.py VARIANT N SEED OUT [CFG] -- sensitivity of the core results to the physical parameters (front stroke, 14 m/s).

For each break: one unshifted run and four aim-shifted runs on the time grid (error growth per collision, settling),
then 8 aim replays at each precision in EPS (changed-outcome fraction, local exponent).
The same seed gives the same breaks in every variant (common random numbers).
"""
import importlib, os, sys, time
import numpy as np
import realsim as RS
os.environ.pop("REALSIM_PSET", None)   # with it, realsim.params would overwrite the changed parameters
C = importlib.import_module(os.environ.get("GAME_MOD", "core_run"))   # core_run = snooker (default), pool_run = pool

EC = float(os.environ.get("REALSIM_EC", "1.04"))   # cushion restitution of the src_* variants; 0.85 before 2026-12-16 (2026-12-18)
VARIANTS = {   # name: (params keyword changes, scale on ball-ball friction, contact damping alpha)
    "base": ({}, 1.0, None),
    "mus_lo": ({"mus": 0.15}, 1.0, None), "mus_hi": ({"mus": 0.25}, 1.0, None),          # ball-cloth sliding friction
    "mur_lo": ({"mur": 0.005}, 1.0, None), "mur_hi": ({"mur": 0.02}, 1.0, None),         # rolling resistance
    "eb_lo": ({"e_b": 0.90}, 1.0, None), "eb_hi": ({"e_b": 0.98}, 1.0, None),            # ball-ball restitution
    "fb_lo": ({}, 0.5, None), "fb_hi": ({}, 2.0, None),                                  # ball-ball friction x0.5, x2
    "ec_lo": ({"e_c": 0.75}, 1.0, None), "ec_hi": ({"e_c": 0.92}, 1.0, None),            # cushion restitution
    "E_lo": ({"E": 2.92e9}, 1.0, None), "E_hi": ({"E": 1.168e10}, 1.0, None),            # contact stiffness x0.5, x2
    "damp_lo": ({}, 1.0, 0.0), "damp_hi": ({}, 1.0, 0.02),                               # contact damping
    # literature-sourced nominal (Mathavan et al. 2009, 2010, 2014): sliding 0.212, rolling 0.0128, cushion friction 0.14,
    # mass 0.1406 kg, contact damping giving ball-ball restitution 0.93 at 2 m/s
    "sourced": ({"mus": 0.212, "mur": 0.0128, "f_c": 0.14, "m": 0.1406}, 1.0, 0.035),
    # 2026-12-11 tests on the sourced set: ball-ball restitution 0.89 at all speeds (Tsuji damping, Mathavan et al. 2014)
    # and table resistance to sidespin 22 rad/s^2 (Mathavan et al. 2014) instead of 10.9
    # 2026-12-16: src_tsuji, src_spin22, src_both with cushion restitution 1.04 (before 0.85; backup_before_ec104_20261216)
    "src_tsuji": ({"mus": 0.212, "mur": 0.0128, "f_c": 0.14, "m": 0.1406, "e_c": EC}, 1.0, -6.7e-7),
    "src_spin22": ({"mus": 0.212, "mur": 0.0128, "f_c": 0.14, "m": 0.1406, "spin_decay": 22.0, "e_c": EC}, 1.0, 0.035),
    "src_both": ({"mus": 0.212, "mur": 0.0128, "f_c": 0.14, "m": 0.1406, "spin_decay": 22.0, "e_c": EC}, 1.0, -6.7e-7),
}
EPS = 10.0 ** -np.array([2.0, 4.0, 6.0, 8.0, 10.0])
NR = 8


def make_params(name):
    kw, fs, al = VARIANTS[name]
    P = RS.params(R=C.R, solver=1, dt=4e-7, **kw)
    P[4] *= fs; P[5] *= fs
    if al is not None: P[16] = al
    return P


def main():
    name, N, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    cfg = np.array(C.CFGS[sys.argv[5] if len(sys.argv) > 5 else "front14"])
    if hasattr(C, "variant"):   # pool: variants and table from the game module
        P, cfg = C.variant(name, cfg); LN, AR, PK = C.table()
    else:
        P = make_params(name); LN, AR, PK = RS.snooker_table()
    nb = C.NB(cfg) if hasattr(C, "NB") else 22; nz = C.NZ(cfg) if hasattr(C, "NZ") else 36
    rng = np.random.default_rng(seed); arng = np.random.default_rng(seed + 7777)
    TG = C.TG; ng = len(TG); nd = len(C.GDEL)
    D = np.zeros((N, nd, ng), np.float32); CN = np.zeros((N, ng), np.float32); LA = np.zeros((N, 4)); PO = np.zeros((N, nd + 1), np.int64)
    O = np.zeros((N, len(EPS), NR), np.int64)
    XY0 = np.zeros((ng, nb, 2)); XY = np.zeros((ng, nb, 2)); CNT = np.zeros((ng, 3)); C2 = np.zeros((ng, 3)); LAST = np.zeros(4); L2 = np.zeros(4)
    sh = np.zeros(6); t0 = time.time()
    for b in range(N):
        z = rng.standard_normal(nz); u = arng.uniform(-1, 1, (len(EPS), NR))
        PO[b, 0] = C.run_growth(z, 0.0, P, LN, AR, PK, cfg, TG, XY0, CNT, LAST); CN[b] = CNT[:, 0]; LA[b] = LAST
        for j in range(nd):
            PO[b, j + 1] = C.run_growth(z, C.GDEL[j], P, LN, AR, PK, cfg, TG, XY, C2, L2)
            D[b, j] = np.sqrt(((XY - XY0) ** 2).sum(2).sum(1))
        for e in range(len(EPS)):
            for r in range(NR):
                sh[:] = 0; sh[2] = u[e, r] * EPS[e]; O[b, e, r] = C.run_plain(z, sh, P, LN, AR, PK, cfg)
        if (b + 1) % 5 == 0 or b + 1 == N:
            np.savez_compressed(out, D=D[:b + 1], CN=CN[:b + 1], LA=LA[:b + 1], PO=PO[:b + 1], O=O[:b + 1], EPS=EPS, DEL=C.GDEL, TG=TG, P=P)
            print(time.strftime("%H:%M:%S"), name, b + 1, "breaks, %.1f s per break" % ((time.time() - t0) / (b + 1)), flush=True)


if __name__ == "__main__":
    main()
