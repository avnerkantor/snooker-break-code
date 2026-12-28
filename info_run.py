r"""info_run.py -- outcome entropy against aim precision (basin entropy) for the aimed break.
For each of NC random breaks (human error, loose rack; same set-up as core_run.py) and each precision eps,
replay the break NS times with the aim shifted uniformly in [-eps, eps] and record the set of potted balls.
    python info_run.py NC SEED OUT.npz
"""
import sys, time, math
import numpy as np
from numba import njit
import realsim as RS
L = 3.569; W = 1.778; R = 0.02625; SQ2 = math.sqrt(2.0)
EPS = 10.0 ** -np.arange(2.0, 13.5, 1.0)   # 1e-2 ... 1e-13
NS = 24

@njit(cache=True)
def one(z, dphi, S, pot, st, P, LN, AR, PK, cfg):
    Rr = P[0]; sf = cfg[11]
    for i in range(22):
        for c in range(13):
            S[i, c] = 0.0
    S[1, 0] = W / 2 + 0.292; S[1, 1] = 0.737
    S[2, 0] = W / 2 - 0.292; S[2, 1] = 0.737
    S[3, 0] = W / 2; S[3, 1] = 0.737
    S[4, 0] = W / 2; S[4, 1] = L / 2
    S[5, 0] = W / 2; S[5, 1] = 0.75 * L
    S[6, 0] = W / 2; S[6, 1] = L - 0.324
    ax = W / 2; ay = 0.75 * L + 2 * Rr * (1 + sf) + sf * Rr; pitch = 2 * Rr * (1 + sf)
    k = 7; m = 0
    for row in range(5):
        for j in range(row + 1):
            u1 = 0.5 * math.erfc(-z[6 + 2 * m] / SQ2); u2 = 0.5 * math.erfc(-z[7 + 2 * m] / SQ2)
            r = sf * Rr * math.sqrt(u1); th = 2 * math.pi * u2
            S[k, 0] = ax + (j - row / 2.0) * pitch + r * math.cos(th)
            S[k, 1] = ay + row * pitch * math.sqrt(3) / 2 + r * math.sin(th)
            k += 1; m += 1
    cx = cfg[0] + cfg[10] * z[0]; cy = cfg[1] + cfg[10] * z[1]
    S[0, 0] = cx; S[0, 1] = cy
    tx = ax + cfg[2] * Rr; ty = ay + cfg[3] * math.sqrt(3) * Rr
    phi = math.atan2(ty - cy, tx - cx) + cfg[7] * z[2] + dphi
    V = cfg[4] * (1 + cfg[8] * z[3])
    if V < 0.2: V = 0.2
    RS.cue_state(S, 0, V, phi, cfg[5] + cfg[9] * z[4], cfg[6] + cfg[9] * z[5], Rr)
    RS.simulate(S, P, LN, AR, PK, 200000, pot, st)
    mask = 0
    for i in range(1, 22):
        if pot[i] > 0: mask |= (1 << i)
    if st[1] < 0.0: mask = -1
    return mask

@njit(cache=True)
def centre(seed, P, LN, AR, PK, cfg, EPS, out, base):
    np.random.seed(seed)
    S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4)
    z = np.random.randn(36)
    base[0] = one(z, 0.0, S, pot, st, P, LN, AR, PK, cfg)
    for e in range(EPS.shape[0]):
        for s in range(out.shape[1]):
            out[e, s] = one(z, (2 * np.random.random() - 1) * EPS[e], S, pot, st, P, LN, AR, PK, cfg)

if __name__ == "__main__":
    NC = int(sys.argv[1]); seed = int(sys.argv[2]); outf = sys.argv[3]
    P = RS.params(R=R, solver=1, dt=4e-7); LN, AR, PK = RS.snooker_table()
    cfg = np.array([W / 2 + 0.14, 0.737 - 0.02, 3.0, 0.0, 14.0, 0.0, 0.0, math.radians(0.25), 0.04, 0.05, 0.001, 1e-3])
    O = np.zeros((NC, len(EPS), NS), np.int64); B = np.zeros(NC, np.int64); t0 = time.time()
    for c in range(NC):
        b = np.zeros(1, np.int64)
        centre(seed * 100000 + c, P, LN, AR, PK, cfg, EPS, O[c], b); B[c] = b[0]
        if (c + 1) % 5 == 0:
            np.savez_compressed(outf, O=O[:c + 1], B=B[:c + 1], EPS=EPS)
            print(time.strftime("%H:%M:%S"), c + 1, "centres, %.1f sims per s" % ((c + 1) * (len(EPS) * NS + 1) / (time.time() - t0)), flush=True)
