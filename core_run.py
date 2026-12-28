r"""
core_run.py -- the core measurements of the paper for one break type.

    python core_run.py MODE CFG N SEED OUT

CFG   front14 | front9 | front20 | side14   (stroke, speed; human error and a loose rack as before)
MODE  info    outcome against stroke precision; each replay shifts ONE of the six stroke numbers
              (cue x, cue y [m], aim [rad], speed [relative], side, height [ball radii]) uniformly in [-eps, eps]
      margin  per-ball pocket margins and their aim gains (shifts 0, 1e-12, 1e-10), plus one replay at
              1.25 x the predicted window of the first ball to flip (calibration of the crossing probability)
      growth  distance between nearly identical breaks over time (aim shifts 1e-14 .. 1e-8)
      aimed   which balls are potted and how far each travels (accurate solver)
"""
import math
import sys
import time

import numpy as np
from numba import njit

import realsim as RS
import simtrace2 as ST2
import simtrace3 as ST3
import simtrace4 as ST4

L = 3.569; W = 1.778; R = 0.02625; SQ2 = math.sqrt(2.0)
AIM = math.radians(0.25)
CFGS = {   # cue x, cue y, target offset (R), target row, V, side, height, aim sd, speed sd, tip sd, place sd, rack gap factor
    "front14": [W / 2 + 0.14, 0.717, 3.0, 0.0, 14.0, 0.0, 0.0, AIM, 0.04, 0.05, 0.001, 1e-3],
    "front9":  [W / 2 + 0.14, 0.717, 3.0, 0.0, 9.0, 0.0, 0.0, AIM, 0.04, 0.05, 0.001, 1e-3],
    "front20": [W / 2 + 0.14, 0.717, 3.0, 0.0, 20.0, 0.0, 0.0, AIM, 0.04, 0.05, 0.001, 1e-3],
    "side14":  [W / 2 + 0.14, 0.717, 2.0, 4.0, 14.0, 0.0, 0.4, AIM, 0.04, 0.05, 0.001, 1e-3],
}
EPS = 10.0 ** -np.arange(2.0, 13.5, 1.0)
NS = 30
TG = np.concatenate([np.arange(0, 0.05, 2.5e-4), np.arange(0.05, 1.0, 2.5e-3), np.arange(1.0, 40.0, 0.05)])
GDEL = np.array([1e-14, 1e-12, 1e-10, 1e-8])
MDEL = np.array([1e-12, 1e-10])


@njit(cache=True)
def setup(z, sh, S, P, cfg):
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
    tx = ax + cfg[2] * Rr; ty = ay + cfg[3] * math.sqrt(3) * Rr
    phi = math.atan2(ty - cy, tx - cx) + cfg[7] * z[2] + sh[2]
    cx += sh[0]; cy += sh[1]
    S[0, 0] = cx; S[0, 1] = cy
    V = cfg[4] * (1 + cfg[8] * z[3]) * (1 + sh[3])
    if V < 0.2: V = 0.2
    RS.cue_state(S, 0, V, phi, cfg[5] + cfg[9] * z[4] + sh[4], cfg[6] + cfg[9] * z[5] + sh[5], Rr)


@njit(cache=True)
def potmask(pot, st):
    if st[1] < 0.0: return -1
    mask = 0
    for i in range(22):
        if pot[i] > 0: mask |= (1 << i)
    return mask


@njit(cache=True)
def run_plain(z, sh, P, LN, AR, PK, cfg):
    S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4)
    setup(z, sh, S, P, cfg)
    RS.simulate(S, P, LN, AR, PK, 200000, pot, st)
    return potmask(pot, st)


@njit(cache=True)
def info_centre(z, P, LN, AR, PK, cfg, EPS, O, PAR):
    sh = np.zeros(6)
    base = run_plain(z, sh, P, LN, AR, PK, cfg)
    for e in range(EPS.shape[0]):
        for s in range(O.shape[1]):
            q = np.random.randint(6)
            for c in range(6): sh[c] = 0.0
            sh[q] = (2 * np.random.random() - 1) * EPS[e]
            O[e, s] = run_plain(z, sh, P, LN, AR, PK, cfg); PAR[e, s] = q
    return base


@njit(cache=True)
def run_margin(z, dphi, P, LN, AR, PK, cfg, MD, MG, NB):
    S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4); sh = np.zeros(6); sh[2] = dphi
    setup(z, sh, S, P, cfg)
    ST4.simulate_m(S, P, LN, AR, PK, 200000, pot, st, MD, MG, NB)
    return potmask(pot, st)


@njit(cache=True)
def run_growth(z, dphi, P, LN, AR, PK, cfg, TG, XY, CNT, LAST):
    S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4); sh = np.zeros(6); sh[2] = dphi
    setup(z, sh, S, P, cfg)
    ST3.simulate_g(S, P, LN, AR, PK, 200000, pot, st, TG, XY, CNT, LAST)
    return potmask(pot, st)


@njit(cache=True)
def run_aimed(z, P, LN, AR, PK, cfg, MD, ENT, EV):
    S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4); sh = np.zeros(6)
    setup(z, sh, S, P, cfg)
    ST2.simulate_tr2(S, P, LN, AR, PK, 200000, pot, st, MD, ENT, EV)
    return potmask(pot, st)


def signed(mask, MD, MG):
    potted = np.array([(mask >> i) & 1 for i in range(22)]) if mask >= 0 else np.zeros(22, int)
    s = np.where(potted > 0, MG, -MD.min(1))
    s[MD.min(1) > 1e8] = np.nan
    return s


def make_P():
    """Parameter set chosen by the environment variable REALSIM_PSET: 'base' (default) or 'sourced'
    (Mathavan et al. 2009, 2010, 2014: sliding 0.212, rolling 0.0128, cushion friction 0.14, mass 0.1406 kg,
    contact damping 0.035, giving ball-ball restitution about 0.93 at 2 m/s and 0.85 at 5 m/s)."""
    import os
    if os.environ.get("REALSIM_PSET", "base") in ("sourced", "sourced_hc"):
        return RS.params(R=R, solver=1, dt=4e-7)   # realsim.params applies the set named in REALSIM_PSET
    return RS.params(R=R, solver=1, dt=4e-7)


def main():
    mode, cfgname, N, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    cfg = np.array(CFGS[cfgname]); P = make_P(); LN, AR, PK = RS.snooker_table()
    rng = np.random.default_rng(seed); t0 = time.time(); nsim = 0
    def report(b, data):
        np.savez_compressed(out, cfg=cfg, **data)
        print(time.strftime("%H:%M:%S"), b, "breaks, %.1f sims per s" % (nsim / (time.time() - t0)), flush=True)
    if mode == "info":
        O = np.zeros((N, len(EPS), NS), np.int64); PAR = np.zeros((N, len(EPS), NS), np.int8); B = np.zeros(N, np.int64)
        for b in range(N):
            z = rng.standard_normal(36); RS_seed(seed * 1000003 + b)
            B[b] = info_centre(z, P, LN, AR, PK, cfg, EPS, O[b], PAR[b]); nsim += 1 + len(EPS) * NS
            if (b + 1) % 5 == 0 or b + 1 == N: report(b + 1, dict(O=O[:b + 1], PAR=PAR[:b + 1], B=B[:b + 1], EPS=EPS))
    elif mode == "margin":
        MD = np.zeros((22, 6)); MG = np.zeros(22); NB = np.zeros(22, np.int64)
        SS = np.full((N, 3, 22), np.nan); PO = np.zeros((N, 4), np.int64); NC = np.zeros((N, 22), np.int16)
        CAL = np.full((N, 3), np.nan)                        # deciding ball, its margin, outcome changed at 1.25 x window
        for b in range(N):
            z = rng.standard_normal(36)
            for j, d in enumerate((0.0, *MDEL)):
                m = run_margin(z, d, P, LN, AR, PK, cfg, MD, MG, NB); PO[b, j] = m; SS[b, j] = signed(m, MD, MG)
                if j == 0: NC[b] = NB
            nsim += 3
            s = SS[b, 0, 1:]; g = (SS[b, 2, 1:] - SS[b, 0, 1:]) / MDEL[1]
            ok = np.isfinite(g) & (np.abs(g) > 0)
            if PO[b, 0] >= 0 and ok.any() and ((PO[b, 1:3] & ~1) == (PO[b, 0] & ~1)).all():
                u = np.where(ok, -s / np.where(ok, g, 1), np.inf); j = int(np.argmin(np.abs(u)))
                m = run_margin(z, 1.25 * u[j], P, LN, AR, PK, cfg, MD, MG, NB); PO[b, 3] = m; nsim += 1
                CAL[b] = (j + 1, s[j], float((m & ~1) != (PO[b, 0] & ~1)))
            if (b + 1) % 100 == 0 or b + 1 == N: report(b + 1, dict(S=SS[:b + 1], PO=PO[:b + 1], NC=NC[:b + 1], CAL=CAL[:b + 1], DEL=MDEL))
    elif mode == "growth":
        ng = len(TG); nd = len(GDEL)
        D = np.zeros((N, nd, ng), np.float32); CN = np.zeros((N, ng, 3), np.float32); LA = np.zeros((N, 4)); PO = np.zeros((N, nd + 1), np.int64)
        XY0 = np.zeros((ng, 22, 2)); XY = np.zeros((ng, 22, 2)); CNT = np.zeros((ng, 3)); C2 = np.zeros((ng, 3)); LAST = np.zeros(4); L2 = np.zeros(4)
        for b in range(N):
            z = rng.standard_normal(36)
            PO[b, 0] = run_growth(z, 0.0, P, LN, AR, PK, cfg, TG, XY0, CNT, LAST); CN[b] = CNT; LA[b] = LAST
            for j in range(nd):
                PO[b, j + 1] = run_growth(z, GDEL[j], P, LN, AR, PK, cfg, TG, XY, C2, L2)
                D[b, j] = np.sqrt(((XY - XY0) ** 2).sum(2).sum(1))
            nsim += nd + 1
            if (b + 1) % 100 == 0 or b + 1 == N: report(b + 1, dict(D=D[:b + 1], CN=CN[:b + 1], LA=LA[:b + 1], PO=PO[:b + 1], DEL=GDEL, TG=TG))
    elif mode == "aimed":
        MD = np.zeros((22, 6)); ENT = np.zeros((22, 5)); EV = np.zeros((1, 4))
        POT = np.zeros((N, 22), np.int8); PLEN = np.zeros((N, 22), np.float32); OK = np.zeros(N, bool)
        for b in range(N):
            z = rng.standard_normal(36)
            m = run_aimed(z, P, LN, AR, PK, cfg, MD, ENT, EV); nsim += 1
            OK[b] = m >= 0
            for i in range(22):
                POT[b, i] = (m >> i) & 1 if m >= 0 else 0
            PLEN[b] = ENT[:, 2]
            if (b + 1) % 1000 == 0 or b + 1 == N: report(b + 1, dict(pot=POT[:b + 1], plen=PLEN[:b + 1], ok=OK[:b + 1]))


@njit(cache=True)
def RS_seed(s):
    np.random.seed(s)


if __name__ == "__main__":
    main()
