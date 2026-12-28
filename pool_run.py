r"""
pool_run.py -- the core measurements of the paper for a POOL break (second case).

    python pool_run.py MODE CFG N SEED OUT

Same modes and output files as core_run.py (info, margin, growth, aimed), on a 9-ft pool table with an 8-ball (15),
9-ball (9) or 10-ball (10) rack (WPA rules: apex on the foot spot; in 9-ball the 9 on the foot spot), cue ball in the
kitchen. The functions have the same signatures as core_run's, so the other scripts can use either module
(environment variable GAME_MOD=pool_run): the rack is carried in the configuration array, cfg[12] = number of object
balls, cfg[13:] = their offsets (pitch across, row along). Pool parameters: POOL below (sources: Table S5 of the supplement).
Pocket mouths: environment variable POOL_TABLE = wpa (default) | pro. REALSIM_PSET is ignored here.
"""
import math
import os
import sys
import time

import numpy as np
from numba import njit

import realsim as RS
import simtrace2 as ST2
import simtrace3 as ST3
import simtrace4 as ST4

SQ2 = math.sqrt(2.0)
L = 2.54; W = L / 2                      # 9-ft table playing area, 100 x 50 in (WPA)
POOL = dict(R=0.028575,                  # 2.25 in ball (WPA equipment specifications)
            m=0.165,                     # WPA 156-170 g; typical 5.8-5.9 oz (Alciatore FAQ)
            mus=0.21,                    # Hart & Kuzyk 2020 (Am. J. Phys. 88:948): 0.226 +- 0.027; Alciatore typical 0.2
            mur=0.010,                   # Alciatore TP B.2 timed rolls ~0.01; Hart & Kuzyk 0.006-0.011
            spin_decay=10.0,             # Alciatore TP B.2: 5-15 rad/s^2, ~10 from spin-down videos
            e_c=0.79,                    # gives a rolling ball 0.735 of its speed off the rail (measured 0.70-0.77,
                                         # DigiBall test, AZBilliards 2026; cushion_pool.py); 0.75 / 0.82 give 0.70 / 0.77
            f_c=0.17,                    # only pool value found: assumed example in Alciatore TP 7.3 (unmeasured)
            h_frac=0.635,                # WPA: cushion nose height 63.5% of ball diameter
            alpha=-3.5e-7,               # Tsuji damping: ball-ball restitution 0.930 at 0.5-10 m/s (restit_pool.py);
                                         # Alciatore range 0.92-0.98, no measured data set found
            E=9.0e9)                     # Hertz fit to Marlow's force-compression data (Alciatore TP B.29), range 6-13 GPa
R = POOL["R"]
EB_ALPHA = {0.90: -5.15e-7, 0.93: -3.5e-7, 0.98: -0.95e-7}   # Tsuji coefficient for a given restitution (restit_pool.py, E 9 GPa)


def rack_offsets(kind):
    """Object-ball positions in units of (pitch across, row along); row 0 is on the foot spot."""
    if kind == 9:   rows = [1, 2, 3, 2, 1]; r0 = -2
    elif kind == 10: rows = [1, 2, 3, 4]; r0 = 0
    else:           rows = [1, 2, 3, 4, 5]; r0 = 0
    out = []
    for r, k in enumerate(rows):
        for j in range(k):
            out.append((j - (k - 1) / 2.0, r + r0))
    return np.array(out)


def mkcfg(cx, cy, toff, trow, V, side, height, aim, vsd, tipsd, placesd, gap, rack):
    return np.array([cx, cy, toff, trow, V, side, height, aim, vsd, tipsd, placesd, gap, float(rack)]
                    + list(rack_offsets(rack).ravel()))


AIM = math.radians(0.25)
# Cue ball 0.5 m from the head cushion on the centre line (behind the head string at 0.635 m, inside the
# Matchroom break box), full on the apex ball. Speeds: 10.7 m/s = mean professional break, men (Onoda, Billiards
# Digest c. 1989: 22-26 mph timed from tournament video); 13 m/s = top of the 25-30 mph quoted by Alciatore.
CFGS = {}
for _g, _k, _row in (("p8", 15, 0.0), ("p9", 9, -2.0), ("p10", 10, 0.0)):
    for _name, _v in (("107", 10.7), ("130", 13.0)):
        CFGS[f"{_g}_{_name}"] = mkcfg(W / 2, 0.50, 0.0, _row, _v, 0.0, 0.0, AIM, 0.04, 0.05, 0.001, 1e-3, _k)
    # break from the side of the Matchroom box (8 in = 0.203 m off the centre line), still full on the apex ball
    CFGS[f"{_g}_107s"] = mkcfg(W / 2 + 0.203, 0.50, 0.0, _row, 10.7, 0.0, 0.0, AIM, 0.04, 0.05, 0.001, 1e-3, _k)
EPS = 10.0 ** -np.arange(2.0, 13.5, 1.0)
NS = 30
TG = np.concatenate([np.arange(0, 0.05, 2.5e-4), np.arange(0.05, 1.0, 2.5e-3), np.arange(1.0, 40.0, 0.05)])
GDEL = np.array([1e-14, 1e-12, 1e-10, 1e-8])
MDEL = np.array([1e-12, 1e-10])


def NB(cfg): return int(cfg[12]) + 1
def NZ(cfg): return 6 + 2 * int(cfg[12])


def table():
    """9-ft table in pooltool's specification convention. Pocket mouths: 'wpa' WPA mid-range, corner 4.5625 in,
    side 5.0625 in; 'pro' corner 4 in (Mosconi Cup, Matchroom 9-ball events), side kept at WPA (assumption).
    Jaw angles, depths and radii are pooltool's defaults."""
    kind = os.environ.get("POOL_TABLE", "wpa")
    pw = 0.1016 if kind == "pro" else 0.11589; sw = 0.12859
    return RS.table(L, W, 0.0508, pw, 5.3, 0.0417, 0.062, 0.02095, sw, 7.14, 0.0685, 0.0645, 0.00795)


@njit(cache=True)
def setup(z, sh, S, P, cfg):
    Rr = P[0]; sf = cfg[11]; n = S.shape[0]
    for i in range(n):
        for c in range(13):
            S[i, c] = 0.0
    pitch = 2 * Rr * (1 + sf); ax = W / 2; ay = 0.75 * L
    for k in range(1, n):
        m = k - 1
        u1 = 0.5 * math.erfc(-z[6 + 2 * m] / SQ2); u2 = 0.5 * math.erfc(-z[7 + 2 * m] / SQ2)
        r = sf * Rr * math.sqrt(u1); th = 2 * math.pi * u2
        S[k, 0] = ax + cfg[13 + 2 * m] * pitch + r * math.cos(th)
        S[k, 1] = ay + cfg[14 + 2 * m] * pitch * math.sqrt(3) / 2 + r * math.sin(th)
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
    for i in range(pot.shape[0]):
        if pot[i] > 0: mask |= (1 << i)
    return mask


@njit(cache=True)
def run_plain(z, sh, P, LN, AR, PK, cfg):
    n = int(cfg[12]) + 1
    S = np.zeros((n, 13)); pot = np.zeros(n, np.int64); st = np.zeros(4)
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
def run_margin(z, dphi, P, LN, AR, PK, cfg, MD, MG, NBL):
    n = int(cfg[12]) + 1
    S = np.zeros((n, 13)); pot = np.zeros(n, np.int64); st = np.zeros(4); sh = np.zeros(6); sh[2] = dphi
    setup(z, sh, S, P, cfg)
    ST4.simulate_m(S, P, LN, AR, PK, 200000, pot, st, MD, MG, NBL)
    return potmask(pot, st)


@njit(cache=True)
def run_growth(z, dphi, P, LN, AR, PK, cfg, TG, XY, CNT, LAST):
    n = int(cfg[12]) + 1
    S = np.zeros((n, 13)); pot = np.zeros(n, np.int64); st = np.zeros(4); sh = np.zeros(6); sh[2] = dphi
    setup(z, sh, S, P, cfg)
    ST3.simulate_g(S, P, LN, AR, PK, 200000, pot, st, TG, XY, CNT, LAST)
    return potmask(pot, st)


@njit(cache=True)
def run_aimed(z, P, LN, AR, PK, cfg, MD, ENT, EV):
    n = int(cfg[12]) + 1
    S = np.zeros((n, 13)); pot = np.zeros(n, np.int64); st = np.zeros(4); sh = np.zeros(6)
    setup(z, sh, S, P, cfg)
    ST2.simulate_tr2(S, P, LN, AR, PK, 200000, pot, st, MD, ENT, EV)
    return potmask(pot, st)


def signed(mask, MD, MG, n):
    potted = np.array([(mask >> i) & 1 for i in range(n)]) if mask >= 0 else np.zeros(n, int)
    s = np.where(potted > 0, MG, -MD.min(1))
    s[MD.min(1) > 1e8] = np.nan
    return s


def make_P(dt=4e-7, **over):
    """Pool parameter array. over: keys of POOL to change (mus, mur, e_c, f_c, m, spin_decay, alpha, E, h_frac), or
    e_b (ball-ball restitution 0.92 / 0.95 / 0.98, mapped to the Tsuji coefficient)."""
    os.environ.pop("REALSIM_PSET", None)
    p = dict(POOL); over = dict(over)
    if "e_b" in over: p["alpha"] = EB_ALPHA[over.pop("e_b")]
    p.update(over)
    return RS.params(R=p["R"], mus=p["mus"], mur=p["mur"], e_c=p["e_c"], f_c=p["f_c"], h=p["h_frac"] * 2 * p["R"],
                     m=p["m"], E=p["E"], solver=1, dt=dt, alpha=p["alpha"], spin_decay=p["spin_decay"])


# Sensitivity variants for sens_run.py (GAME_MOD=pool_run): name -> (make_P changes, ball-ball friction scale, cfg changes)
VARIANTS = {
    "base": ({}, 1.0, {}),
    "mus_lo": ({"mus": 0.18}, 1.0, {}), "mus_hi": ({"mus": 0.26}, 1.0, {}),           # Hart & Kuzyk, Alciatore
    "mur_lo": ({"mur": 0.006}, 1.0, {}), "mur_hi": ({"mur": 0.015}, 1.0, {}),         # Hart & Kuzyk, Alciatore
    "spin_lo": ({"spin_decay": 5.0}, 1.0, {}), "spin_hi": ({"spin_decay": 15.0}, 1.0, {}),   # Alciatore
    "eb_lo": ({"e_b": 0.90}, 1.0, {}), "eb_hi": ({"e_b": 0.98}, 1.0, {}),             # Alciatore range
    "fb_lo": ({}, 0.5, {}), "fb_hi": ({}, 2.0, {}),                                   # ball-ball friction x0.5, x2
    "ec_lo": ({"e_c": 0.75}, 1.0, {}), "ec_hi": ({"e_c": 0.82}, 1.0, {}),             # rail rebound 0.70 / 0.77
    "fc_lo": ({"f_c": 0.14}, 1.0, {}), "fc_hi": ({"f_c": 0.20}, 1.0, {}),             # unmeasured; snooker 0.14
    "m_lo": ({"m": 0.156}, 1.0, {}), "m_hi": ({"m": 0.170}, 1.0, {}),                 # WPA
    # 6-13 GPa, damping reset so the ball-ball restitution stays 0.930
    "E_lo": ({"E": 6.0e9, "alpha": -4.3e-7}, 1.0, {}), "E_hi": ({"E": 1.3e10, "alpha": -2.93e-7}, 1.0, {}),
    "v_lo": ({}, 1.0, {4: 9.8}), "v_hi": ({}, 1.0, {4: 11.6}),                        # Onoda's professional range
    "gap_0": ({}, 1.0, {11: 0.0}), "gap_hi": ({}, 1.0, {11: 5e-3}),   # random gaps up to 0.02 R (0.57 mm), not a uniform sheet
}


def variant(name, cfg):
    kw, fs, co = VARIANTS[name]
    P = make_P(**kw); P[4] *= fs; P[5] *= fs
    cfg = cfg.copy()
    for k, v in co.items(): cfg[k] = v
    return P, cfg


@njit(cache=True)
def RS_seed(s):
    np.random.seed(s)


def main():
    mode, cfgname, N, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    cfg = CFGS[cfgname].copy(); n = NB(cfg); nz = NZ(cfg)
    P = make_P(); LN, AR, PK = table()
    rng = np.random.default_rng(seed); t0 = time.time(); nsim = 0
    def report(b, data):
        np.savez_compressed(out, cfg=cfg, P=P, table=os.environ.get("POOL_TABLE", "wpa"), **data)
        print(time.strftime("%H:%M:%S"), b, "breaks, %.1f sims per s" % (nsim / (time.time() - t0)), flush=True)
    if mode == "info":
        O = np.zeros((N, len(EPS), NS), np.int64); PAR = np.zeros((N, len(EPS), NS), np.int8); B = np.zeros(N, np.int64)
        for b in range(N):
            z = rng.standard_normal(nz); RS_seed(seed * 1000003 + b)
            B[b] = info_centre(z, P, LN, AR, PK, cfg, EPS, O[b], PAR[b]); nsim += 1 + len(EPS) * NS
            if (b + 1) % 5 == 0 or b + 1 == N: report(b + 1, dict(O=O[:b + 1], PAR=PAR[:b + 1], B=B[:b + 1], EPS=EPS))
    elif mode == "margin":
        MD = np.zeros((n, 6)); MG = np.zeros(n); NBL = np.zeros(n, np.int64)
        SS = np.full((N, 3, n), np.nan); PO = np.zeros((N, 4), np.int64); NC = np.zeros((N, n), np.int16)
        CAL = np.full((N, 3), np.nan)
        for b in range(N):
            z = rng.standard_normal(nz)
            for j, d in enumerate((0.0, *MDEL)):
                m = run_margin(z, d, P, LN, AR, PK, cfg, MD, MG, NBL); PO[b, j] = m; SS[b, j] = signed(m, MD, MG, n)
                if j == 0: NC[b] = NBL
            nsim += 3
            s = SS[b, 0, 1:]; g = (SS[b, 2, 1:] - SS[b, 0, 1:]) / MDEL[1]
            ok = np.isfinite(g) & (np.abs(g) > 0)
            if PO[b, 0] >= 0 and ok.any() and ((PO[b, 1:3] & ~1) == (PO[b, 0] & ~1)).all():
                u = np.where(ok, -s / np.where(ok, g, 1), np.inf); j = int(np.argmin(np.abs(u)))
                m = run_margin(z, 1.25 * u[j], P, LN, AR, PK, cfg, MD, MG, NBL); PO[b, 3] = m; nsim += 1
                CAL[b] = (j + 1, s[j], float((m & ~1) != (PO[b, 0] & ~1)))
            if (b + 1) % 100 == 0 or b + 1 == N: report(b + 1, dict(S=SS[:b + 1], PO=PO[:b + 1], NC=NC[:b + 1], CAL=CAL[:b + 1], DEL=MDEL))
    elif mode == "growth":
        ng = len(TG); nd = len(GDEL)
        D = np.zeros((N, nd, ng), np.float32); CN = np.zeros((N, ng, 3), np.float32); LA = np.zeros((N, 4)); PO = np.zeros((N, nd + 1), np.int64)
        XY0 = np.zeros((ng, n, 2)); XY = np.zeros((ng, n, 2)); CNT = np.zeros((ng, 3)); C2 = np.zeros((ng, 3)); LAST = np.zeros(4); L2 = np.zeros(4)
        for b in range(N):
            z = rng.standard_normal(nz)
            PO[b, 0] = run_growth(z, 0.0, P, LN, AR, PK, cfg, TG, XY0, CNT, LAST); CN[b] = CNT; LA[b] = LAST
            for j in range(nd):
                PO[b, j + 1] = run_growth(z, GDEL[j], P, LN, AR, PK, cfg, TG, XY, C2, L2)
                D[b, j] = np.sqrt(((XY - XY0) ** 2).sum(2).sum(1))
            nsim += nd + 1
            if (b + 1) % 100 == 0 or b + 1 == N: report(b + 1, dict(D=D[:b + 1], CN=CN[:b + 1], LA=LA[:b + 1], PO=PO[:b + 1], DEL=GDEL, TG=TG))
    elif mode == "aimed":
        MD = np.zeros((n, 6)); ENT = np.zeros((n, 5)); EV = np.zeros((1, 4))
        POT = np.zeros((N, n), np.int8); PLEN = np.zeros((N, n), np.float32); OK = np.zeros(N, bool)
        NBB = np.zeros((N, n), np.int16); NCU = np.zeros((N, n), np.int16)
        for b in range(N):
            z = rng.standard_normal(nz)
            m = run_aimed(z, P, LN, AR, PK, cfg, MD, ENT, EV); nsim += 1
            OK[b] = m >= 0
            for i in range(n):
                POT[b, i] = (m >> i) & 1 if m >= 0 else 0
            PLEN[b] = ENT[:, 2]; NBB[b] = ENT[:, 3]; NCU[b] = ENT[:, 4]
            if (b + 1) % 1000 == 0 or b + 1 == N:
                report(b + 1, dict(pot=POT[:b + 1], plen=PLEN[:b + 1], nbb=NBB[:b + 1], ncu=NCU[:b + 1], ok=OK[:b + 1]))


if __name__ == "__main__":
    main()
