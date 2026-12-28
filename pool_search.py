r"""
pool_search.py -- search for one exact stroke that pots as many balls as possible from a POOL rack
(second case of the study; the snooker search is run_search.py). Same method and output format.

    python pool_search.py --hours 7 --procs 3 --tag pool8
    python pool_search.py --verify results\pool8_island_0.json

Rack from the environment variable POOL_RACK (15 = 8-ball, default; 9; 10), pocket mouths from POOL_TABLE
(wpa | pro), parameters from pool_run.POOL. The rack is exactly touching (racking template), apex as WPA rules.
The cue ball may start anywhere behind the head string (y <= 0.635 m on a 9-ft table).
A stroke only counts if it pots the same number of balls at two time steps and with the aim shifted by +/- JITTER.
Also provides NB, NAMES, R, mkP, table, legal and run_tr for the steering scripts, which are not in this repository.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realsim as RS
import simtrace as STR
import pool_run as Q

L = Q.L; W = Q.W; R = Q.R
HEAD = L / 4                                     # head string
RACK = int(os.environ.get("POOL_RACK", "15"))
NB = RACK + 1
NAMES = ["cue"] + ["ball%d" % k for k in range(1, NB)]


def rack_positions():
    RK = Q.rack_offsets(RACK); pitch = 2 * R
    return np.array([(W / 2 + a * pitch, 0.75 * L + b * pitch * math.sqrt(3) / 2) for a, b in RK])


RP = rack_positions()


def mkP(dt=4e-7):
    return Q.make_P(dt=dt)


def table():
    return Q.table()


@njit(cache=True)
def det_layout(S, RP):
    for i in range(S.shape[0]):
        for c in range(13):
            S[i, c] = 0.0
    for k in range(RP.shape[0]):
        S[k + 1, 0] = RP[k, 0]; S[k + 1, 1] = RP[k, 1]


@njit(cache=True)
def evalp(p, dphi, P, LN, AR, PK, S, pot, st, RP):
    """Simulate stroke p (aim shifted by dphi). Returns (balls potted, score)."""
    det_layout(S, RP)
    S[0, 0] = p[0]; S[0, 1] = p[1]
    RS.cue_state(S, 0, p[2], p[3] + dphi, p[4], p[5], P[0])
    RS.simulate(S, P, LN, AR, PK, 200000, pot, st)
    if st[1] < 0.0:
        return 0, 0.0
    n = S.shape[0]; k = 0; soft = 0.0
    for i in range(1, n):
        if pot[i] > 0:
            k += 1
        else:
            dm = 1e9
            for q in range(6):
                dd = math.hypot(S[i, 0] - PK[q, 0], S[i, 1] - PK[q, 1])
                if dd < dm:
                    dm = dd
            soft += math.exp(-dm / 0.25)
    return k, k + 0.5 * soft / (n - 1)


@njit(cache=True)
def legal(x, y):
    """Cue ball behind the head string and on the table."""
    return R + 1e-3 <= y <= HEAD and R + 1e-3 <= x <= W - R - 1e-3


@njit(cache=True)
def randp(p, vmax):
    p[0] = R + 1e-3 + (W - 2 * R - 2e-3) * np.random.random()
    p[1] = R + 1e-3 + (HEAD - R - 1e-3) * np.random.random()
    p[2] = 3.0 + (vmax - 3.0) * np.random.random()
    p[3] = math.pi / 2 + (np.random.random() - 0.5) * 1.4
    p[4] = (np.random.random() - 0.5) * 0.8
    p[5] = (np.random.random() - 0.5) * 0.9


@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


@njit(cache=True)
def robust_eval(c, jit, P, P2, LN, AR, PK, S, pot, st, RP):
    k, s = evalp(c, 0.0, P, LN, AR, PK, S, pot, st, RP)
    if k == 0:
        return k, s
    k2, s2 = evalp(c, jit, P2, LN, AR, PK, S, pot, st, RP)
    k3, s3 = evalp(c, -jit, P, LN, AR, PK, S, pot, st, RP)
    if k2 < k: k = k2
    if k3 < k: k = k3
    return k, min(s, min(s2, s3))


@njit(cache=True)
def run_chunk(PP, K, SC, niter, P, P2, LN, AR, PK, hist, smin, jit, vmax, RP):
    M = PP.shape[0]; n = RP.shape[0] + 1
    S = np.zeros((n, 13)); pot = np.zeros(n, np.int64); st = np.zeros(4); c = np.empty(6)
    rng = np.array([0.3, 0.3, 10.0, 1.0, 0.5, 0.5])
    for it in range(niter):
        if np.random.random() < 0.08:
            randp(c, vmax)
        else:
            a = np.random.randint(M); b = np.random.randint(M)
            par = a if SC[a] >= SC[b] else b
            sc = 10.0 ** (-(0.5 + (smin - 0.5) * np.random.random()))
            for q in range(6):
                c[q] = PP[par, q]
            if np.random.random() < 0.5:
                for q in range(6):
                    c[q] += np.random.randn() * sc * rng[q]
            else:
                q = np.random.randint(6); c[q] += np.random.randn() * sc * rng[q]
            if (not legal(c[0], c[1])) or c[2] < 0.5 or c[2] > vmax or abs(c[4]) > 0.5 or abs(c[5]) > 0.5:
                continue
        k, s = robust_eval(c, jit, P, P2, LN, AR, PK, S, pot, st, RP)
        hist[k] += 1
        w = 0
        for m in range(1, M):
            if SC[m] < SC[w]:
                w = m
        if s >= SC[w]:
            for q in range(6):
                PP[w, q] = c[q]
            K[w] = k; SC[w] = s


@njit(cache=True)
def _run_tr(p, P, LN, AR, PK, S, pot, st, MD, ENT, EV, RP):
    det_layout(S, RP)
    S[0, 0] = p[0]; S[0, 1] = p[1]
    RS.cue_state(S, 0, p[2], p[3], p[4], p[5], P[0])
    STR.simulate_tr(S, P, LN, AR, PK, 200000, pot, st, MD, ENT, EV)
    return st[1] >= 0.0


def run_tr(p, P, LN, AR, PK, S, pot, st, MD, ENT, EV):
    """Same call as steer.run, for steer.Sim."""
    return _run_tr(p, P, LN, AR, PK, S, pot, st, MD, ENT, EV, RP)


def island(idx, args, stop_at):
    out = os.path.join(args.out, f"{args.tag}island_{idx}.json")
    P = mkP(4e-7); P2 = mkP(2e-7)
    LN, AR, PK = table()
    M = 48
    PP = np.zeros((M, 6)); K = np.zeros(M, np.int64); SC = np.full(M, -1.0); hist = np.zeros(NB + 1, np.int64)
    iters = 0; elapsed0 = 0.0
    seed_rng(1000 * args.seed + idx + int(time.time()) % 100000)
    if os.path.exists(out):
        try:
            d = json.load(open(out))
            PP[:] = np.array([[float.fromhex(h) for h in row] for row in d["pop"]])
            K[:] = d["popk"]; SC[:] = d["popsc"]; hist[:] = d["hist"]; iters = d["iters"]; elapsed0 = d["elapsed"]
        except Exception as ex:
            print(f"[island {idx}] could not resume ({ex}); starting fresh", flush=True)
    smin = 2.0 - math.log10(args.jitter)
    t0 = time.time(); last = t0
    while time.time() < stop_at:
        run_chunk(PP, K, SC, 50, P, P2, LN, AR, PK, hist, smin, args.jitter, args.vmax, RP)
        iters += 50
        if time.time() - last > 60:
            last = time.time()
            i = int(np.argmax(SC))
            tmp = out + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({"island": idx, "rack": RACK, "table": os.environ.get("POOL_TABLE", "wpa"), "vmax": args.vmax,
                           "jitter": args.jitter, "iters": iters, "elapsed": elapsed0 + time.time() - t0,
                           "best_k": int(K.max()), "best_p": [float(v).hex() for v in PP[i]], "best_p_dec": PP[i].tolist(),
                           "hist": hist.tolist(), "pop": [[float(v).hex() for v in r] for r in PP],
                           "popk": K.tolist(), "popsc": SC.tolist()}, fh)
            for _ in range(20):   # Windows: another program may hold the file briefly
                try:
                    os.replace(tmp, out); break
                except PermissionError:
                    time.sleep(0.5)


def verify(path):
    d = json.load(open(path))
    p = np.array([float.fromhex(h) for h in d["best_p"]])
    LN, AR, PK = table()
    S = np.zeros((NB, 13)); pot = np.zeros(NB, np.int64); st = np.zeros(4)
    print("rack", RACK, "table", os.environ.get("POOL_TABLE", "wpa"))
    print("stroke: cue ball at (%.5f, %.5f) m, speed %.3f m/s, direction %.3f deg, side %.3f, height %.3f"
          % (p[0], p[1], p[2], math.degrees(p[3]), p[4], p[5]))
    print("legal starting position:", bool(legal(p[0], p[1])))
    base = None
    for dt in (4e-7, 2e-7, 1e-7, 5e-8):
        k, _ = evalp(p, 0.0, mkP(dt), LN, AR, PK, S, pot, st, RP)
        cur = pot.tolist()
        if base is None:
            base = cur
        print("  time step %.1e: %2d balls %s | cue ball potted: %s | same as first: %s"
              % (dt, k, [NAMES[i] for i in range(1, NB) if pot[i] > 0], bool(pot[0]), cur == base))
    P = mkP(2e-7)
    k0, _ = evalp(p, 0.0, P, LN, AR, PK, S, pot, st, RP)
    rng = np.random.default_rng(1)
    for e in (4, 5, 6, 7, 8, 9, 10):
        ks = [evalp(p, rng.normal() * 10.0 ** (-e), P, LN, AR, PK, S, pot, st, RP)[0] for _ in range(10)]
        print("  aim change 1e-%02d rad: keeps all %d in %3.0f%% of tries" % (e, k0, 100 * np.mean(np.array(ks) >= k0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--jitter", type=float, default=1e-7)
    ap.add_argument("--vmax", type=float, default=13.0, help="maximum cue-ball speed (m/s); 13 is a top professional break")
    ap.add_argument("--tag", default="pool")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--verify", default=None)
    args = ap.parse_args()
    if args.verify:
        verify(args.verify); return
    if args.tag and not args.tag.endswith("_"):
        args.tag += "_"
    os.makedirs(args.out, exist_ok=True)
    print(f"pool rack {RACK}, {args.procs} islands, {args.hours} h, speed limit {args.vmax} m/s, aim tolerance {args.jitter} rad", flush=True)
    stop_at = time.time() + args.hours * 3600
    procs = [mp.Process(target=island, args=(i, args, stop_at), daemon=True) for i in range(args.procs)]
    for p in procs:
        p.start()
    while any(p.is_alive() for p in procs):
        time.sleep(120)
        rows = []
        for i in range(args.procs):
            f = os.path.join(args.out, f"{args.tag}island_{i}.json")
            if os.path.exists(f):
                try:
                    d = json.load(open(f)); rows.append((d["best_k"], i, d["iters"]))
                except Exception:
                    pass
        if rows:
            rows.sort(reverse=True)
            print(time.strftime("%H:%M"), "best so far:", rows[0][0], "balls (island %d) | all islands:" % rows[0][1],
                  " ".join("%d:%d" % (i, k) for k, i, _ in sorted(rows, key=lambda r: r[1])),
                  "| strokes tried:", sum(r[2] for r in rows), flush=True)
    best = None
    for i in range(args.procs):
        f = os.path.join(args.out, f"{args.tag}island_{i}.json")
        if os.path.exists(f):
            d = json.load(open(f))
            if best is None or d["best_k"] > best[0]:
                best = (d["best_k"], f)
    if best:
        print("\nfinished. best:", best[0], "balls in", best[1], "\n")
        verify(best[1])


if __name__ == "__main__":
    mp.freeze_support()
    main()
