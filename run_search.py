r"""
run_search.py -- search for one exact stroke that pots as many balls as possible
from the regulation snooker layout, in the realistic engine (realsim.py).

Usage (Anaconda Prompt, inside this folder):

    python run_search.py --hours 8
    python run_search.py --hours 8 --vmax 30 --tag v30      # allow faster strokes
    python run_search.py --verify results\island_0.json     # re-check a result

It can be stopped (Ctrl+C) and restarted: each island saves its state every
minute in results/ and resumes from it. Needs: numpy, numba.

A stroke only counts if it survives a precision test: it must pot the same
number of balls with the pack solver at two different time steps and with the
aim shifted by +/- JITTER radians (default 1e-7).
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

L = 3.569
W = 1.778
R = 0.02625
PG = 1e-4  # gap between pink and apex red (m): "as close as possible without touching"
PRM = dict(R=R, mus=0.2, mur=0.01, e_b=0.95, e_c=0.85, f_c=0.2, m=0.142)
NAMES = ["cue", "yellow", "green", "brown", "blue", "pink", "black"] + ["red%d" % k for k in range(1, 16)]
# the verified 6-ball stroke found on 2026-12-09 (cue x, cue y, speed, direction, side, height), exact doubles
SEED_6 = ["0x1.5fbadb6c629aep-1", "0x1.406954865fb10p-1", "0x1.53ccd6dd2db02p+3",
          "0x1.78e698a356c59p+0", "0x1.468d30b6f44fdp-2", "0x1.1a31142a55e91p-2"]


@njit(cache=True)
def det_layout(S):
    """Regulation layout: reds exactly touching, apex 0.1 mm from the pink, colours on their spots."""
    for i in range(22):
        for c in range(13):
            S[i, c] = 0.0
    S[1, 0] = W / 2 + 0.292; S[1, 1] = 0.737
    S[2, 0] = W / 2 - 0.292; S[2, 1] = 0.737
    S[3, 0] = W / 2; S[3, 1] = 0.737
    S[4, 0] = W / 2; S[4, 1] = L / 2
    S[5, 0] = W / 2; S[5, 1] = 0.75 * L
    S[6, 0] = W / 2; S[6, 1] = L - 0.324
    k = 7
    for row in range(5):
        for j in range(row + 1):
            S[k, 0] = W / 2 + (j - row / 2.0) * 2 * R
            S[k, 1] = 0.75 * L + 2 * R + PG + row * 2 * R * math.sqrt(3) / 2
            k += 1


@njit(cache=True)
def evalp(p, dphi, P, LN, AR, PK, S, pot, st):
    """Simulate stroke p (aim shifted by dphi). Returns (balls potted, score)."""
    det_layout(S)
    S[0, 0] = p[0]; S[0, 1] = p[1]
    RS.cue_state(S, 0, p[2], p[3] + dphi, p[4], p[5], R)
    RS.simulate(S, P, LN, AR, PK, 200000, pot, st)
    if st[1] < 0.0:
        return 0, 0.0
    k = 0; soft = 0.0
    for i in range(1, 22):
        if pot[i] > 0:
            k += 1
        else:
            dm = 1e9
            for q in range(6):
                dd = math.hypot(S[i, 0] - PK[q, 0], S[i, 1] - PK[q, 1])
                if dd < dm:
                    dm = dd
            soft += math.exp(-dm / 0.25)
    return k, k + 0.5 * soft / 21.0


@njit(cache=True)
def legal(x, y):
    """Cue ball inside the D and not overlapping yellow, green or brown."""
    if not (y <= 0.737 and (x - W / 2) ** 2 + (y - 0.737) ** 2 <= 0.292 ** 2):
        return False
    for cx in (W / 2 + 0.292, W / 2 - 0.292, W / 2):
        if math.hypot(x - cx, y - 0.737) < 2 * R + 1e-4:
            return False
    return True


@njit(cache=True)
def randp(p, vmax):
    while True:
        r = 0.292 * math.sqrt(np.random.random()); th = math.pi * np.random.random()
        p[0] = W / 2 + r * math.cos(th); p[1] = 0.737 - r * math.sin(th)
        if legal(p[0], p[1]):
            break
    p[2] = 3.0 + (vmax - 3.0) * np.random.random()
    p[3] = math.pi / 2 + (np.random.random() - 0.5) * 1.4
    p[4] = (np.random.random() - 0.5) * 0.8
    p[5] = (np.random.random() - 0.5) * 0.9


@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


@njit(cache=True)
def robust_eval(c, jit, P, P2, LN, AR, PK, S, pot, st):
    k, s = evalp(c, 0.0, P, LN, AR, PK, S, pot, st)
    if k == 0:
        return k, s
    k2, s2 = evalp(c, jit, P2, LN, AR, PK, S, pot, st)
    k3, s3 = evalp(c, -jit, P, LN, AR, PK, S, pot, st)
    if k2 < k: k = k2
    if k3 < k: k = k3
    return k, min(s, min(s2, s3))


@njit(cache=True)
def run_chunk(PP, K, SC, niter, P, P2, LN, AR, PK, hist, smin, jit, vmax):
    M = PP.shape[0]
    S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4); c = np.empty(6)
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
        k, s = robust_eval(c, jit, P, P2, LN, AR, PK, S, pot, st)
        hist[k] += 1
        w = 0
        for m in range(1, M):
            if SC[m] < SC[w]:
                w = m
        if s >= SC[w]:
            for q in range(6):
                PP[w, q] = c[q]
            K[w] = k; SC[w] = s


def island(idx, args, stop_at):
    """One independent search population. Saves and resumes from results/<tag>island_<idx>.json."""
    out = os.path.join(args.out, f"{args.tag}island_{idx}.json")
    P = RS.params(dt=4e-7, solver=1, **PRM); P2 = RS.params(dt=2e-7, solver=1, **PRM)
    LN, AR, PK = RS.snooker_table()
    M = 48
    PP = np.zeros((M, 6)); K = np.zeros(M, np.int64); SC = np.full(M, -1.0); hist = np.zeros(23, np.int64)
    iters = 0; elapsed0 = 0.0
    seed_rng(1000 * args.seed + idx + int(time.time()) % 100000)
    if os.path.exists(out):
        try:
            d = json.load(open(out))
            PP[:] = np.array([[float.fromhex(h) for h in row] for row in d["pop"]])
            K[:] = d["popk"]; SC[:] = d["popsc"]; hist[:] = d["hist"]; iters = d["iters"]; elapsed0 = d["elapsed"]
        except Exception as ex:
            print(f"[island {idx}] could not resume ({ex}); starting fresh", flush=True)
    elif idx == 0 and args.vmax >= 10.7 and not args.no_seed:
        S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4)
        p = np.array([float.fromhex(h) for h in SEED_6])
        k, s = robust_eval(p, args.jitter, P, P2, LN, AR, PK, S, pot, st)
        PP[0] = p; K[0] = k; SC[0] = s
    smin = 2.0 - math.log10(args.jitter)
    t0 = time.time(); last = t0
    while time.time() < stop_at:
        run_chunk(PP, K, SC, 50, P, P2, LN, AR, PK, hist, smin, args.jitter, args.vmax)
        iters += 50
        if time.time() - last > 60:
            last = time.time()
            i = int(np.argmax(SC))
            tmp = out + ".tmp"
            json.dump({"island": idx, "vmax": args.vmax, "jitter": args.jitter, "iters": iters,
                       "elapsed": elapsed0 + time.time() - t0, "best_k": int(K.max()),
                       "best_p": [float(v).hex() for v in PP[i]], "best_p_dec": PP[i].tolist(),
                       "hist": hist.tolist(), "pop": [[float(v).hex() for v in r] for r in PP],
                       "popk": K.tolist(), "popsc": SC.tolist()}, open(tmp, "w"))
            for _ in range(20):   # Windows: another program may hold the file briefly
                try:
                    os.replace(tmp, out); break
                except PermissionError:
                    time.sleep(0.5)


def verify(path):
    d = json.load(open(path))
    p = np.array([float.fromhex(h) for h in d["best_p"]])
    LN, AR, PK = RS.snooker_table()
    S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4)
    print("stroke: cue ball at (%.5f, %.5f) m, speed %.3f m/s, direction %.3f deg, side %.3f, height %.3f"
          % (p[0], p[1], p[2], math.degrees(p[3]), p[4], p[5]))
    print("legal starting position:", bool(legal(p[0], p[1])))
    base = None
    for dt in (4e-7, 2e-7, 1e-7, 5e-8):
        P = RS.params(dt=dt, solver=1, **PRM)
        k, _ = evalp(p, 0.0, P, LN, AR, PK, S, pot, st)
        cur = pot.tolist()
        if base is None:
            base = cur
        print("  time step %.1e: %2d balls %s | cue ball potted: %s | same as first: %s"
              % (dt, k, [NAMES[i] for i in range(1, 22) if pot[i] > 0], bool(pot[0]), cur == base))
    P = RS.params(dt=2e-7, solver=1, **PRM)
    k0, _ = evalp(p, 0.0, P, LN, AR, PK, S, pot, st)
    rng = np.random.default_rng(1)
    for e in (4, 5, 6, 7, 8, 9, 10):
        ks = [evalp(p, rng.normal() * 10.0 ** (-e), P, LN, AR, PK, S, pot, st)[0] for _ in range(10)]
        print("  aim change 1e-%02d rad: keeps all %d in %3.0f%% of tries" % (e, k0, 100 * np.mean(np.array(ks) >= k0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--jitter", type=float, default=1e-7, help="aim tolerance (rad) a stroke must survive")
    ap.add_argument("--vmax", type=float, default=13.0, help="maximum cue-ball speed (m/s); 13 is a strong human break")
    ap.add_argument("--tag", default="", help="prefix for result files, e.g. v30_")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-seed", action="store_true", help="do not start island 0 from the known 6-ball stroke")
    ap.add_argument("--verify", default=None, help="re-check the best stroke in a result file and exit")
    args = ap.parse_args()
    if args.verify:
        verify(args.verify)
        return
    if args.tag and not args.tag.endswith("_"):
        args.tag += "_"
    os.makedirs(args.out, exist_ok=True)
    print(f"{args.procs} islands, {args.hours} h, speed limit {args.vmax} m/s, aim tolerance {args.jitter} rad", flush=True)
    print("compiling (first start takes a minute or two)...", flush=True)
    stop_at = time.time() + args.hours * 3600
    procs = [mp.Process(target=island, args=(i, args, stop_at), daemon=True) for i in range(args.procs)]
    for p in procs:
        p.start()
    try:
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
    except KeyboardInterrupt:
        print("stopping; progress is saved in", args.out)
        return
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
    if os.environ.get("SNK_SPAWN"):  # for testing the Windows process model on other systems
        mp.set_start_method("spawn")
    main()
