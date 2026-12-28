r"""rare_src.py -- odds of potting k or more balls on the snooker break, by subset simulation, with the current
solver (realsim.py after the fixes of 2026-12-13 and 2026-12-14) and the sourced parameter set (REALSIM_PSET=sourced).

Method:
  36 standard-normal inputs per break (cue placement x, y; aim; speed; tip side, height; 15 reds x 2 in their rack gaps),
  the strokes of core_run.CFGS (front9 | front14 | side14 | front20), the break built by core_run.setup.
  Subset simulation (Au & Beck 2001), levels "k or more balls potted" (cue ball not counted, as before);
  pCN Metropolis moves with step sizes 10^-6..1; P(>=k) = product of the level fractions; independent replicates.
  A break the solver flags as failed (st[1] < 0) counts as 0 balls.

Usage:  python rare_src.py N REPLICATES KMAX PROCS CFG OUT.json [SEED0]
"""
import json, math, os, sys, time
from multiprocessing import Pool

import numpy as np
from numba import njit

import realsim as RS
import core_run as CR

D = 36


@njit(cache=True)
def break_z(z, S, pot, st, P, LN, AR, PK, cfg, sh):
    CR.setup(z, sh, S, P, cfg)
    RS.simulate(S, P, LN, AR, PK, 200000, pot, st)
    if st[1] < 0.0:
        return 0
    n = 0
    for i in range(1, 22):
        if pot[i] > 0: n += 1
    return n


@njit(cache=True)
def replicate(seed, N, kmax, P, LN, AR, PK, cfg, frac, acc, hist, nanc, bestz, nfail):
    np.random.seed(seed)
    S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4); sh = np.zeros(6)
    Z = np.random.randn(N, D); K = np.zeros(N, np.int64); A = np.arange(N)
    Z2 = np.empty((N, D)); K2 = np.zeros(N, np.int64); A2 = np.zeros(N, np.int64)
    cur = np.empty(D); prop = np.empty(D); seen = np.zeros(N, np.int8)
    best = -1
    for i in range(N):
        K[i] = break_z(Z[i], S, pot, st, P, LN, AR, PK, cfg, sh)
        if st[1] < 0.0: nfail[0] += 1
        hist[0, K[i]] += 1
        if K[i] > best:
            best = K[i]; bestz[:] = Z[i]
    nanc[0] = N
    done = 0
    for j in range(1, kmax + 1):
        ns = 0
        for i in range(N):
            if K[i] >= j: ns += 1
        frac[j] = ns / N
        if ns < 20:
            break
        done = j
        idx = np.empty(ns, np.int64); q = 0
        for i in range(N):
            if K[i] >= j:
                idx[q] = i; q += 1
        for i in range(ns - 1, 0, -1):
            r = np.random.randint(i + 1); t = idx[i]; idx[i] = idx[r]; idx[r] = t
        pos = 0; ntry = 0; nacc = 0
        for s in range(ns):
            steps = N // ns + (1 if s < N % ns else 0)
            cur[:] = Z[idx[s]]; ck = K[idx[s]]; ca = A[idx[s]]
            for t in range(steps):
                sc = 10.0 ** (-6.0 * np.random.random())
                cc = math.sqrt(1.0 - sc * sc)
                for d in range(D):
                    prop[d] = cc * cur[d] + sc * np.random.randn()
                kp = break_z(prop, S, pot, st, P, LN, AR, PK, cfg, sh)
                if st[1] < 0.0: nfail[0] += 1
                ntry += 1
                if kp >= j:
                    nacc += 1; ck = kp
                    cur[:] = prop
                    if kp > best:
                        best = kp; bestz[:] = prop
                Z2[pos] = cur; K2[pos] = ck; A2[pos] = ca; pos += 1
        acc[j] = nacc / ntry
        for i in range(N):
            seen[i] = 0
        na = 0
        for i in range(N):
            Z[i] = Z2[i]; K[i] = K2[i]; A[i] = A2[i]
            hist[j, K[i]] += 1
            if seen[A[i]] == 0:
                seen[A[i]] = 1; na += 1
        nanc[j] = na
    return done


def run(job):
    seed, N, kmax, cfg = job
    P = CR.make_P(); LN, AR, PK = RS.snooker_table()
    frac = np.zeros(kmax + 2); acc = np.zeros(kmax + 2); hist = np.zeros((kmax + 2, 23), np.int64)
    nanc = np.zeros(kmax + 2, np.int64); bestz = np.zeros(D); nfail = np.zeros(1, np.int64)
    t0 = time.time()
    done = replicate(seed, N, kmax, P, LN, AR, PK, np.array(cfg), frac, acc, hist, nanc, bestz, nfail)
    return {"seed": seed, "N": N, "levels": int(done), "frac": frac.tolist(), "acc": acc.tolist(),
            "hist": hist.tolist(), "ancestors": nanc.tolist(), "bestz": bestz.tolist(), "fails": int(nfail[0]),
            "sec": time.time() - t0}


def summarize(res, kmax):
    print("\n k   P(>=k) mean      min        max     runs   factor  accept  ancestors")
    prev = 1.0
    for k in range(1, kmax + 2):
        est = [float(np.prod(r["frac"][1:k + 1])) for r in res if r["levels"] >= k - 1]
        if not est: break
        m = float(np.mean(est))
        accs = [r["acc"][k] for r in res if r["levels"] >= k]
        ancs = [r["ancestors"][k] for r in res if r["levels"] >= k]
        print("%2d  %10.3e  %10.3e %10.3e   %2d    %6.1f   %s   %s" % (
            k, m, min(est), max(est), len(est), (prev / m if m > 0 else float("inf")),
            ("%.2f" % np.mean(accs)) if accs else "  - ", ("%.0f" % np.mean(ancs)) if ancs else "-"))
        prev = m if m > 0 else prev


if __name__ == "__main__":
    N = int(sys.argv[1]); reps = int(sys.argv[2]); kmax = int(sys.argv[3]); procs = int(sys.argv[4])
    cfgname = sys.argv[5]; out = sys.argv[6]; seed0 = int(sys.argv[7]) if len(sys.argv) > 7 else 77000
    assert os.environ.get("REALSIM_PSET") == "sourced", "set REALSIM_PSET=sourced"
    cfg = list(CR.CFGS[cfgname])
    jobs = [(seed0 + 13 * i, N, kmax, cfg) for i in range(reps)]
    res = []; t0 = time.time()
    with Pool(procs) as p:
        for r in p.imap_unordered(run, jobs):
            res.append(r)
            json.dump({"cfg": cfgname, "cfgv": cfg, "N": N, "kmax": kmax, "runs": res}, open(out, "w"))
            print(time.strftime("%H:%M:%S"), "replicate seed %d: %d levels, %d solver fails, %.0f s (total %.0f s)" % (
                r["seed"], r["levels"], r["fails"], r["sec"], time.time() - t0), flush=True)
    tot = np.sum([np.array(r["hist"][0]) for r in res], axis=0); n0 = int(tot.sum())
    print("\n%s: plain Monte Carlo (level 0 of all runs pooled), n = %d:" % (cfgname, n0))
    for k in range(1, 23):
        c = int(tot[k:].sum())
        if c == 0: break
        print("  P(>=%d) = %.3e  (%d breaks)" % (k, c / n0, c))
    summarize(res, kmax)
