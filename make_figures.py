r"""make_figures.py -- the six figures of the paper, from figure_data.npz (Fig. 6 replays break H8 of strokes.json).
Usage: python make_figures.py [1 2 3 4 5 6]     Output: figures/. The numbers plotted are printed."""
import json, math, os, sys
os.environ["REALSIM_PSET"] = "sourced"; os.environ.pop("REALSIM_EC", None)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

os.makedirs("figures", exist_ok=True)
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MK = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "lines.markersize": 4,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
                     "pdf.fonttype": 42})
obj = lambda m: m & ~1
WANT = sys.argv[1:] or list("123456")
DATA = np.load("figure_data.npz")


def save(fig, name):
    fig.savefig(f"figures/chaos_{name[6:]}.pdf", bbox_inches="tight"); fig.savefig(f"figures/chaos_{name[6:]}.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("wrote", name, flush=True)


# ---------------------------------------------------------------- Fig. 1
if "1" in WANT:
    def fj(name):
        C, n = DATA[f"fig1_{name}_changed"], int(DATA[f"fig1_{name}_n"]); return DATA[f"fig1_{name}_eps"], C / n, n, C
    fig, ax = plt.subplots(figsize=(3.35, 2.9))
    series = [("fixed_5e-7", "fixed, 5×10$^{-7}$ s", COL[0], "o", "-"), ("fixed_1.25e-7", "fixed, 1.25×10$^{-7}$ s", COL[0], "s", "--"),
              ("fixed_3.125e-8", "fixed, 3.1×10$^{-8}$ s", COL[0], "^", ":"), ("event_driven", "event-driven", COL[1], "D", "-")]
    nz = {}
    for name, lab, c, mk, ls in series:
        EPS, f, n, C = fj(name); m = f > 0
        ax.loglog(EPS[m], f[m], color=c, marker=mk, ls=ls, mfc="white" if ls != "-" else c, label=lab)
        z = EPS[~m]
        if len(z):   # zero changes: a marker on the axis; series with a zero at the same shift are spread sideways
            zx = np.array([e * 10 ** (0.18 * nz.setdefault(e, 0)) for e in z])
            for e in z: nz[e] += 1
            ax.plot(zx, np.full(len(z), 2.2e-4), color=c, marker="v", ls="none", ms=5, mfc="white" if ls != "-" else c, clip_on=False)
        print(f"fig1 {name}: " + " ".join(f"{e:.0e}:{v}" for e, v in zip(EPS, C)))
    ax.set_ylim(2e-4, 1.2); ax.invert_xaxis()
    ax.set_xlabel("aim shift ε (rad)"); ax.set_ylabel("fraction of outcomes changed, f(ε)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); save(fig, "paper_fig1_solver_floor")

# ---------------------------------------------------------------- Fig. 3
if "3" in WANT:
    EPS3 = DATA["fig3a_eps"]
    def changed(who):   # per break and precision: fraction of replays whose set of potted object balls changed
        B, O = DATA[f"fig3a_{who}_B"], DATA[f"fig3a_{who}_O"]; ok = (B >= 0) & (O >= 0).all((1, 2))
        return (obj(O[ok]) != obj(B[ok])[:, None, None]).mean(2)
    chu, chp = changed("this_work"), changed("pooltool")
    rng = np.random.default_rng(3)
    def boot(ch):
        idx = rng.integers(0, len(ch), (2000, len(ch))); B = ch[idx].mean(1)
        return ch.mean(0), np.quantile(B, 0.025, 0), np.quantile(B, 0.975, 0)
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.6))
    for ch, lab, c, mk in ((chu, "this work", COL[0], "o"), (chp, "pooltool 1.0.1", COL[1], "s")):
        m_, lo, hi = boot(ch)
        ax[0].fill_between(EPS3, np.maximum(lo, 1.2e-3), hi, color=c, alpha=0.18, lw=0)   # lower 95% bound is 0 at 1e-10: clipped at the axis
        ax[0].loglog(EPS3, m_, color=c, marker=mk, label=lab)
        print(f"fig3a {lab}: " + " ".join(f"{e:.0e}:{v:.4f} [{a:.4f},{b:.4f}]" for e, v, a, b in zip(EPS3, m_, lo, hi)))
    ax[0].set_ylim(1.2e-3, 1); ax[0].invert_xaxis(); ax[0].set_xlabel("aim shift ε (rad)"); ax[0].set_ylabel("fraction of outcomes changed, f(ε)")
    ax[0].legend(fontsize=8, loc="lower left"); ax[0].set_title("(a)", loc="left", fontsize=9, color=INK)
    # (b) eps*: the aim shift at which a given fraction of outcomes changes, interpolated on the curves of Fig. 2(a); it uses no gain or margin
    CF = (("front5", "5 m/s"), ("front9", "9 m/s"), ("front14", "14 m/s"), ("side14", "14 m/s, side"), ("front20", "20 m/s")); rng = np.random.default_rng(4); le = np.log10(DATA["fig2_eps"])
    def crossing(f, lev):
        for i in range(len(f) - 1):
            if f[i] >= lev > f[i + 1]:
                a, b = math.log(f[i]), math.log(max(f[i + 1], 1e-5)); return le[i] + (le[i + 1] - le[i]) * (a - math.log(lev)) / (a - b)
        return np.nan
    def ceiling(B): _, n = np.unique(B, return_counts=True); N = n.sum(); return 1 - (n * (n - 1)).sum() / N / (N - 1)   # chance that two unrelated breaks differ
    ST = {}
    for cfg, _ in CF:
        B, O, g = obj(DATA[f"fig2_{cfg}_B"]), obj(DATA[f"fig2_{cfg}_O"]), DATA[f"fig3b_{cfg}_log10_gain"]; ch = (O != B[:, None, None]).mean(2)
        bs = []
        for _ in range(1000): ix = rng.integers(0, len(B), len(B)); bs.append((ch[ix].mean(0), ceiling(B[ix]), np.median(g[ix])))
        ST[cfg] = ((ch.mean(0), ceiling(B), np.median(g)), bs)
        print(f"fig3b {cfg}: gain median 10^{np.median(g):.2f} [{np.quantile([b[2] for b in bs], .025):.2f}, {np.quantile([b[2] for b in bs], .975):.2f}], only bounded in {np.isinf(g).mean():.3f} of {len(g)} breaks; f_inf {ST[cfg][0][1]:.3f}")
    def law(rel, lev, cfgs):   # rel: the level is a fraction of the ceiling
        E = [crossing(ST[c][0][0], lev * (ST[c][0][1] if rel else 1)) for c in cfgs]; g = [ST[c][0][2] for c in cfgs]
        EB = np.array([[crossing(b[0], lev * (b[1] if rel else 1)) for b in ST[c][1]] for c in cfgs]); GB = np.array([[b[2] for b in ST[c][1]] for c in cfgs])
        sl = [np.polyfit(GB[:, k], EB[:, k], 1)[0] for k in range(EB.shape[1]) if np.isfinite(EB[:, k]).all()]; e = np.array(E) + g
        print(f"fig3b {'f/f_inf' if rel else 'f'}={lev} {len(cfgs)} strokes: log10 eps* {np.round(E, 2)}, eps* x gain {np.round(10 ** e, 3)} m, spread x{10 ** np.ptp(e):.1f}, slope {np.polyfit(g, E, 1)[0]:.2f} [{np.quantile(sl, .025):.2f}, {np.quantile(sl, .975):.2f}]")
        return np.array(E), EB, np.array(g), GB
    c5 = [c for c, _ in CF]; four = c5[1:]
    for lev in (0.3, 0.2, 0.1, 0.05, 0.03): r = law(False, lev, four); A = r if lev == 0.1 else (A if lev < 0.1 else None)
    for lev in (0.5, 0.3, 0.15, 0.1, 0.05): law(True, lev, four); r = law(True, lev, c5); C = r if lev == 0.1 else (C if lev < 0.1 else None)
    for (E1, EB, g, GB), cs, mfc in ((A, four, None), (C, c5, "white")):
        for k, c in enumerate(cs):
            i = c5.index(c); xq, yq = np.quantile(GB[k], [.025, .975]), np.nanquantile(EB[k], [.025, .975]); ci = (i - 1) % 5
            ax[1].errorbar(g[k], E1[k], xerr=[[g[k] - xq[0]], [xq[1] - g[k]]], yerr=[[E1[k] - yq[0]], [yq[1] - E1[k]]], color=COL[ci], marker=MK[ci], ms=5.5, mfc=mfc or COL[ci], capsize=2, lw=1, ls="none", label=CF[i][1] if (mfc is None or c == "front5") else None)
    xx = np.array([2.8, 9.4]); ax[1].plot(xx, -xx, color=INK2, ls="--", lw=1, label="1 m / gain")
    ax[1].set_xlim(2.8, 9.4); ax[1].set_ylim(-10.4, -2.8)
    ax[1].set_xlabel("total error gain, log$_{10}$ (m/rad)"); ax[1].set_ylabel("precision ε*, log$_{10}$ (rad)")
    ax[1].legend(fontsize=7, loc="lower left", handlelength=1.4); ax[1].set_title("(b)", loc="left", fontsize=9, color=INK)
    fig.tight_layout(); save(fig, "paper_fig3_pooltool_and_gain")

# ---------------------------------------------------------------- Fig. 2
if "2" in WANT:
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.6)); EPS = DATA["fig2_eps"]; rng = np.random.default_rng(20261224)
    for i, (cfg, lab) in enumerate((("front9", "9 m/s"), ("front14", "14 m/s"), ("side14", "14 m/s, side"), ("front20", "20 m/s"), ("front5", "5 m/s"))):
        ch = (obj(DATA[f"fig2_{cfg}_O"]) != obj(DATA[f"fig2_{cfg}_B"])[:, None, None]).mean(2); f = ch.mean(0); m = f > 0; nb = len(ch)
        bs = np.array([ch[rng.integers(0, nb, nb)].mean(0) for _ in range(20000)])
        ax[0].loglog(EPS[m], f[m], color=COL[i], marker=MK[i], label=lab)
        print(f"fig2a {cfg}: " + " ".join(f"{e:.0e}:{v:.4f}" for e, v in zip(EPS, f)))
        for a, b in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10)):
            if f[b] == 0: continue
            with np.errstate(all="ignore"): q = np.log10(bs[:, a] / bs[:, b]) / (b - a)
            v = np.log10(f[a] / f[b]) / (b - a); lo_, hi_ = np.quantile(q, [.025, .975], method="inverted_cdf"); x = 10.0 ** (-(a + b) / 2 - 2 + (2 - i) * 0.2)
            print(f"fig2b {cfg} 1e-{a+2}..1e-{b+2}: {v:.2f} [{lo_:.2f}, {hi_:.2f}]")
            if np.isfinite(hi_): ax[1].errorbar(x, v, yerr=[[v - lo_], [hi_ - v]], color=COL[i], marker=MK[i], capsize=2, lw=1.2, ls="none")
    ax[0].invert_xaxis(); ax[0].set_xlabel("aim precision ε (rad)"); ax[0].set_ylabel("fraction of outcomes changed, f(ε)")
    ax[0].legend(fontsize=8, loc="lower left"); ax[0].set_title("(a)", loc="left", fontsize=9, color=INK)
    ax[1].set_xscale("log"); ax[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[1].invert_xaxis(); ax[1].set_xlabel("aim precision ε (rad)"); ax[1].set_ylabel("local exponent α(ε)")
    ax[1].set_ylim(0, 1); ax[1].set_title("(b)", loc="left", fontsize=9, color=INK)
    fig.tight_layout(); save(fig, "paper_fig2_exponent")

# ---------------------------------------------------------------- Fig. 4
def H(x):   # entropy in bits with the Chao-Shen correction for a finite sample
    _, n = np.unique(x, return_counts=True); N = n.sum(); f1 = (n == 1).sum(); p = (1 - f1 / N if f1 < N else 1 / N) * n / N; return -(p * np.log2(p) / (1 - (1 - p) ** N)).sum()


if "4" in WANT:
    O, O2, B, EPS, masks = DATA["fig4_O"], DATA["fig4_O200"], DATA["fig4_B"], DATA["fig4_eps"], DATA["fig4_potted_sets"]   # O2: 200 replays at the five coarsest precisions
    O = O[(B >= 0) & (O >= 0).all((1, 2))]
    Hs = H(masks)
    fixed = np.array([Hs - np.mean([H(obj(Q[c, e])) for c in range(len(Q))]) for e in range(len(EPS)) for Q in (O2 if e < O2.shape[1] else O,)])
    print(f"fig4: outcome entropy {Hs:.2f} bits, {len(O)} breaks")
    print("   eps   " + " ".join(f"{e:.0e}" for e in EPS)); print("   fixed " + " ".join(f"{v:.2f}" for v in fixed))
    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    lo, hi = math.radians(0.25), math.radians(0.5)
    ax.axvspan(lo, hi, color=GRID, lw=0); ax.text(lo * 0.7, 0.08, "human aim", ha="left", va="bottom", fontsize=8, color=INK2)
    ax.semilogx(EPS, fixed, color=COL[0], marker=MK[0])
    ax.axhline(Hs, color=INK2, lw=0.8, ls="--"); ax.text(EPS[-1], Hs + 0.05, f"whole outcome, {Hs:.1f} bits", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.invert_xaxis(); ax.set_xlabel("aim precision ε (rad)"); ax.set_ylabel("bits of the outcome fixed"); ax.set_ylim(0, 3.3)
    fig.tight_layout(); save(fig, "paper_fig4_bits")

# ---------------------------------------------------------------- Fig. 5
if "5" in WANT:
    fig, ax = plt.subplots(figsize=(3.35, 3.6)); kmax_all = 1
    for i, (cfg, lab, c, mk) in enumerate((("front14", "14 m/s", COL[1], "s"), ("front20", "20 m/s", COL[3], "D"))):
        P = [np.cumprod(fr[1:]) for fr in DATA[f"fig5_{cfg}_level_fractions"]]
        P = [p[p > 0] for p in P]          # levels a replicate did not reach are stored as 0
        L = max(len(p) for p in P)
        mean = np.array([sum(p[j] for p in P if len(p) > j) / len(P) for j in range(L)])   # a run that did not reach level j counts as 0, as in the table
        lo_ = np.array([min(p[j] for p in P if len(p) > j) for j in range(L)]); hi_ = np.array([max(p[j] for p in P if len(p) > j) for j in range(L)])
        k = np.arange(1, L + 1); solid = k <= 6; kmax_all = max(kmax_all, L)
        ax.errorbar(k[solid], mean[solid], yerr=[mean[solid] - lo_[solid], hi_[solid] - mean[solid]], color=c, marker=mk, ls="-", capsize=2,
                    label=f"{lab}, subset simulation")
        ax.errorbar(k[~solid], mean[~solid], yerr=[np.maximum(mean[~solid] - lo_[~solid], 0), hi_[~solid] - mean[~solid]], color=c, marker=mk, mfc="white",
                    ls=":", capsize=2)
        ax.plot(k[5:7], mean[5:7], color=c, ls=":")
        print(f"fig5 {cfg} subset mean: " + " ".join(f"{j}:{v:.2g}" for j, v in zip(k, mean)))
        pot = DATA[f"fig5_{cfg}_potted"]; kk = pot.sum(1)
        mc = np.array([(kk >= j).mean() for j in range(1, kk.max() + 1)]); n = len(kk)
        ax.plot(np.arange(1, len(mc) + 1), mc, ls="none", marker="x", color=INK, ms=4, zorder=5, label="plain Monte Carlo" if i == 0 else None)
        plen = DATA[f"fig5_{cfg}_travel"].astype(float); expo = np.clip(plen - 0.75, 0, None); h = pot.sum() / expo.sum(); Pq = 1 - np.exp(-h * expo)
        dist = np.zeros((len(Pq), 23)); dist[:, 0] = 1
        for j in range(21):
            q = Pq[:, j:j + 1]; dist[:, 1:] = dist[:, 1:] * (1 - q) + dist[:, :-1] * q; dist[:, 0] *= (1 - q[:, 0])
        md = dist.mean(0); mge = np.array([md[j:].sum() for j in range(1, 9)])
        ax.plot(np.arange(1, 9), mge, color=c, lw=0.8, ls="--", label="independent pots" if i == 1 else None)
        print(f"fig5 {cfg} MC ({n} breaks): " + " ".join(f"{v:.2g}" for v in mc) + f" | model h={h:.4f}: " + " ".join(f"{v:.2g}" for v in mge))
    ax.set_yscale("log"); ax.set_xlabel("balls potted, at least k"); ax.set_ylabel("probability P(≥ k)"); ax.set_xticks(range(1, kmax_all + 1))
    h_, l_ = ax.get_legend_handles_labels(); ax.legend(h_, l_, fontsize=8, loc="lower left")
    ax.text(0.98, 0.97, "open: order of magnitude only", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    fig.tight_layout(); save(fig, "paper_fig5_odds")

# ---------------------------------------------------------------- Fig. 6
if "6" in WANT:
    import realsim as RS, core_run as CR, simtrace2 as ST2
    P0 = CR.make_P(); LN, AR, PK = RS.snooker_table(); R = P0[0]
    cfg = np.array(CR.CFGS["front14"]); z = np.array([float.fromhex(h) for h in json.load(open("strokes.json"))["H8"]])

    def state(kmax):
        S = np.zeros((22, 13)); pot = np.zeros(22, np.int64); st = np.zeros(4); sh = np.zeros(6)
        MD = np.zeros((22, 6)); ENT = np.zeros((22, 5)); EV = np.zeros((1, 4))
        CR.setup(z, sh, S, P0, cfg)
        if kmax > 0:
            ST2.simulate_tr2(S, P0, LN, AR, PK, kmax, pot, st, MD, ENT, EV)
        return S.copy(), float(st[1]) if kmax > 0 else 0.0, int(st[0]), pot.copy()

    Sf, tf, nev, potf = state(200000)
    print(f"fig6: events {nev}, time {tf:.2f} s, potted {[i for i in range(1, 22) if potf[i] > 0]}, cue {bool(potf[0])}")
    states = [state(k) for k in range(nev + 1)]
    S0 = states[0][0]
    path = {i: [S0[i, :2].copy()] for i in range(22)}
    for k in range(nev):
        S, t0 = states[k][0], states[k][1]; dt = states[k + 1][1] - t0
        for i in range(22):
            if S[i, 12] == 4 or dt <= 0:
                continue
            ts = np.linspace(0, dt, 12)[1:]
            xy = np.stack([S[i, 0] + S[i, 2] * ts + 0.5 * S[i, 7] * ts ** 2, S[i, 1] + S[i, 3] * ts + 0.5 * S[i, 8] * ts ** 2], 1)
            path[i] += list(xy)
    for i in range(22):     # final rest positions / pot positions
        path[i].append(Sf[i, :2].copy())
    Lt, Wt = 3.569, 1.778
    fig, ax = plt.subplots(figsize=(3.35, 6.2))
    ax.add_patch(plt.Rectangle((0, 0), Wt, Lt, fill=False, ec=INK2, lw=1))
    for px, py, pr in PK:
        ax.add_patch(plt.Circle((px, py), pr, fc=GRID, ec=INK2, lw=0.6))
    colour = {0: "#9a9a9a", 1: "#f2a600", 2: "#00b894", 3: "#8c5a2b", 4: "#257de0", 5: "#ee7fac", 6: INK}
    for i in range(22):
        p = np.array(path[i]); c = colour.get(i, "#d0342c"); potted = potf[i] > 0
        if np.ptp(p, 0).max() > 1e-3:
            ax.plot(p[:, 0], p[:, 1], color=INK2 if i == 0 else c, lw=1.1 if (potted or i == 0) else 0.5,
                    ls=(0, (3, 1.5)) if i == 0 else "-", alpha=1.0 if (potted or i == 0) else 0.45, zorder=2)
        ax.add_patch(plt.Circle(S0[i, :2], R, fc="white" if i == 0 else c, ec=INK2 if i == 0 else c, lw=0.6, zorder=3))
        if not potted:
            ax.add_patch(plt.Circle(Sf[i, :2], R, fc="none", ec=c, lw=0.6, ls=(0, (1, 1)), zorder=3))
    ax.set_xlim(-0.12, Wt + 0.12); ax.set_ylim(-0.12, Lt + 0.12); ax.set_aspect("equal"); ax.axis("off")
    names = {1: "yellow", 2: "green", 3: "brown", 4: "blue", 5: "pink", 6: "black"}
    pl = [i for i in range(1, 22) if potf[i] > 0]; nred = sum(i >= 7 for i in pl)
    desc = ", ".join([names[i] for i in pl if i < 7] + ([f"{nred} red" + ("s" if nred > 1 else "")] if nred else []))
    save(fig, "paper_fig6_stable_break")
